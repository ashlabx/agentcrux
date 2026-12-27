"""Runs code in a Docker container that is made for each run and then removed.

The code has no network, unless allowed. It sees none of this computer's files or
environment variables, isn't root, and can write only to a temporary folder in
memory. Its time, memory, processors, processes and output are limited.

Containers share the kernel of the system Docker runs on, so this isn't as strong
as a separate computer. Keep Docker up to date.
"""

import asyncio
import base64
import json
import math
import re
import subprocess
import tempfile
import threading
import time
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from uuid import uuid4

from ..config import CodeExecutionLayerConfig
from ..errors import ConfigError, SandboxError
from ..metrics import MetricsProvider, NoopMetricsProvider
from ..observability import NoopObservabilityProvider, ObservabilityProvider
from ..tools._threads import in_thread
from .base import CodeExecutionProvider, CodeResult

_SCRIPT = Path(__file__).with_name("_in_sandbox.py").read_text(encoding="utf-8")
_MAX_BYTES = 50_000_000  # of files, in each direction
_MAX_FILES = 100
_MAX_REPLY = _MAX_BYTES * 4 // 3 + 5_000_000
_START_SECONDS = 60  # a slow computer may need a while to start a container
_EXTRA_SECONDS = 10  # to end a run and collect its files
_PROXIES = ("HTTP_PROXY", "HTTPS_PROXY", "FTP_PROXY", "ALL_PROXY", "NO_PROXY")


class DockerCodeExecutionProvider(CodeExecutionProvider):
    """Needs Docker to be running. Downloads the image if it isn't there yet."""

    def __init__(
        self,
        config: CodeExecutionLayerConfig | None = None,
        *,
        observability: ObservabilityProvider | None = None,
        metrics: MetricsProvider | None = None,
    ) -> None:
        self._config = config or CodeExecutionLayerConfig()
        self.network = self._config.network
        self._observability = observability or NoopObservabilityProvider()
        self._metrics = metrics or NoopMetricsProvider()
        self._prepare()

    def _prepare(self) -> None:
        image = self._config.image
        system = _docker("version", "--format", "{{.Server.Os}}")
        if system.returncode:
            raise SandboxError(f"Docker isn't running: {_last_line(system.stderr)}")
        if system.stdout.strip() != "linux":
            raise SandboxError("Docker must be set to run Linux containers")
        if _docker("image", "inspect", image).returncode:
            with self._observability.start_span("code_execution.download", image=image):
                pulled = _docker("pull", "--quiet", image, timeout=1800)
                if pulled.returncode:
                    raise SandboxError(
                        f"couldn't download the image {image!r}: {_last_line(pulled.stderr)}"
                    )

    def run(self, code: str, *, files: Mapping[str, bytes] | None = None) -> CodeResult:
        return self._run(_Container(), code, files or {})

    async def arun(self, code: str, *, files: Mapping[str, bytes] | None = None) -> CodeResult:
        container = _Container()
        running = in_thread(self._run, container, code, files or {})
        try:
            return await asyncio.wrap_future(running)
        except asyncio.CancelledError:
            in_thread(container.stop)
            raise

    def _run(self, container: "_Container", code: str, files: Mapping[str, bytes]) -> CodeResult:
        job = {
            "code": code,
            "files": _encode(files),
            "timeout": self._config.timeout,
            "max_output": self._config.max_output_bytes,
            "max_bytes": _MAX_BYTES,
            "max_files": _MAX_FILES,
        }
        start = time.perf_counter()
        status = "error"
        try:
            with self._observability.start_span(
                "code_execution.run", image=self._config.image
            ) as span:
                result = self._run_container(container, job)
                status = result.stopped or ("ok" if result.ok else "failed")
                span.set(status=status, output_bytes=len(result.output), files=len(result.files))
                return result
        finally:
            elapsed = round((time.perf_counter() - start) * 1000, 2)
            self._metrics.increment("code_execution.runs", status=status)
            self._metrics.observe("code_execution.duration_ms", elapsed)

    def _run_container(self, container: "_Container", job: dict[str, Any]) -> CodeResult:
        with tempfile.TemporaryFile() as stdin:
            stdin.write(json.dumps(job).encode())
            stdin.seek(0)
            options = self._options(container.name)
            process = container.start([*options, self._config.image, *_COMMAND], stdin)
        errors = in_thread(_read_some, process.stderr)
        ended = False
        try:
            # The sandbox keeps to the time limit itself. These are for when it can't.
            with container.limit(_START_SECONDS):
                reply = process.stdout.read(1)
            with container.limit(self._config.timeout + _EXTRA_SECONDS):
                reply += process.stdout.read(_MAX_REPLY)
                if len(reply) <= _MAX_REPLY:
                    process.wait()
                    ended = not container.stopped.is_set()
        finally:
            if not ended:  # it says or takes too much, or this program is being stopped
                container.stop()
            process.stdout.close()
        message = errors.result()
        if container.overdue:
            return CodeResult(exit_code=None, stopped="time")
        if process.returncode == 125 or (process.returncode in (126, 127) and not reply):
            raise SandboxError(f"Docker couldn't run the code: {_last_line(message)}")
        if process.returncode == 137:
            return CodeResult(exit_code=None, stopped="memory")
        return _decode(reply)

    def _options(self, name: str) -> list[str]:
        config = self._config
        options = {
            "name": name,
            "label": "agentcrux",
            "pull": "never",  # _prepare() has seen to it
            "entrypoint": "python3",
            "network": "bridge" if config.network else "none",
            "user": "65534:65534",
            "cap-drop": "ALL",
            "security-opt": "no-new-privileges",
            "tmpfs": f"/tmp:rw,nosuid,nodev,mode=1777,size={config.disk_mb}m",
            "workdir": "/tmp",
            "memory": f"{config.memory_mb}m",
            "memory-swap": f"{config.memory_mb}m",  # the same, so no swap
            "cpus": f"{config.cpus:g}",
            # Many more, and they can fill the memory so well that nothing gets done.
            "pids-limit": "64",
            "ulimit": "core=0",
            "log-driver": "none",  # or else Docker keeps a copy of all output
        }
        variables = {
            "HOME": "/tmp",
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONUNBUFFERED": "1",
            # numpy would start a thread for each of the computer's processors.
            "OMP_NUM_THREADS": str(math.ceil(config.cpus)),
            "OPENBLAS_NUM_THREADS": str(math.ceil(config.cpus)),
            # Docker can be set to add these to every container, passwords included.
            **dict.fromkeys([*_PROXIES, *map(str.lower, _PROXIES)], ""),
        }
        return [
            "--rm",
            "--interactive",
            "--read-only",
            *(f"--{option}={value}" for option, value in options.items()),
            *(f"--env={variable}={value}" for variable, value in variables.items()),
        ]


_COMMAND = ["-I", "-c", _SCRIPT]


class _Container:
    """One container, and the `docker run` that is connected to it."""

    def __init__(self) -> None:
        self.name = f"agentcrux-{uuid4().hex}"
        self.stopped = threading.Event()
        self.overdue = False
        self._process: subprocess.Popen[bytes] | None = None
        self._lock = threading.Lock()

    def start(self, arguments: list[str], stdin: Any) -> "subprocess.Popen[bytes]":
        with self._lock:
            if self.stopped.is_set():
                raise SandboxError("the run was cancelled")
            try:
                self._process = subprocess.Popen(
                    ["docker", "run", *arguments],
                    stdin=stdin,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                )
            except OSError as exc:
                raise SandboxError(f"couldn't start Docker: {exc}") from exc
            return self._process

    @contextmanager
    def limit(self, seconds: float) -> Iterator[None]:
        """Stop the container if the block takes longer."""

        def give_up() -> None:
            self.overdue = True
            self.stop()

        timer = threading.Timer(seconds, give_up)
        timer.daemon = True
        timer.start()
        try:
            yield
        finally:
            timer.cancel()

    def stop(self) -> None:
        with self._lock:
            if self.stopped.is_set():
                return
            self.stopped.set()
        if self._process is None:
            return
        # First, as Docker waits until all output has been read.
        self._process.kill()
        self._process.wait()
        for _ in range(20):  # the container may only just be starting
            # This prints the name of what it removed.
            if self.name in _docker("rm", "--force", self.name).stdout:
                return
            time.sleep(0.25)


def _docker(*arguments: str, timeout: float = 60) -> "subprocess.CompletedProcess[str]":
    try:
        return subprocess.run(
            ["docker", *arguments],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
    except FileNotFoundError as exc:
        raise SandboxError(
            "running code needs Docker, which isn't installed: https://docs.docker.com/get-docker/"
        ) from exc
    except subprocess.TimeoutExpired as exc:
        raise SandboxError(f"Docker didn't answer within {timeout:g} seconds") from exc


def _read_some(pipe: Any) -> str:
    """The start of a stream. The rest is thrown away, so that it can't fill up."""
    with pipe:
        start = pipe.read(10_000)
        while pipe.read(65_536):
            pass
    return start.decode(errors="replace")


def _last_line(message: str) -> str:
    lines = [line for line in message.strip().splitlines() if "docker run --help" not in line]
    return lines[-1].strip() if lines else "it gave no reason"


def _encode(files: Mapping[str, bytes]) -> dict[str, str]:
    for name in files:
        if not _is_safe(name):
            raise ConfigError(f"{name!r} can't be the name of a file for the code")
    if sum(map(len, files.values())) > _MAX_BYTES:
        raise ConfigError(f"the files are larger than {_MAX_BYTES // 1_000_000} MB together")
    return {name: base64.b64encode(data).decode() for name, data in files.items()}


def _is_safe(name: str) -> bool:
    """Whether a file's name is plain, and stays within its folder."""
    parts = name.split("/")
    return len(name) <= 200 and all(re.fullmatch(r"\w[\w .()+,=@-]*", part) for part in parts)


def _decode(reply: bytes) -> CodeResult:
    """Read what the sandbox says. The code may have tampered with it."""
    try:
        found = json.loads(reply)
        files, skipped = {}, [str(name) for name in found["skipped"]]
        for name, data in found["files"].items():
            if _is_safe(name):
                files[name] = base64.b64decode(data)
            else:
                skipped.append(name)
        stopped, exit_code = found["stopped"], found["exit_code"]
        if stopped not in (None, "time", "memory") or not isinstance(exit_code, int | None):
            raise ValueError
        return CodeResult(str(found["output"]), exit_code, stopped, files, skipped)
    except (ValueError, KeyError, TypeError, AttributeError, RecursionError) as exc:
        raise SandboxError("the sandbox ended without a usable result") from exc
