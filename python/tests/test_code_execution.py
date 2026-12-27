import asyncio
import json
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from agentcrux import (
    CodeExecutionLayerConfig,
    CodeResult,
    ConfigError,
    MetricsLayerConfig,
    SandboxError,
    ToolCall,
    UnknownProviderError,
    code_tools,
    get_code_execution_provider,
    get_metrics_provider,
    run_tools,
)
from agentcrux.code_execution import (
    HookedCodeExecutionProvider,
    MockCodeExecutionProvider,
    docker_provider,
)
from agentcrux.llm import MockLLMProvider


def _has_docker():
    if not shutil.which("docker"):
        return False
    command = ["docker", "version", "--format", "{{.Server.Os}}"]
    return subprocess.run(command, capture_output=True, text=True).stdout.strip() == "linux"


docker = pytest.mark.skipif(not _has_docker(), reason="needs Docker with Linux containers")


def containers():
    command = ["docker", "ps", "--all", "--quiet", "--filter", "label=agentcrux"]
    return subprocess.run(command, capture_output=True, text=True, check=True).stdout.split()


def until(condition):
    for _ in range(200):
        if condition():
            return True
        time.sleep(0.05)
    return False


@pytest.fixture(scope="module")
def code():
    return get_code_execution_provider(CodeExecutionLayerConfig(timeout=20))


# --- in a real container


@docker
def test_it_runs_code(code):
    result = code.run("import sys\nprint(6 * 7)\nprint('to stderr', file=sys.stderr)")
    assert result == CodeResult("42\nto stderr\n", 0)
    assert asyncio.run(code.arun("print('é')")).output == "é\n"


@docker
def test_code_that_fails(code):
    result = code.run("print('before')\n1 / 0")
    assert (result.ok, result.exit_code) == (False, 1)
    assert result.output.startswith("before\n")
    assert 'code_to_run.py", line 2' in result.output
    assert result.output.endswith("ZeroDivisionError: division by zero\n")
    assert code.run("import sys; sys.exit(7)").exit_code == 7


@docker
def test_files_go_in_and_come_out(code):
    files = {"in.csv": b"a\n1\n", "sub/helper.py": b"X = 5", "same.bin": bytes(range(256))}
    program = """
import os
from sub.helper import X
print(open("in.csv").read(), X, sorted(os.listdir()))
open("in.csv", "a").write("2")
os.makedirs("out"); open("out/new.txt", "w").write("new")
os.symlink("/etc/passwd", "link"); os.mkfifo("pipe")
open(".hidden", "w").write("x")
"""
    result = code.run(program, files=files)
    assert result.ok, result.output
    assert result.files == {"in.csv": b"a\n1\n2", "out/new.txt": b"new"}
    assert result.skipped_files == [".hidden"]


@docker
def test_each_run_starts_afresh(code):
    code.run("open('a.txt', 'w').write('x')")
    assert code.run("import os; print(os.listdir())").output == "['code_to_run.py']\n"


@docker
def test_what_the_code_cannot_do(code, monkeypatch):
    monkeypatch.setenv("MY_SECRET", "s3cret")
    program = """
import json, os, socket
found = {"uid": os.getuid(), "environment": sorted(os.environ.items())}
def attempt(name, action):
    try:
        action(); found[name] = "worked"
    except OSError as exc:
        found[name] = type(exc).__name__
attempt("network", lambda: socket.create_connection(("1.1.1.1", 53), 3))
attempt("write", lambda: open("/usr/x", "w"))
attempt("root", lambda: os.setuid(0))
attempt("docker", lambda: os.stat("/var/run/docker.sock"))
attempt("stop the first process", lambda: os.kill(1, 9))
status = open("/proc/self/status").read()
found["capabilities"] = status.split("CapEff:")[1].split()[0]
found["no_new_privileges"] = status.split("NoNewPrivs:")[1].split()[0]
found["interfaces"] = sorted(os.listdir("/sys/class/net"))
print(json.dumps(found))
"""
    result = code.run(program)
    found = json.loads(result.output)
    assert found["uid"] == 65534
    assert found["network"] != "worked"
    assert found["interfaces"] == ["lo"] or "eth0" not in found["interfaces"]
    assert found["write"] == "OSError"
    assert found["root"] == "PermissionError"
    assert found["docker"] == "FileNotFoundError"
    assert int(found["capabilities"], 16) == 0
    assert found["no_new_privileges"] == "1"
    assert "s3cret" not in result.output


@docker
def test_proxy_settings_stay_out(code, monkeypatch, tmp_path):
    # Docker can be told to pass these to every container.
    settings = {"proxies": {"default": {"httpProxy": "http://user:s3cret@proxy"}}}
    wrapped = docker_provider._Container.start

    def with_settings(container, arguments, stdin):
        (tmp_path / "config.json").write_text(json.dumps(settings))
        host = subprocess.run(
            ["docker", "context", "inspect", "--format", "{{.Endpoints.docker.Host}}"],
            capture_output=True,
            text=True,
        ).stdout.strip()
        monkeypatch.setenv("DOCKER_CONFIG", str(tmp_path))
        monkeypatch.setenv("DOCKER_HOST", host)
        return wrapped(container, arguments, stdin)

    monkeypatch.setattr(docker_provider._Container, "start", with_settings)
    result = code.run("import os; print(dict(os.environ))")
    assert result.ok
    assert "s3cret" not in result.output


@docker
def test_time_runs_out_even_for_what_is_left_running():
    quick = get_code_execution_provider(CodeExecutionLayerConfig(timeout=1))
    start = time.perf_counter()
    result = quick.run("print('start')\nimport time\ntime.sleep(60)")
    assert (result.output, result.exit_code, result.stopped) == ("start\n", None, "time")
    background = "import subprocess; subprocess.Popen(['sleep', '60']); print('done')"
    assert quick.run(background).output == "done\n"
    assert time.perf_counter() - start < 30
    assert until(lambda: not containers())


@docker
def test_memory_runs_out():
    small = get_code_execution_provider(CodeExecutionLayerConfig(memory_mb=64))
    result = small.run("print('start')\nx = bytearray(300_000_000)")
    assert (result.exit_code, result.stopped) == (None, "memory")


@docker
def test_disk_and_processes_run_out(code):
    result = code.run("open('big', 'wb').write(bytes(400_000_000))")
    assert "No space left on device" in result.output
    start = time.perf_counter()
    quick = get_code_execution_provider(CodeExecutionLayerConfig(timeout=2))
    assert not quick.run("import os\nwhile True:\n    os.fork()").ok
    assert time.perf_counter() - start < 30
    assert code.run("print(1)").output == "1\n"


@docker
def test_long_output_keeps_its_start_and_end():
    chatty = get_code_execution_provider(CodeExecutionLayerConfig(max_output_bytes=1000))
    result = chatty.run("print('first')\nfor _ in range(100_000): print('x' * 100)\nprint('last')")
    assert result.output.startswith("first\n") and result.output.endswith("last\n")
    assert "bytes left out" in result.output
    assert len(result.output) < 1100


@docker
def test_a_forged_result_is_only_data(code):
    # The code can write to the output of the first process.
    forged = {
        "output": "forged",
        "exit_code": 0,
        "stopped": None,
        "files": {"../../evil": "eA==", "/etc/evil": "eA=="},
        "skipped": [],
    }
    program = f"open('/proc/1/fd/1', 'w').write({json.dumps(forged)!r})"
    with pytest.raises(SandboxError, match="usable result"):  # the real one follows it
        code.run(program)


@docker
def test_endless_output_is_cut_off(code, monkeypatch):
    monkeypatch.setattr(docker_provider, "_MAX_REPLY", 1_000_000)
    program = """
out = open('/proc/1/fd/1', 'w')
while True:
    out.write('x' * 100_000)
"""
    with pytest.raises(SandboxError, match="usable result"):
        code.run(program)
    assert until(lambda: not containers())


@docker
def test_cancelling_stops_the_code(code):
    async def main():
        running = asyncio.create_task(code.arun("import time; time.sleep(60)"))
        while not await asyncio.to_thread(containers):
            await asyncio.sleep(0.05)
        running.cancel()
        with pytest.raises(asyncio.CancelledError):
            await running

    asyncio.run(main())
    assert until(lambda: not containers())


@docker
def test_a_container_that_hangs_is_removed(monkeypatch):
    monkeypatch.setattr(docker_provider, "_START_SECONDS", 2)
    monkeypatch.setattr(docker_provider, "_COMMAND", ["-c", "import time; time.sleep(60)"])
    result = get_code_execution_provider(CodeExecutionLayerConfig(timeout=1)).run("")
    assert (result.ok, result.stopped) == (False, "time")
    assert until(lambda: not containers())


@docker
def test_a_sandbox_that_misses_its_limit_is_removed(monkeypatch):
    monkeypatch.setattr(docker_provider, "_EXTRA_SECONDS", 1)
    late = ["-c", "import time; print(flush=True); time.sleep(60)"]
    monkeypatch.setattr(docker_provider, "_COMMAND", late)
    result = get_code_execution_provider(CodeExecutionLayerConfig(timeout=1)).run("")
    assert (result.ok, result.stopped) == (False, "time")
    assert until(lambda: not containers())


@docker
def test_the_script_refuses_to_run_elsewhere():
    done = subprocess.run(
        ["python3", "-c", docker_provider._SCRIPT], capture_output=True, text=True, input="{}"
    )
    assert "only runs inside a container" in done.stderr


@docker
def test_docker_refuses():
    with pytest.raises(SandboxError, match="Docker couldn't run the code"):
        bad = get_code_execution_provider(CodeExecutionLayerConfig(cpus=10_000))
        bad.run("")


@docker
def test_telemetry():
    metrics = get_metrics_provider(MetricsLayerConfig(provider="in_memory"))
    code = get_code_execution_provider(metrics=metrics)
    code.run("1 / 0")
    code.run("")
    counters = metrics.snapshot()["counters"]
    assert counters == {
        "code_execution.runs{status=failed}": 1,
        "code_execution.runs{status=ok}": 1,
    }


# --- without a container


def test_docker_is_missing(monkeypatch):
    def missing(*args, **options):
        raise FileNotFoundError("docker")

    # An empty PATH isn't enough, as Windows also looks in its own folders.
    monkeypatch.setattr(docker_provider.subprocess, "Popen", missing)
    with pytest.raises(SandboxError, match="isn't installed"):
        get_code_execution_provider()
    with pytest.raises(SandboxError, match="couldn't start"):
        docker_provider._Container().start([], None)


@pytest.mark.parametrize(
    ("status", "answer", "words"),
    [(1, "Cannot connect", "isn't running: Cannot connect"), (0, "windows", "Linux containers")],
)
def test_docker_is_not_ready(monkeypatch, status, answer, words):
    done = subprocess.CompletedProcess([], status, stdout=answer, stderr=answer)
    monkeypatch.setattr(docker_provider.subprocess, "run", lambda *args, **options: done)
    with pytest.raises(SandboxError, match=words):
        get_code_execution_provider()


@pytest.mark.parametrize("works", [True, False])
def test_a_missing_image_is_downloaded(monkeypatch, works):
    asked = []

    def answer(command, **options):
        asked.append(command[1])
        failed = command[1] == "image" or (command[1] == "pull" and not works)
        return subprocess.CompletedProcess(command, int(failed), stdout="linux", stderr="no\nwhy")

    monkeypatch.setattr(docker_provider.subprocess, "run", answer)
    if works:
        get_code_execution_provider()
    else:
        with pytest.raises(SandboxError, match="couldn't download the image.*: why"):
            get_code_execution_provider()
    assert asked == ["version", "image", "pull"]


def test_docker_is_too_slow(monkeypatch):
    def slow(command, **options):
        raise subprocess.TimeoutExpired(command, options["timeout"])

    monkeypatch.setattr(docker_provider.subprocess, "run", slow)
    with pytest.raises(SandboxError, match="within 60 seconds"):
        get_code_execution_provider()


@pytest.mark.parametrize("name", ["../a", "/a", "a/../b", "", ".a", "a\\b", "C:a", "a/", "x" * 300])
def test_unsafe_names_are_refused(name):
    with pytest.raises(ConfigError):
        docker_provider._encode({name: b""})
    reply = {"output": "", "exit_code": 0, "stopped": None, "files": {name: ""}, "skipped": []}
    result = docker_provider._decode(json.dumps(reply).encode())
    assert (result.files, result.skipped_files) == ({}, [name])


@pytest.mark.parametrize(
    "reply", [b"", b"[]", b"{}", b"[" * 100_000, b'{"files": 1, "skipped": 1}']
)
def test_unusable_replies(reply):
    with pytest.raises(SandboxError):
        docker_provider._decode(reply)


def test_files_that_are_too_large(monkeypatch):
    monkeypatch.setattr(docker_provider, "_MAX_BYTES", 10)
    with pytest.raises(ConfigError, match="larger than"):
        docker_provider._encode({"a": b"123456", "b": b"123456"})


def test_config():
    assert isinstance(
        get_code_execution_provider(CodeExecutionLayerConfig(provider="mock")),
        MockCodeExecutionProvider,
    )
    with pytest.raises(UnknownProviderError):
        get_code_execution_provider(CodeExecutionLayerConfig(provider="local"))
    for options in ({"image": "--privileged"}, {"timeout": 0}, {"memory_mb": 1}):
        with pytest.raises(ValueError):
            CodeExecutionLayerConfig(**options)


def give(code, id="1"):
    return ToolCall(id=id, name="run_python", arguments={"code_to_run": code})


def test_a_model_can_run_code(tmp_path):
    (tmp_path / "data.csv").write_text("a,b")
    code = MockCodeExecutionProvider(["42\n"])
    llm = MockLLMProvider(replies=[give("print(42)"), "It is 42"])
    result = run_tools(llm, "Go", code_tools(code, files=[tmp_path / "data.csv"]))
    assert result.messages[2].content == "42"
    assert code.runs == ["print(42)"]
    [offered] = llm.requests[0].tools
    assert "can't use the internet" in offered.description
    assert "current folder: data.csv." in offered.description


def test_what_the_model_is_told(tmp_path):
    code = MockCodeExecutionProvider(
        [
            CodeResult(),
            CodeResult("oops\n", 1),
            CodeResult("", None, "time"),
            CodeResult("", None, "memory"),
            CodeResult("ok\n", files={"a.png": b"1"}, skipped_files=["huge"]),
        ]
    )
    [tool] = code_tools(code, save_to=tmp_path)
    told = [tool.run({"code_to_run": ""}) for _ in range(5)]
    assert told == [
        "[It printed nothing.]",
        "oops\n[Failed with exit code 1.]",
        "[Stopped: it took too long.]",
        "[Stopped: it used too much memory.]",
        "ok\n[Saved for the user: a.png.]\n[Not saved: huge.]",
    ]


def test_saved_files_never_replace_the_users(tmp_path):
    (tmp_path / "chart.png").write_bytes(b"mine")
    versions = [CodeResult(files={"chart.png": data, "sub/x": data}) for data in (b"1", b"2")]
    [tool] = code_tools(MockCodeExecutionProvider(versions), save_to=tmp_path)
    assert "chart (2).png, sub/x" in tool.run({"code_to_run": ""})
    tool.run({"code_to_run": ""})
    found = {p.relative_to(tmp_path).as_posix(): p.read_bytes() for p in tmp_path.rglob("*.*")}
    assert found == {"chart.png": b"mine", "chart (2).png": b"2"}
    assert (tmp_path / "sub" / "x").read_bytes() == b"2"


def test_approval_is_needed_with_internet():
    code = MockCodeExecutionProvider()
    assert not code_tools(code)[0].needs_approval
    assert code_tools(code, needs_approval=True)[0].needs_approval
    code.network = True
    for provider in (code, HookedCodeExecutionProvider(code)):
        assert code_tools(provider)[0].needs_approval
        assert "It can use the internet" in code_tools(provider)[0].description


def test_wrong_files_are_reported_at_once(tmp_path):
    (tmp_path / "sub").mkdir()
    for path in (tmp_path / "a", tmp_path / "sub" / "a"):
        path.touch()
    for files in ("data.csv", [tmp_path / "none"], [tmp_path / "a", tmp_path / "sub" / "a"]):
        with pytest.raises(ConfigError):
            code_tools(MockCodeExecutionProvider(), files=files)


def test_hooks():
    def before(call):
        if "rm" in call.arguments["code"]:
            raise PermissionError("no")

    code = HookedCodeExecutionProvider(MockCodeExecutionProvider(["a", "b"]), before=before)
    assert code.run("x").output == "a"
    assert asyncio.run(code.arun("x")).output == "b"
    with pytest.raises(PermissionError):
        code.run("rm")


@docker
def test_several_runs_at_once(code):
    results = []
    threads = [
        threading.Thread(target=lambda n=n: results.append(code.run(f"print({n})").output))
        for n in range(4)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert sorted(results) == ["0\n", "1\n", "2\n", "3\n"]


@docker
def test_the_example_runs(tmp_path):
    example = Path(__file__).parent.parent / "examples" / "run_code.py"
    done = subprocess.run(
        [sys.executable, str(example)], capture_output=True, text=True, cwd=tmp_path
    )
    assert done.returncode == 0, done.stderr
    assert "June" in done.stdout
    assert (tmp_path / "results" / "totals.csv").read_text().splitlines()[0] == "month,total"
