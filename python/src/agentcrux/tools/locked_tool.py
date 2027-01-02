"""Tools that can only reach the folders that they are given."""

import ast
import builtins
import dis
import functools
import inspect
import json
import os
import subprocess
import sys
import sysconfig
import zoneinfo
from collections.abc import Callable, Sequence
from pathlib import Path
from types import CodeType
from typing import Any, TypeVar

from ..errors import ConfigError, LockedToolError

F = TypeVar("F", bound=Callable[..., Any])
_SANDBOX = "/usr/bin/sandbox-exec"
_MAC = ("/System", "/usr", "/opt", "/Library/Frameworks", "/dev", "/private/var/db")
"""What Python itself needs on a Mac. None of it belongs to the user."""

# Python reports what it is about to do to the hook. What isn't known to be harmless is refused.
_CHILD = r"""
import json, os, sys
job = json.loads(sys.stdin.buffer.read())
out = os.dup(1)
os.dup2(2, 1)
WRITING = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND
FINE = {
    "import", "compile", "exec", "marshal.loads", "marshal.load", "code.__new__", "builtins.id",
    "object.__getattr__", "sys._getframe", "sys._getframemodulename", "time.sleep", "glob.glob",
    "glob.glob/2", "pathlib.Path.glob", "pathlib.Path.rglob", "pathlib.Path.walk", "os.walk",
    "shutil.copyfile", "shutil.copymode", "shutil.copystat", "shutil.copytree", "shutil.move",
    "tempfile.mkstemp", "tempfile.mkdtemp",
}
# How many paths come first, and which arguments would name them relative to an open folder.
CHANGES = {
    "os.remove": (1, (1,)), "os.rmdir": (1, (1,)), "os.mkdir": (1, (2,)), "os.truncate": (1, ()),
    "os.rename": (2, (2, 3)), "os.link": (2, (2, 3)), "os.symlink": (2, (2,)),
    "os.chmod": (1, (2,)), "os.utime": (1, (3,)), "os.chflags": (1, ()), "os.setxattr": (1, ()),
}

def check(path, folders, what):
    # A Mac may not let it ask where it is. It can't go anywhere else.
    real = os.path.realpath(os.path.join(job["here"], os.fsdecode(path)))
    if not any(real == one or real.startswith(one.rstrip(os.sep) + os.sep) for one in folders):
        raise PermissionError(f"this tool is locked: it can't {what} {real}")

def hook(event, args, reads=(*job["reads"], *job["writes"], *job["python"]),
         writes=tuple(job["writes"])):
    if event == "open":
        path, _, flags = args
        if not isinstance(path, int):
            change = (flags or 0) & WRITING
            check(path, writes if change else reads, "change" if change else "read")
    elif event in ("os.listdir", "os.scandir"):
        check("." if args[0] is None else args[0], reads, "look into")
    elif event in ("os.listxattr", "os.getxattr"):  # copying a file does this on Linux
        check(args[0], reads, "read")
    elif event == "_winapi.CopyFile2":  # and this on Windows
        check(args[0], reads, "read")
        check(args[1], writes, "change")
    elif event in CHANGES:
        count, relative = CHANGES[event]
        if any(args[i] != -1 for i in relative):
            raise PermissionError("this tool is locked: it needs whole paths")
        for path in args[:count]:
            check(path, writes, "change")
    elif event in ("object.__setattr__", "object.__delattr__"):
        if any(args[0] is one for one in (hook, check, refuse, open_whole)):
            raise PermissionError("this tool is locked: it can't change the lock")
    elif event not in FINE:
        raise PermissionError(f"this tool is locked: it can't use {event}")

def refuse(*args, **kwargs):
    raise PermissionError("this tool is locked: it can't do this")

def open_whole(path, flags, mode=0o777, *, dir_fd=None, _open=os.open):
    return refuse() if dir_fd is not None else _open(path, flags, mode)

os.open = open_whole
for name in ("mkfifo", "mknod"):  # Python doesn't report these
    if hasattr(os, name):
        setattr(os, name, refuse)
code = compile("from __future__ import annotations\n" + job["source"], "tool", "exec")
space = {"__name__": "tool"}
sys.modules["__main__"] = type(sys)("__main__")  # so that the tool doesn't find the hook
sys.addaudithook(hook)
try:
    exec(code, space)
    result = space[job["name"]](**job["arguments"])
    answer = {"result": result if isinstance(result, str) else json.dumps(result, default=str)}
except Exception as exc:
    answer = {"error": f"{type(exc).__name__}: {exc}"}
data = json.dumps(answer).encode()
while data:
    data = data[os.write(out, data):]
"""


def locked(
    *,
    reads: Sequence[str | os.PathLike[str]] = (),
    writes: Sequence[str | os.PathLike[str]] = (),
    timeout: float = 60,
) -> Callable[[F], F]:
    """Run a function in a program of its own, which can only reach these files and folders.

        @tool
        @locked(reads=["~/invoices"], writes=["~/reports"])
        def add_up(month: str) -> str: ...

    reads     what it can read
    writes    what it can read and change
    timeout   seconds before it is stopped

    It can't use the internet, start programs or see environment variables. It has only Python's
    standard library, and has to import what it needs itself, as it sees nothing else of the file
    that it is in. Arguments have to be plain values, as in JSON. It returns a text, and anything
    else becomes JSON.

    On a Mac, the system enforces this. Elsewhere, only Python does: that stops mistakes, but not
    code that is written to break out.
    """
    can_read, can_write = _folders("reads", reads), _folders("writes", writes)
    if not timeout > 0:
        raise ConfigError("the timeout of a locked tool should be more than 0")

    def lock(function: F) -> F:
        source, signature = _source(function), inspect.signature(function)

        @functools.wraps(function)
        def run(*args: Any, **kwargs: Any) -> str:
            given = signature.bind(*args, **kwargs).arguments
            return _run(source, function.__name__, given, can_read, can_write, timeout)

        return run  # type: ignore[return-value]

    return lock


def _folders(name: str, paths: Sequence[str | os.PathLike[str]]) -> list[str]:
    # A single text is a list of letters too, and its "/" would open the whole disk.
    if isinstance(paths, (str, bytes, os.PathLike)):
        raise ConfigError(f"{name} of a locked tool should be a list, such as [{str(paths)!r}]")
    if not all(os.fspath(path) for path in paths):
        raise ConfigError(f"{name} of a locked tool has an empty path")
    return [_real(path) for path in paths]


def _real(path: str | os.PathLike[str]) -> str:
    return str(Path(path).expanduser().resolve())


def _source(function: Callable[..., Any]) -> str:
    """The function alone. An error now if it couldn't work on its own."""
    if not inspect.isfunction(function) or hasattr(function, "__wrapped__"):
        raise ConfigError("@locked has to come right above the function, below @tool and others")
    name = function.__name__
    if inspect.iscoroutinefunction(function) or inspect.isasyncgenfunction(function):
        raise ConfigError(f"{name} can't be locked, as it is async")
    kinds = {one.kind for one in inspect.signature(function).parameters.values()}
    if kinds - {inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY}:
        raise ConfigError(f"{name} can't be locked, as it uses *args, **kwargs or '/'")
    try:
        text = inspect.getsource(function)
        # Within a class or another function, the lines are indented.
        [made] = _parse(text)
    except (OSError, TypeError, SyntaxError, ValueError) as exc:
        raise ConfigError(f"{name} can't be locked, as its source can't be read") from exc
    made.decorator_list = []
    source = ast.unparse(made)
    code = compile(f"from __future__ import annotations\n{source}", name, "exec")
    if missing := sorted(_names(code) - set(dir(builtins)) - {name, "__name__"}):
        raise ConfigError(
            f"{name} is locked, so it doesn't see {', '.join(missing)}. "
            "Import or define what it needs inside the function"
        )
    return source


def _parse(text: str) -> list[ast.FunctionDef]:
    body = ast.parse(f"if 1:\n{text}" if text[:1].isspace() else text).body
    if isinstance(body[0], ast.If):
        body = body[0].body
    return [one for one in body if isinstance(one, ast.FunctionDef)]


def _names(code: CodeType) -> set[str]:
    """The names that the code takes from outside."""
    steps = list(dis.get_instructions(code))
    made = {one.argval for one in steps if one.opname in ("STORE_NAME", "STORE_GLOBAL")}
    used = {one.argval for one in steps if one.opname in ("LOAD_NAME", "LOAD_GLOBAL")}
    inner = [_names(one) for one in code.co_consts if isinstance(one, CodeType)]
    return used.union(*inner) - made


def _run(
    source: str,
    name: str,
    arguments: dict[str, Any],
    reads: list[str],
    writes: list[str],
    timeout: float,
) -> str:
    python = {sysconfig.get_path("stdlib"), sysconfig.get_path("platstdlib"), sys.base_prefix}
    system = sorted({_real(path) for path in (*python, *zoneinfo.TZPATH)})
    job = {
        "source": source,
        "name": name,
        "arguments": arguments,
        "reads": reads,
        "writes": writes,
        "python": system,
        "here": os.getcwd(),
    }
    try:
        data = json.dumps(job).encode()
    except (TypeError, ValueError) as exc:
        raise LockedToolError(f"{name} is locked, so it only takes plain values: {exc}") from exc
    command = [sys.executable, "-I", "-S", "-B", "-X", "utf8", "-c", _CHILD]
    if _has_sandbox():
        command = [_SANDBOX, "-p", _profile([*reads, *system], writes), *command]
    # Not the rest, as keys are often kept there.
    env = {n: os.environ[n] for n in ("HOME", "USERPROFILE", "SYSTEMROOT", "TZ") if n in os.environ}
    try:
        done = subprocess.run(command, input=data, env=env, capture_output=True, timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        raise LockedToolError(f"{name} took more than {timeout:g} seconds") from exc
    try:
        answer = json.loads(done.stdout)
    except ValueError as exc:
        lines = done.stderr.decode("utf-8", "replace").strip().splitlines()
        raise LockedToolError(lines[-1] if lines else f"it ended with {done.returncode}") from exc
    if "error" in answer:
        raise LockedToolError(answer["error"])
    return str(answer["result"])


@functools.cache
def _has_sandbox() -> bool:
    """Only on a Mac, and not if this program is in a sandbox itself."""
    if sys.platform != "darwin" or not os.path.exists(_SANDBOX):
        return False
    test = [_SANDBOX, "-p", "(version 1)(allow default)", "/usr/bin/true"]
    return subprocess.run(test, capture_output=True).returncode == 0


def _profile(reads: list[str], writes: list[str]) -> str:
    """The rules for the sandbox of a Mac. The last one that fits counts."""

    def paths(some: Sequence[str]) -> str:
        return " ".join(f"(subpath {json.dumps(path, ensure_ascii=False)})" for path in some)

    python = [sys.base_prefix, _real(sys.base_prefix), os.path.dirname(sys.executable)]
    python.append(os.path.dirname(_real(sys.executable)))
    rules = [
        "(version 1)",
        "(allow default)",
        "(deny network*)",
        "(deny process-fork)",
        "(deny process-exec*)",
        f"(allow process-exec* {paths(python)})",
        "(deny appleevent-send)",
        "(deny file-write*)",
        "(deny file-read-data)",
        f"(allow file-read-data {paths([*_MAC, *python, *reads, *writes])})",
        '(allow file-read-data (literal "/"))',
        '(allow file-write-data (literal "/dev/null"))',
    ]
    if writes:
        rules.append(f"(allow file-write* {paths(writes)})")
    return "\n".join(rules)
