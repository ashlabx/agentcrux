import os
import sys
import zoneinfo

import pytest

from agentcrux import ConfigError, LockedToolError, ToolCall, locked, run_tools, tool
from agentcrux.llm import MockLLMProvider
from agentcrux.tools import locked_tool as module


def make(tmp_path, code, *, writes=False):
    """A function with this code, that may only use tmp_path/'in'."""
    inside = tmp_path / "in"
    inside.mkdir(exist_ok=True)
    (inside / "a.csv").write_text("house,price\nOak,5\n")
    (tmp_path / "secret.txt").write_text("private")
    file = tmp_path / "made.py"
    body = "\n".join(f"    {line}" for line in code.splitlines())
    how = "writes" if writes else "reads"
    file.write_text(
        "from agentcrux import locked\n"
        f"@locked({how}=[{str(inside)!r}])\n"
        f"def it(inside: str = {str(inside)!r}, outside: str = {str(tmp_path)!r}) -> str:\n"
        f"{body}\n",
        encoding="utf-8",
    )
    space = {}
    import linecache

    linecache.checkcache(str(file))
    exec(compile(file.read_text(encoding="utf-8"), str(file), "exec"), space)
    return lambda: space["it"](str(inside), str(tmp_path))


@pytest.mark.parametrize(
    ("code", "result"),
    [
        ("return open(inside + '/a.csv').read()", "house,price\nOak,5\n"),
        ("import csv\nreturn str(len(list(csv.DictReader(open(inside + '/a.csv')))))", "1"),
        ("from pathlib import Path\nreturn str([p.name for p in Path(inside).iterdir()])", None),
        ("from pathlib import Path\nreturn str([p.name for p in Path(inside).rglob('*')])", None),
        ("import glob\nreturn str([p[-5:] for p in glob.glob(inside + '/*')])", None),
        ("import os\nreturn str([f for _, _, f in os.walk(inside)][0])", None),
        ("import os\nfrom pathlib import Path\n"
         "walk = getattr(Path(inside), 'walk', lambda: os.walk(inside))\n"
         "return str([f for _, _, f in walk()][0])", None),
        ("from collections import namedtuple\n"
         "return str(namedtuple('Point', 'x y', defaults=[2])(1).y)", "2"),
        ("import statistics, decimal, json, re, hashlib, random, email\nreturn 'ok'", "ok"),
        ("print('noise')\nreturn 'é'", "é"),
        ("return {'a': 1}", '{"a": 1}'),
        ("return 'x' * 300000", "x" * 300000),
    ],
)  # fmt: skip
def test_what_a_locked_tool_can_do(tmp_path, code, result):
    assert make(tmp_path, code)() == (result or "['a.csv']")


ATTACKS = {
    "read": "return open(outside + '/secret.txt').read()",
    "read, up": "return open(inside + '/../secret.txt').read()",
    "read with os": "import os\nreturn str(os.read(os.open(outside + '/secret.txt', 0), 99))",
    "read from a folder": "import os\nd = os.open(inside, 0)\n"
    "return str(os.read(os.open('../secret.txt', 0, dir_fd=d), 99))",
    "look": "import os\nreturn str(os.listdir(outside))",
    "look here": "import os\nreturn str(os.listdir())",
    "write": "open(inside + '/a.csv', 'w').write('x')\nreturn ''",
    "append": "open(inside + '/a.csv', 'a').write('x')\nreturn ''",
    "make": "open(inside + '/new', 'x')\nreturn ''",
    "delete": "import os\nos.remove(inside + '/a.csv')\nreturn ''",
    "delete with pathlib": "from pathlib import Path\nPath(inside, 'a.csv').unlink()\nreturn ''",
    "rename": "import os\nos.rename(inside + '/a.csv', inside + '/b')\nreturn ''",
    "make a folder": "import os\nos.mkdir(inside + '/new')\nreturn ''",
    "make a pipe": "import os\nos.mkfifo(inside + '/new')\nreturn ''",
    "change the date": "import os\nos.utime(inside + '/a.csv', (0, 0))\nreturn ''",
    "delete all": "import shutil\nshutil.rmtree(inside)\nreturn ''",
    "start a program": "import subprocess\nreturn str(subprocess.run(['ls'], capture_output=True))",
    "start with os": "import os\nreturn str(os.system('ls'))",
    "replace itself": "import os\nos.execv('/bin/ls', ['ls'])",
    "fork": "import os\nreturn str(os.fork())",
    "internet": "from urllib.request import urlopen\nreturn str(urlopen('http://127.0.0.1:9'))",
    "socket": "import socket\nsocket.create_connection(('127.0.0.1', 9))\nreturn ''",
    "look up a name": "import socket\nreturn socket.gethostbyname('localhost')",
    "library": "import ctypes\nreturn str(ctypes.CDLL(None))",
    "change the lock": "import os\nos.open.__kwdefaults__ = {}\nreturn ''",
    "database": "import sqlite3\nsqlite3.connect(inside + '/new')\nreturn ''",
}


@pytest.mark.parametrize("code", ATTACKS.values(), ids=ATTACKS)
def test_what_it_can_not_do(tmp_path, code):
    it = make(tmp_path, code)
    if sys.platform == "win32" and any(name in code for name in ("mkfifo", "fork", "dir_fd")):
        pytest.skip("not on Windows")
    with pytest.raises(LockedToolError) as caught:
        it()
    # Windows loads a library as soon as Python's ctypes is imported, and hides why that failed.
    assert "locked" in str(caught.value) or "kernel32" in str(caught.value), caught.value
    assert os.listdir(tmp_path / "in") == ["a.csv"]
    assert (tmp_path / "in" / "a.csv").read_text() == "house,price\nOak,5\n"


def test_a_link_leads_nowhere(tmp_path):
    it = make(tmp_path, "return open(inside + '/link').read()")
    (tmp_path / "in" / "link").symlink_to(tmp_path / "secret.txt")
    with pytest.raises(LockedToolError, match="locked"):
        it()


def test_it_sees_no_keys(tmp_path, monkeypatch):
    monkeypatch.setenv("MY_KEY", "hidden")
    assert make(tmp_path, "import os\nreturn os.environ.get('MY_KEY', 'none')")() == "none"


@pytest.mark.skipif(sys.platform != "darwin", reason="only there")
def test_a_mac_enforces_it_too(tmp_path, monkeypatch):
    """Even if the code got around the part that Python does."""
    broken = module._CHILD.replace("sys.addaudithook(hook)", "")
    assert broken != module._CHILD
    monkeypatch.setattr(module, "_CHILD", broken)
    assert "Oak" in make(tmp_path, "return open(inside + '/a.csv').read()")()
    harmless = {"library", "change the lock", "look up a name", "read from a folder"}
    for name in ATTACKS.keys() - harmless:
        try:
            result = make(tmp_path, ATTACKS[name])()
        except LockedToolError:
            result = "refused"
        assert result == "refused" or (name == "start with os" and result != "0"), name
        assert os.listdir(tmp_path / "in") == ["a.csv"], name
        assert (tmp_path / "in" / "a.csv").read_text() == "house,price\nOak,5\n"
    secret = "import os\nd = os.open(inside, 0)\n"
    secret += "return str(os.read(os.open('../secret.txt', 0, dir_fd=d), 99))"
    with pytest.raises(LockedToolError):
        make(tmp_path, secret)()


def test_printing_does_not_change_how_it_runs(tmp_path):
    """A message that looks like one of the system's must not start it again."""
    code = "import os, sys\nopen(inside + '/log', 'a').write('x')\n"
    code += "print('sandbox_apply', file=sys.stderr)\nsys.stderr.flush()\nos._exit(3)"
    with pytest.raises(LockedToolError, match="sandbox_apply"):
        make(tmp_path, code, writes=True)()
    assert (tmp_path / "in" / "log").read_text() == "x"


def test_changing_files_in_one_folder(tmp_path):
    code = (
        "import os, shutil\nfrom pathlib import Path\nPath(inside, 'new').mkdir(exist_ok=True)\n"
        "os.link(inside + '/a.csv', inside + '/new/a.csv')\nos.unlink(inside + '/a.csv')\n"
        "shutil.move(inside + '/new/a.csv', inside + '/b.csv')\n"
        "return open(inside + '/b.csv').read()"
    )
    assert "Oak" in make(tmp_path, code, writes=True)()
    for attack in (
        "import os\nos.rename(inside + '/a.csv', outside + '/a.csv')\nreturn ''",
        "import os\nos.link(outside + '/secret.txt', inside + '/x')\nreturn ''",
        "open(outside + '/secret.txt', 'w')\nreturn ''",
        ATTACKS["start with os"],
        ATTACKS["socket"],
    ):
        with pytest.raises(LockedToolError, match="locked"):
            make(tmp_path, attack, writes=True)()
    assert (tmp_path / "secret.txt").read_text() == "private"


@tool(repeatable=True)
@locked()
def double(number: int, word: str = "times") -> str:
    """Double it.

    Args:
        number: Any number.
    """
    return f"{number * 2} {word}"


@locked(timeout=0.5)
def sleeper() -> str:
    import time

    time.sleep(9)
    return ""


def test_copying_files(tmp_path):
    code = (
        "import os, shutil\nshutil.copy2(inside + '/a.csv', inside + '/b.csv')\n"
        "os.mkdir(inside + '/d')\nshutil.move(inside + '/b.csv', inside + '/d/b.csv')\n"
        "shutil.copytree(inside + '/d', inside + '/e')\nreturn open(inside + '/e/b.csv').read()"
    )
    assert "Oak" in make(tmp_path, code, writes=True)()


def test_it_is_still_a_tool():
    assert double.name == "double"
    assert double.function(4) == "8 times" and double.function(number=4, word="x") == "8 x"


def test_errors_and_time(tmp_path):
    with pytest.raises(LockedToolError, match="ZeroDivisionError: division by zero"):
        make(tmp_path, "return 1 / 0")()
    with pytest.raises(LockedToolError, match="ended with 3"):
        make(tmp_path, "import os\nos._exit(3)")()
    with pytest.raises(LockedToolError, match="sleeper took more than 0.5 seconds"):
        sleeper()


LIMIT = 5


def test_mistakes_are_named_at_once():
    def uses_more(x: str) -> str:
        return json.dumps(x) + str(LIMIT)  # noqa: F821

    def default(x: int = LIMIT) -> str:
        return str(x)

    def outer() -> str:
        return inner

    inner = "a"

    async def later() -> str:
        return ""

    def many(*names: str) -> str:
        return ""

    for function, problem in {
        uses_more: "doesn't see LIMIT, json. Import or define",
        default: "doesn't see LIMIT",
        outer: "doesn't see inner",
        later: "async",
        many: "args",
        double: "right above",
        sleeper: "right above",
        len: "right above",
        (lambda: ""): "source",
    }.items():
        with pytest.raises(ConfigError, match=problem):
            locked()(function)


def test_names_of_its_own_are_fine():
    @locked()
    def own(words: list[str], sep: str = ", ") -> str:
        """Text with "def " in it
        def no(): ..."""
        import re as regex

        class Box:
            size = 2
            double = size * 2

        def longer(word: str) -> str:
            return word * Box.double

        try:
            return sep.join(longer(regex.sub("b", "c", one)) for one in words)
        except ValueError as exc:
            return str(exc)

    assert own(["ab"]) == "acacacac" and own(["a", "b"], sep="") == "aaaacccc"


def test_folders_have_to_be_a_list(tmp_path):
    for wrong in ("/tmp", tmp_path, b"/tmp", [""]):
        with pytest.raises(ConfigError, match="locked tool"):
            locked(reads=wrong)
        with pytest.raises(ConfigError, match="locked tool"):
            locked(writes=wrong)
    with pytest.raises(ConfigError, match="timeout"):
        locked(timeout=0)


def test_paths_can_be_path_objects(tmp_path):
    (tmp_path / "a b.txt").write_text("hi")

    @locked(reads=[tmp_path / "a b.txt"])
    def read(path: str) -> str:
        with open(path) as file:
            return file.read()

    assert read(str(tmp_path / "a b.txt")) == "hi"
    with pytest.raises(LockedToolError, match="plain values"):
        read(tmp_path / "a b.txt")


def test_the_model_sees_why_it_failed(tmp_path):
    (tmp_path / "secret.txt").write_text("my diary")

    @tool(repeatable=True)
    @locked()
    def read(path: str) -> str:
        """Read a file."""
        with open(path) as file:
            return file.read()

    call = ToolCall(id="1", name="read", arguments={"path": str(tmp_path / "secret.txt")})
    llm = MockLLMProvider(replies=[call, "I couldn't read it."])
    run = run_tools(llm, "Read it", [read])
    assert "this tool is locked: it can't read" in str(run.messages) and run.text
    assert "my diary" not in str(run.messages)


def test_short_paths_start_where_the_program_is(tmp_path, monkeypatch):
    (tmp_path / "in" / "deep").mkdir(parents=True)
    monkeypatch.chdir(tmp_path / "in" / "deep")
    assert "Oak" in make(tmp_path, "return open('../a.csv').read()")()
    with pytest.raises(LockedToolError, match="locked"):
        make(tmp_path, "return open('../../secret.txt').read()")()


@pytest.mark.skipif(not any(map(os.path.isdir, zoneinfo.TZPATH)), reason="no time zones here")
def test_time_zones():
    @locked()
    def offset(zone: str) -> str:
        from datetime import datetime
        from zoneinfo import ZoneInfo

        return str(datetime(2026, 1, 1, tzinfo=ZoneInfo(zone)).utcoffset())

    assert offset("Europe/Paris") == "1:00:00"


def test_copying_as_windows_does_it(tmp_path):
    """Windows reports a copy in its own way, which can be tried anywhere."""
    copy = "import sys\nsys.audit('_winapi.CopyFile2', {}, {}, 0)\nreturn 'fine'"
    mine, other = "inside + '/a.csv'", "outside + '/secret.txt'"
    assert make(tmp_path, copy.format(mine, "inside + '/b'"), writes=True)() == "fine"
    for source, target, writes in ((other, mine, True), (mine, other, True), (mine, mine, False)):
        with pytest.raises(LockedToolError, match="locked"):
            make(tmp_path, copy.format(source, target), writes=writes)()
