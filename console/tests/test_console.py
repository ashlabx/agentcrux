"""The console: several projects, who can get in, and the command."""
# ruff: noqa: F401, F811

import http.client
import json
import os
import re
import sqlite3
import subprocess
import sys
import threading
from contextlib import closing
from importlib.resources import files
from pathlib import Path
from urllib.parse import urlencode

import pytest
from agentcrux import ConfigError
from agentcrux.dbos import agent_step
from test_dbos import call, chats, paid, pay, script, start, url, wait_for_questions

from agentcrux_console import Console, ConsoleServer, Project, Store, Telemetry, folders
from agentcrux_console.cli import main


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path / "home")


@pytest.fixture
def console(start, chats, store, tmp_path):
    chats.recent()
    store.add(str(tmp_path / "dbos.db"), "shop", str(tmp_path / "chats.db"))
    console = Console(store, Telemetry(tmp_path / "home"))
    yield console
    console.close()


@pytest.fixture
def server(console):
    with ConsoleServer(console, 0) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        yield server
        server.shutdown()


def request(server, method, path, body=None, **headers):
    connection = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=10)
    allowed = {"X-Agentcrux-Secret": server.secret}
    headers = {name.replace("_", "-"): value for name, value in headers.items()}
    try:
        connection.request(method, path, body, {**allowed, **headers})
        response = connection.getresponse()
        return response.status, response.read(), response.headers
    finally:
        connection.close()


# --- several projects


def test_one_broken_project_does_not_hide_the_others(console, start, store, tmp_path):
    broken = tmp_path / "broken"
    broken.mkdir()
    (broken / "workflows.db").write_text("this isn't a database, " * 100)
    store.add(str(broken))
    start(lambda: "ok").get_result()
    projects = {p["name"]: p["problem"] for p in console.overview()["projects"]}
    assert projects["shop"] == "" and projects["broken"]
    assert [(r["project"], r["id"]) for r in console.runs()["runs"]] == [("shop", "w")]
    (broken / "workflows.db").unlink()
    store.remove("broken")
    assert len(console.overview()["projects"]) == 1


def test_runs_of_all_projects_or_one(console, start, store, tmp_path):
    store.add(str(tmp_path / "dbos.db"), "copy")
    for id in ("a", "b"):
        start(lambda: None, id).get_result()

    def found(**options):
        result = console.runs(**options)
        assert not result["cut"]
        return [(r["project"], r["id"]) for r in result["runs"]], result["more"]

    runs, more = found()
    assert not more and len(runs) == 4
    for name in ("copy", "shop"):  # older SQLite versions only store whole seconds
        assert [id for project, id in runs if project == name] == ["b", "a"]
    assert found(project="shop") == ([("shop", "b"), ("shop", "a")], False)
    assert found(limit=1)[1] is True
    assert found(search="a", project="copy") == ([("copy", "a")], False)
    assert console.run("copy", "a")["project"] == "copy"
    assert console.run("copy", "nope") is None
    with pytest.raises(ConfigError, match="no project"):
        console.run("other", "a")


def test_an_answer_reaches_the_workflow_and_is_remembered(console, start, chats, pay, paid):
    handle = start(lambda: agent_step(script(call(), "Done"), "Go", [pay], chats=chats))
    wait_for_questions()
    (question,) = console.overview()["questions"]
    assert question["project"] == "shop"
    reply = {"type": "edit", "arguments": {"amount": 6}}
    console.answer("shop", "w", question["id"], reply)
    with pytest.raises(ConfigError, match="answered already"):
        console.answer("shop", "w", question["id"], reply)
    handle.get_result()
    assert paid == [6]
    (answer,) = console.answers()["answers"]
    assert answer.pop("at") > 0
    assert answer == {
        "project": "shop",
        "run": "w",
        "asker": "agent",
        "tool": "pay",
        "arguments": {"amount": 5},
        "reply": reply,
    }


# --- what it remembers


def test_the_store(store, tmp_path):
    folder = tmp_path / "shop"
    folder.mkdir()
    with pytest.raises(ConfigError, match="there is no"):
        store.add(str(folder))
    (folder / "workflows.db").touch()
    project = store.add(str(folder))
    root = folder.resolve()
    files = (str(root / "workflows.db"), str(root / "conversations.db"))
    assert project == Project("shop", *files)
    assert store.add(str(folder), chats=str(folder / "other.db")).chats.endswith("other.db")
    again = Store(tmp_path / "home")  # as after a restart
    assert [p.name for p in again.projects()] == ["shop"]
    assert again.secret == store.secret

    other = tmp_path / "deeper" / "shop"
    other.mkdir(parents=True)
    (other / "workflows.db").touch()
    with pytest.raises(ConfigError, match="choose another name"):
        store.add(str(other))
    store.add(str(other), "second")
    store.remove("shop")
    with pytest.raises(ConfigError, match="no project"):
        store.remove("shop")
    assert [p.name for p in store.projects()] == ["second"]
    assert (folder / "workflows.db").exists()


def test_a_password_in_a_url_is_not_shown(store):
    url = "postgresql://ann:hush@db.example:5432/flows?password=hush"
    with pytest.raises(ConfigError, match="--name"):
        store.add(url)
    project = store.add(url, "flows")
    assert project.workflows == url
    assert project.place == "postgresql://db.example/flows"


@pytest.mark.skipif(os.name == "nt", reason="Windows has no Unix permissions")
def test_only_you_can_read_its_file(store, tmp_path):
    assert (tmp_path / "home" / "console.db").stat().st_mode & 0o777 == 0o600


def test_a_home_that_can_not_be_used(tmp_path):
    (tmp_path / "file").touch()
    with pytest.raises(ConfigError, match="can't use"):
        Store(tmp_path / "file")


# --- who can get in


def test_the_page_and_its_data(server, start):
    start(lambda: "ok").get_result()
    for path, type_ in (("/", "html"), ("/console.css", "css"), ("/console.js", "javascript")):
        status, body, headers = request(server, "GET", path)
        assert (status, bool(body)) == (200, True)
        assert type_ in headers["Content-Type"]
        assert "default-src 'none'" in headers["Content-Security-Policy"]
        assert "frame-ancestors 'none'" in headers["Content-Security-Policy"]
        assert server.secret.encode() not in body
    status, body, _ = request(server, "GET", "/api/runs?limit=10")
    assert (status, json.loads(body)["runs"][0]["id"]) == (200, "w")
    assert request(server, "GET", "/api/run?project=shop&id=w")[0] == 200
    for path in ("/api/run?project=shop&id=nope", "/../server.py", "/page/console.js"):
        assert request(server, "GET", path)[0] == 404
    assert request(server, "GET", "/api/runs?limit=many")[0] == 400
    assert request(server, "GET", "/api/run?id=w")[0] == 400
    status, body, _ = request(server, "GET", "/api/overview")
    assert (status, json.loads(body)["questions"]) == (200, [])
    assert json.loads(request(server, "GET", "/api/answers")[1]) == {"answers": []}


def test_it_only_listens_on_this_computer(server):
    assert server.server_address[0] == "127.0.0.1"
    assert server.url == f"http://127.0.0.1:{server.server_port}/#{server.secret}"
    assert len(server.secret) > 40


@pytest.mark.parametrize(
    "headers",
    [
        {"X_Agentcrux_Secret": ""},
        {"X_Agentcrux_Secret": "wrong"},
        {"X_Agentcrux_Secret": "\xe9"},
        {"Host": "evil.example"},  # a website that points its name at this computer
        {"Host": "evil.example", "X_Agentcrux_Secret": ""},
    ],
)
def test_others_can_neither_read_nor_answer(server, start, chats, pay, paid, headers):
    handle = start(lambda: agent_step(script(call(), "Done"), "Go", [pay], chats=chats))
    (question,) = wait_for_questions()
    reply = {
        "project": "shop",
        "workflow_id": "w",
        "question_id": question.id,
        "answer": {"type": "approve"},
    }
    for method, path, body in (
        ("GET", "/api/overview", None),
        ("GET", "/api/runs", None),
        ("GET", "/api/answers", None),
        ("GET", "/api/folders", None),
        ("GET", "/api/chat", None),
        ("GET", "/api/workflows", None),
        ("POST", "/api/say", "{}"),
        ("POST", "/api/cancel", "{}"),
        ("POST", "/api/add", "{}"),
        ("POST", "/api/remove", '{"name": "shop"}'),
        ("GET", "/api/run?project=shop&id=w", None),
        ("POST", "/api/answer", json.dumps(reply)),
    ):
        status, found, _ = request(server, method, path, body, **headers)
        assert status == 403
        assert b"pay" not in found
    assert wait_for_questions() == [question]
    assert request(server, "POST", "/api/answer", json.dumps(reply))[0] == 200
    handle.get_result()
    assert paid == [5]


@pytest.mark.parametrize(
    "answer",
    [
        None,
        {},
        {"type": "yes"},
        {"type": "approve", "text": "x"},
        {"type": "respond"},
        {"type": "respond", "text": 5},
        {"type": "edit", "arguments": []},
        {"type": ["approve"]},
    ],
)
def test_an_answer_that_is_not_understood_changes_nothing(server, start, chats, pay, paid, answer):
    handle = start(lambda: agent_step(script(call(), "Done"), "Go", [pay], chats=chats))
    (question,) = wait_for_questions()
    body = {"project": "shop", "workflow_id": "w", "question_id": question.id, "answer": answer}
    status, found, _ = request(server, "POST", "/api/answer", json.dumps(body))
    assert status == 400 and json.loads(found)["error"]
    assert wait_for_questions() == [question] and paid == []
    server.console.answer("shop", "w", question.id, {"type": "decline"})
    handle.get_result()


def test_finding_and_adding_a_project(server, store, start, tmp_path):
    start(lambda: "ok").get_result()

    def look(path=""):
        status, body, _ = request(server, "GET", f"/api/folders?{urlencode({'path': path})}")
        return status, json.loads(body)

    def post(path, **data):
        status, body, _ = request(server, "POST", path, json.dumps(data))
        return status, json.loads(body)

    parent = tmp_path.resolve() / "all"
    folder = parent / ("my #1 shop%20" if os.name == "nt" else "my #1 shop?")
    (parent / ".hidden").mkdir(parents=True)
    folder.mkdir()
    server.console.close()  # so that the copy has everything
    source = sqlite3.connect(tmp_path / "dbos.db")
    file = str(folder / "any.sqlite")
    with closing(source), closing(sqlite3.connect(file)) as copy:
        source.backup(copy)
    (folder / "notes.db").write_text("something else")
    sqlite3.connect(folder / "empty.db").close()
    with closing(sqlite3.connect(folder / "other.db")) as other:
        other.execute("CREATE TABLE cooking (recipe TEXT)")

    status, found = look(str(parent))
    assert (status, found["path"], found["up"]) == (200, str(parent), str(parent.parent))
    found_file = {"file": file, "runs": 1, "project": ""}
    assert found["folders"] == [{"name": folder.name, "path": str(folder), "found": [found_file]}]
    assert found["found"] == []
    assert look(str(folder))[1]["found"] == [found_file]
    assert look(file)[1]["path"] == str(folder)
    assert look()[1]["path"] == str(tmp_path.resolve().parent)  # next to the project "shop"
    for wrong in (str(tmp_path / "nowhere"), "all"):
        assert look(wrong)[0] == 400

    assert post("/api/add", file=str(folder / "other.db"), name="")[0] == 400
    status, reply = post("/api/add", file=file, name="shop")
    assert status == 400 and "choose another name" in reply["error"]
    assert post("/api/add", file=file, name=" ") == (200, {"name": folder.name})
    assert look(str(folder))[1]["found"][0]["project"] == folder.name
    assert [r["id"] for r in server.console.runs(project=folder.name)["runs"]] == ["w"]

    assert post("/api/remove", name=folder.name) == (200, {})
    assert post("/api/remove", name=folder.name)[0] == 400
    assert [p.name for p in store.projects()] == ["shop"] and Path(file).exists()


@pytest.mark.skipif(sys.platform != "darwin", reason="only macOS asks the user")
def test_it_only_looks_into_private_folders_when_asked(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    for name in ("Downloads", "work"):
        (tmp_path / name).mkdir()
        with closing(sqlite3.connect(tmp_path / name / "w.db")) as db:
            db.execute("CREATE TABLE workflow_status (name TEXT)")
    assert [len(f["found"]) for f in folders.look("~")["folders"]] == [0, 1]
    assert len(folders.look("~/Downloads")["found"]) == 1


def test_requests_that_make_no_sense(server):
    assert request(server, "POST", "/api/answer", "not json")[0] == 400
    assert request(server, "POST", "/api/answer", "[]")[0] == 400
    assert request(server, "POST", "/api/other", "{}")[0] == 400
    assert request(server, "POST", "/api/answer", "{}", Content_Length="99999999")[0] == 400


def test_the_page_never_adds_text_as_markup():
    page = files("agentcrux_console").joinpath("page")
    code = page.joinpath("console.js").read_text(encoding="utf-8")
    assert not re.search(r"innerHTML|outerHTML|insertAdjacentHTML|document\.write|eval\(", code)
    html = page.joinpath("index.html").read_text(encoding="utf-8")
    assert "https://" not in html + code  # it loads nothing from elsewhere


# --- the command


def test_the_command(start, tmp_path, capsys):
    start(lambda: "ok").get_result()
    home = ["--home", str(tmp_path / "home")]
    file = str(tmp_path / "dbos.db")
    assert main([*home, "add", file, "--name", "shop"]) == 0
    assert main([*home, "list"]) == 0
    assert capsys.readouterr().out == f"Added shop\nshop\t{Path(file).resolve()}\n"
    code = "import sys; from agentcrux_console.cli import main; sys.exit(main(sys.argv[1:]))"
    command = [sys.executable, "-u", "-c", code, *home, "--port", "0", "--no-browser"]
    environment = {**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)}
    with subprocess.Popen(command, env=environment, stdout=subprocess.PIPE, text=True) as program:
        try:
            address = program.stdout.readline().split()[1]
            port, secret = re.fullmatch(r"http://127\.0\.0\.1:(\d+)/#(\S+)", address).groups()
            assert main([*home, "--port", port, "--no-browser"]) == 2
            assert "running already" in capsys.readouterr().err

            def runs():
                connection = http.client.HTTPConnection("127.0.0.1", int(port), timeout=10)
                connection.request("GET", "/api/runs", headers={"X-Agentcrux-Secret": secret})
                body = json.loads(connection.getresponse().read())
                connection.close()
                return [run["id"] for run in body["runs"]]

            assert runs() == ["w"]
            assert main([*home, "remove", "shop"]) == 0  # a running console notices
            assert runs() == []
        finally:
            program.kill()
    assert main([*home, "remove", "shop"]) == 2
    assert "no project called shop" in capsys.readouterr().err
