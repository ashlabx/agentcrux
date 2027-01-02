"""The documentation must keep up with the code."""

import ast
import importlib
import re
from pathlib import Path

import pytest

from agentcrux.cli import main

PYTHON = Path(__file__).parent.parent
ROOT = PYTHON.parent
SITE = "https://github.com/ashlabx/agentcrux/"
PAGES = [*sorted((PYTHON / "docs").rglob("*.md")), PYTHON / "README.md", *sorted(ROOT.glob("*.md"))]

pages = pytest.mark.parametrize("page", PAGES, ids=lambda page: f"{page.parent.name}/{page.name}")


def read(path):
    return path.read_text(encoding="utf-8")


def blocks(page, language):
    found = re.findall(rf"^( *)```{language}\n(.*?)^ *```", read(page), re.M | re.S)
    return [re.sub(rf"^{indent}", "", code, flags=re.M) for indent, code in found]


def anchors(page):
    text = re.sub(r"^ *```.*?^ *```", "", read(page), flags=re.M | re.S)
    headings = re.findall(r"^#+ (.*)$", text, re.M)
    return {re.sub(r"[^\w\- ]", "", heading.lower()).replace(" ", "-") for heading in headings}


@pages
def test_links_lead_somewhere(page):
    text = re.sub(r"^ *```.*?^ *```", "", read(page), flags=re.M | re.S)
    for link in re.findall(r"\]\(([^)\s]+)\)", text):
        for start in (f"{SITE}blob/main/", f"{SITE}tree/main/"):
            if link.startswith(start):
                link = f"{ROOT.as_posix()}/{link.removeprefix(start)}"
        if link.startswith("http"):
            continue
        path, _, anchor = link.partition("#")
        target = page.parent / path if path else page
        assert target.exists(), link
        assert not anchor or anchor in anchors(target), link


def test_the_package_page_has_only_full_links():
    # PyPI shows this file, but not the ones next to it.
    links = re.findall(r"\]\(([^)\s]+)\)", read(PYTHON / "README.md"))
    assert [link for link in links if not link.startswith(("https://", "#"))] == []


@pages
def test_code_imports_what_exists(page):
    for code in blocks(page, "python"):
        for node in ast.walk(ast.parse(code)):
            if isinstance(node, ast.ImportFrom) and node.module.startswith("agentcrux"):
                module = importlib.import_module(node.module)
                for name in node.names:
                    assert hasattr(module, name.name), f"{node.module}.{name.name}"


def test_every_page_is_listed():
    for page in (PYTHON / "docs").glob("*.md"):
        if page.name != "README.md":
            assert f"]({page.name})" in read(PYTHON / "docs" / "README.md")
            assert f"docs/{page.name})" in read(PYTHON / "README.md")


def test_every_use_case_is_listed():
    folder = PYTHON / "docs" / "use-cases"
    for page in folder.glob("*.md"):
        if page.name != "README.md":
            assert f"]({page.name})" in read(folder / "README.md")
            assert f"docs/use-cases/{page.name})" in read(ROOT / "README.md")
            assert f"docs/use-cases/{page.name})" in read(PYTHON / "README.md")


@pytest.mark.parametrize("readme", [ROOT / "README.md", PYTHON / "README.md"])
def test_the_first_program_matches_the_example(readme):
    example = read(PYTHON / "examples" / "quickstart.py")
    assert blocks(readme, "python")[1] == example.split("\n\n", 1)[1]


@pytest.mark.parametrize("readme", [ROOT / "README.md", PYTHON / "README.md"])
def test_the_first_agent_is_what_the_command_makes(readme, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    main(["new", "support"])
    config, tools, tests = (
        read(tmp_path / "support" / name) for name in ("agentcrux.toml", "tools.py", "tests.toml")
    )
    assert blocks(readme, "toml")[:2] == [config.split("\n[models.")[0], tests]
    assert blocks(readme, "python")[0] == tools


def test_the_telemetry_page_matches_the_example():
    example = read(PYTHON / "examples" / "watch_agent.py")
    assert blocks(PYTHON / "docs" / "telemetry.md", "python")[0] == example.split("\n\n", 1)[1]


def test_the_first_assistant_matches_the_example():
    page = PYTHON / "docs" / "first-assistant.md"
    folder = PYTHON / "examples" / "shop_assistant"
    assert blocks(page, "python") == [read(folder / "assistant.py"), read(folder / "check.py")]
    files = [read(folder / "docs" / name) for name in ("returns.md", "delivery.md")]
    assert blocks(page, "markdown") == files


def test_the_comparison_matches_the_example():
    page = PYTHON / "docs" / "use-cases" / "compare-models.md"
    example = PYTHON / "examples" / "shop_assistant" / "compare_prompts.py"
    assert blocks(page, "python") == [read(example)]
