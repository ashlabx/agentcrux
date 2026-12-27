import asyncio
import os
import sqlite3
import subprocess
import sys
from pathlib import Path

import documents
import pytest

from agentcrux import (
    DocumentError,
    KnowledgeLayerConfig,
    LLMRequestError,
    LLMResponse,
    LLMUnavailableError,
    MissingDependencyError,
    ObservabilityLayerConfig,
    Passage,
    ToolCall,
    UnknownProviderError,
    get_knowledge_provider,
    get_observability_provider,
    knowledge_tools,
    run_tools,
)
from agentcrux.embedding import MockEmbeddingProvider
from agentcrux.knowledge import Section
from agentcrux.knowledge.readers import base, read_document
from agentcrux.knowledge.split import MAX_CHARS, split
from agentcrux.llm import MockLLMProvider


@pytest.fixture(params=["sqlite", "in_memory"])
def build(request, tmp_path):
    def build(**options):
        config = KnowledgeLayerConfig(provider=request.param, path=tmp_path / "knowledge.db")
        return get_knowledge_provider(config, **options)

    return build


@pytest.fixture
def folder(tmp_path):
    folder = tmp_path / "docs"
    (folder / "sub").mkdir(parents=True)
    (folder / "refunds.md").write_text("# Refunds\nThey take 14 days.")
    (folder / "sub" / "team.txt").write_text("Priya is the manager.")
    return folder


READ = {
    "a.txt": ("Blåbær".encode(), [("Blåbær", "")]),
    "utf8.txt": (b"\xef\xbb\xbfhi", [("hi", "")]),
    "utf16.txt": ("hi".encode("utf-16"), [("hi", "")]),
    "old.txt": (b"Bl\xe5b\xe6r", [("Blåbær", "")]),
    "windows.txt": (b"a\r\nb", [("a\nb", "")]),
    "code.py": (b"x = 1", [("x = 1", "")]),
    "a.md": (
        b"intro\n# A #\none\n```\n# not a heading\n```\n### B\ntwo\n# C\n## D\nthree",
        [
            ("intro", ""),
            ("one\n```\n# not a heading\n```", "A"),
            ("two", "A > B"),
            ("three", "C > D"),
        ],
    ),
    "a.html": (
        documents.HTML,
        [("Late & missed: 5%\na | b", "Shop > Fees"), ("x = 1\n  y", "Shop > Fees > Code")],
    ),
    "latin.htm": (b'<meta charset="latin-1"><p>\xe6</p>', [("æ", "")]),
    "odd.htm": (b'<meta charset="nope"><p>a</p>', [("a", "")]),
    "a.csv": (b"name;qty\nbolt;12\n", [("name | qty\nbolt | 12", "")]),
    "one.csv": (b"word\n", [("word", "")]),
    "a.ipynb": (
        documents.notebook(),
        [("# Sales\nby month", "cell 1"), ("total()\n42\n\ndone", "cell 2")],
    ),
    "a.eml": (
        documents.EMAIL,
        [
            (
                "Subject: Lunch\nFrom: Priya <p@example.com>\n"
                "Attachments (not read): menu.pdf\n\nTacos at noon.",
                "",
            )
        ],
    ),
    "empty.eml": (b"Subject: x\nContent-Type: image/png\n\n", [("Subject: x", "")]),
    "a.docx": (
        documents.docx(),
        [("Take 14\tdays\nbox\nPro | 49\na note", "Handbook > Refunds")],
    ),
    "a.pptx": (
        documents.pptx(),
        [("Roadmap\nNotes:\ntentative", "slide 1"), ("Priya | Manager", "slide 2")],
    ),
    "a.odt": (documents.odt(), [("Book  trains\tearly.\na | b", "Travel")]),
    "a.ods": (documents.ods(), [("item | count\nchair | 7", "sheet Stock")]),
    "a.odp": (documents.odp(), [("One", "slide 1"), ("Three", "slide 3")]),
    "a.epub": (documents.epub(), [("The fox hid it.", "Chapter One")]),
    "a.xlsx": (
        documents.xlsx(),
        [
            (
                "Month | Cost | Paid | At\nMay | 12.5 | 2026-05-03 | 2026-05-03T09:00:00",
                "sheet Costs",
            )
        ],
    ),
    "a.rtf": (rb"{\rtf1\ansi Opens at nine.}", [("Opens at nine.", "")]),
    "A.PDF": (
        documents.pdf("Three months", "", "Signed"),
        [("Three months", "page 1"), ("Signed", "page 3")],
    ),
}


@pytest.mark.parametrize("name", READ)
def test_reading(name):
    data, expected = READ[name]
    contents = read_document(name, data)
    found = [(section.text.rstrip("\n "), section.place) for section in contents.sections]
    assert found == expected
    assert contents.unread_pages == 0


@pytest.mark.parametrize(
    ("name", "data", "why"),
    [
        ("a.bin", b"\0\1", "isn't text"),
        ("a.doc", b"\xd0\xcf\0", "save it as .docx"),
        ("a.docx", b"nonsense", "can't be read: BadZipFile"),
        ("a.pdf", b"nonsense", "can't be read"),
        ("a.png", b"x", "pass `llm`"),
    ],
)
def test_unreadable_documents(name, data, why):
    with pytest.raises(DocumentError, match=why):
        read_document(name, data)


def test_huge_packages_are_refused(monkeypatch):
    monkeypatch.setattr(base, "_MAX_UNPACKED_BYTES", 10)
    with pytest.raises(DocumentError, match="too large"):
        read_document("a.docx", documents.docx())


def test_the_extra_is_named_if_missing(monkeypatch):
    monkeypatch.setitem(sys.modules, "pypdfium2", None)
    with pytest.raises(MissingDependencyError, match=r"agentcrux\[documents\]"):
        read_document("a.pdf", documents.pdf("x"))


def test_splitting():
    lines = [f"line {number} " + "x" * 90 for number in range(1, 101)]
    passages = list(split(Section("\n".join(lines), "page 1", first_line=1)))
    assert all(len(text) <= MAX_CHARS for text, _ in passages)
    assert passages[0][1].startswith("page 1, lines 1-")
    joined = "\n".join(text for text, _ in passages)
    assert all(line in joined for line in lines)
    assert lines[int(passages[0][1].split("-")[1]) - 1] in passages[1][0]  # the overlap


def test_splitting_prefers_the_end_of_a_paragraph():
    first, second = "a" * 900, "b" * 900
    assert [text for text, _ in split(Section(f"{first}\n\n{second}"))] == [first, second]


def test_splitting_repeats_the_header_of_a_table():
    rows = ["id | town"] + [f"{number} | town{number}" for number in range(500)]
    section = Section("\n".join(rows), first_line=1, lines="rows", header=rows[0])
    passages = list(split(section))
    assert len(passages) > 3
    assert all(text.startswith("id | town\n") for text, _ in passages)


@pytest.mark.parametrize("text", ["word " * 2000, "Short one. " * 500, "x" * 5000])
def test_splitting_long_lines(text):
    passages = [passage for passage, _ in split(Section(text))]
    assert all(len(passage) <= MAX_CHARS for passage in passages)
    assert "".join(passages) == text
    assert list(split(Section("one", first_line=7))) == [("one", "line 7")]


def test_a_folder(build, folder):
    knowledge = build()
    result = knowledge.add_folder(folder)
    assert result.added == ["docs/refunds.md", "docs/sub/team.txt"] == knowledge.sources()
    assert knowledge.search("how many days") == [
        Passage("They take 14 days.", "docs/refunds.md", "Refunds")
    ]
    assert knowledge.search("refunds")[0].source == "docs/refunds.md"  # found by its name


def test_a_folder_is_updated(build, folder):
    knowledge = build()
    knowledge.add_folder(folder)
    (folder / "refunds.md").write_text("They take 30 days.")
    (folder / "sub" / "team.txt").unlink()
    (folder / "new.txt").write_text("fresh")
    result = knowledge.add_folder(folder)
    assert result.added == ["docs/new.txt", "docs/refunds.md"]
    assert result.removed == ["docs/sub/team.txt"]
    assert knowledge.search("days")[0].text == "They take 30 days."
    assert knowledge.search("Priya 14") == []
    result = knowledge.add_folder(folder)
    assert (result.added, len(result.unchanged)) == ([], 2)


def test_what_a_folder_leaves_out(build, folder):
    for name in (".env", "server.pem", "node_modules/x.js", ".git/config", "~lock.txt"):
        file = folder / name
        file.parent.mkdir(exist_ok=True)
        file.write_text("secret")
    (folder / "photo.png").write_bytes(b"x")
    (folder / "empty.txt").write_text(" ")
    if sys.platform != "win32":
        os.symlink(folder / ".env", folder / "link.txt")
    result = build().add_folder(folder)
    assert len(result.added) == 2
    assert set(result.skipped) == {"docs/photo.png", "docs/empty.txt"}
    assert result.skipped["docs/empty.txt"] == "it has no text"


def test_a_version_that_cannot_be_read_does_not_replace_the_last(build, folder):
    knowledge = build()
    knowledge.add_folder(folder)
    (folder / "refunds.md").write_bytes(b"\0\0")
    result = knowledge.add_folder(folder)
    assert "docs/refunds.md" in result.skipped and result.removed == []
    assert knowledge.search("days") != []


def test_folders_with_the_same_name(build, folder, tmp_path):
    other = tmp_path / "other" / "docs"
    other.mkdir(parents=True)
    (other / "refunds.md").write_text("No refunds here.")
    knowledge = build()
    knowledge.add_folder(folder)
    assert knowledge.add_folder(other).added == ["docs/refunds.md (2)"]
    assert knowledge.add_folder(other).unchanged == ["docs/refunds.md (2)"]
    assert len(knowledge.sources()) == 3


def test_a_relative_folder(build, folder, monkeypatch):
    monkeypatch.chdir(folder / "sub")
    assert build().add_folder("..").added[0] == "docs/refunds.md"


def test_files(build, folder, monkeypatch):
    knowledge = build()
    file = folder / "refunds.md"
    assert knowledge.add_file(file).added == ["refunds.md"]
    assert knowledge.add_file(file).unchanged == ["refunds.md"]
    assert knowledge.add_folder(folder).unchanged == ["refunds.md"]
    file.unlink()
    assert knowledge.add_folder(folder).removed == ["refunds.md"]
    with pytest.raises(DocumentError, match="refunds.md: "):
        knowledge.add_file(file)
    (folder / "bad.bin").write_bytes(b"\0")
    with pytest.raises(DocumentError, match="bad.bin: it isn't text"):
        knowledge.add_file(folder / "bad.bin")
    with pytest.raises(DocumentError, match="isn't a folder"):
        knowledge.add_folder(file)
    monkeypatch.setattr("agentcrux.knowledge.sqlite_provider._MAX_FILE_BYTES", 3)
    with pytest.raises(DocumentError, match="larger than"):
        knowledge.add_file(folder / "sub" / "team.txt")


def test_texts(build):
    knowledge = build()
    assert knowledge.add_text("Oslo is cold", source="web page").added == ["web page"]
    assert knowledge.add_text("Oslo is cold", source="web page").unchanged == ["web page"]
    knowledge.add_text("Oslo is warm", source="web page")
    assert knowledge.search("oslo") == [Passage("Oslo is warm", "web page", "line 1")]
    with pytest.raises(ValueError):
        knowledge.add_text(" ", source="x")
    assert knowledge.remove("web page") and not knowledge.remove("web page")
    assert knowledge.search("oslo") == knowledge.sources() == []


def test_async(build, folder):
    async def main():
        knowledge = build()
        await knowledge.aadd_folder(folder)
        await knowledge.aadd_file(folder / "refunds.md")
        await knowledge.aadd_text("hello", source="x")
        assert await knowledge.aremove("x")
        assert len(await knowledge.asources()) == 2
        return await knowledge.asearch("days")

    assert len(asyncio.run(main())) == 1


def test_a_model_reads_scans_and_pictures(build, folder):
    (folder / "scan.pdf").write_bytes(documents.pdf("Contract", None, ""))
    (folder / "all.pdf").write_bytes(documents.pdf(None))
    (folder / "photo.png").write_bytes(b"png")
    knowledge = build()
    result = knowledge.add_folder(folder)
    assert "1 page is a scan" in result.incomplete["docs/scan.pdf"]
    assert "scans" in result.skipped["docs/all.pdf"] and "llm" in result.skipped["docs/photo.png"]
    assert knowledge.add_folder(folder).incomplete == result.incomplete

    llm = MockLLMProvider(replies=["Total 845", "(empty)", "A red fox"])
    if knowledge.sources() and type(knowledge).__name__ == "InMemoryKnowledgeProvider":
        knowledge._llm = llm
    else:
        knowledge = build(llm=llm)
    result = knowledge.add_folder(folder)
    assert result.incomplete == {} and len(llm.requests) == 3
    assert result.skipped == {"docs/photo.png": "it has no text"}
    image = llm.requests[0].messages[0].images[0]
    assert image.media_type == "image/png" and image.data.startswith(b"\x89PNG")


def test_a_failed_reading_is_reported(build, folder):
    (folder / "photo.png").write_bytes(b"png")
    cut = LLMResponse(text="half", stop_reason="max_tokens")
    llm = MockLLMProvider(replies=[cut, LLMRequestError("no images")])
    knowledge = build(llm=llm)
    assert "max_tokens" in knowledge.add_folder(folder).skipped["docs/photo.png"]
    assert knowledge.add_folder(folder).skipped["docs/photo.png"] == "no images"


def test_own_readers(build, tmp_path):
    file = tmp_path / "a.LOG"
    file.write_bytes(b"\0boom")
    knowledge = build(readers={".log": lambda data: [Section(data[1:].decode(), "entry 1")]})
    knowledge.add_file(file)
    assert knowledge.search("boom") == [Passage("boom", "a.LOG", "entry 1")]


def test_search_by_meaning(build, folder):
    embedding = MockEmbeddingProvider()
    knowledge = build(embedding=embedding)
    knowledge.add_folder(folder)
    assert len(embedding.calls) == 1  # made while adding, not at the first search
    assert len(knowledge.search("nothing like it")) == 2
    assert knowledge.search("take 14 days", 1)[0].source == "docs/refunds.md"


def test_adding_works_without_the_embedding_model(build, folder, caplog):
    class Down(MockEmbeddingProvider):
        def _embed(self, texts, query):
            raise LLMUnavailableError("mock: down")

    logs = get_observability_provider(ObservabilityLayerConfig(provider="stdlib"))
    knowledge = build(embedding=Down(), observability=logs)
    knowledge.add_folder(folder)
    assert "knowledge.vectors_missing" in caplog.text
    assert knowledge.search("days") != []
    assert "passage.searched_by_word_only" in caplog.text


def test_a_model_can_search(build, folder):
    knowledge = build()
    knowledge.add_folder(folder)
    call = ToolCall(id="1", name="search_documents", arguments={"query": "refunds days"})
    llm = MockLLMProvider(replies=[call, "14 days"])
    result = run_tools(llm, "How long?", knowledge_tools(knowledge)).messages[2].content
    assert '"source":"docs/refunds.md","place":"Refunds","text":"They take 14 days."' in result


def test_settings(tmp_path):
    with pytest.raises(UnknownProviderError):
        get_knowledge_provider(KnowledgeLayerConfig(provider="nope"))
    config = KnowledgeLayerConfig(path=tmp_path / "k.db", embedding={"provider": "mock"})
    get_knowledge_provider(config).add_text("a", source="b")
    db = sqlite3.connect(tmp_path / "k.db")
    assert db.execute("SELECT count(*) FROM passage_vectors").fetchone() == (1,)
    db.close()


def test_the_example_runs(tmp_path, folder):
    example = Path(__file__).parent.parent / "examples" / "ask_documents.py"
    command = [sys.executable, str(example), str(folder), "How long do refunds take?"]
    result = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert "docs/refunds.md, Refunds" in result.stdout


BOLD = "<w:b/>"
TITLE = '<w:pStyle w:val="T"/>'
STYLES = """
<w:style w:styleId="T"><w:name w:val="Title"/></w:style>
<w:style w:styleId="Own"><w:name w:val="Chapter"/><w:pPr><w:outlineLvl w:val="0"/></w:pPr></w:style>
<w:style w:styleId="Sub"><w:name w:val="Mine"/><w:basedOn w:val="Mid"/></w:style>
<w:style w:styleId="Mid"><w:name w:val="Mid"/><w:basedOn w:val="H2"/></w:style>
<w:style w:styleId="H2"><w:name w:val="heading 2"/></w:style>
<w:style w:styleId="Loop"><w:name w:val="Loop"/><w:basedOn w:val="Loop"/></w:style>
"""


def outline(*paragraphs):
    found = read_document("a.docx", documents.word(*paragraphs, styles=STYLES)).sections
    return [(section.place, section.text) for section in found]


def test_bold_lines_are_headings_if_word_has_no_others():
    assert outline(
        ("Paper", TITLE, BOLD),
        ("Sam Berg", "", BOLD),  # nothing is under it
        ("METHOD", "", BOLD),
        ("3.1. Setup", "", BOLD),
        ("We did this.", "", ""),
        ("Note:", "", BOLD),
        ("Careful.", "", BOLD),
        ("not bold", "", '<w:b w:val="0"/>'),
        ("RESULTS", "", BOLD),
        ("It worked.", "", ""),
        ("Twice.", "", ""),
        ("Really.", "", ""),
        ("THE END", "", BOLD),
    ) == [
        ("Paper", "Sam Berg"),
        ("Paper > METHOD > 3.1. Setup", "We did this.\nNote:\nCareful.\nnot bold"),
        ("Paper > RESULTS", "It worked.\nTwice.\nReally.\nTHE END"),
    ]


def test_bold_lines_are_text_if_word_has_headings():
    level = '<w:outlineLvl w:val="0"/>'
    assert outline(("A", level, ""), ("b", "", BOLD), ("c", "", "")) == [("A", "b\nc")]


def test_bold_lines_are_text_if_most_are_bold():
    lines = [("a", "", BOLD), ("b", "", BOLD), ("c", "", BOLD), ("d", "", "")]
    assert outline(*lines) == [("", "a\nb\nc\nd")]


def test_word_styles_for_headings():
    assert outline(
        ("One", '<w:pStyle w:val="Own"/>', ""),
        ("Two", '<w:pStyle w:val="Sub"/>', ""),
        ("text", '<w:pStyle w:val="Loop"/>', ""),
    ) == [("One > Two", "text")]
