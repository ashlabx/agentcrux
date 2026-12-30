import subprocess
import sys
from pathlib import Path

import pytest

from agentcrux.cli import main
from agentcrux.errors import ConfigError, DocumentError, LLMRequestError, LLMUnavailableError
from agentcrux.evaluation import Answer, DraftedCases, MockJudgeProvider, draft_cases, quotes_from
from agentcrux.llm import MockLLMProvider


def case(
    question="How long?", answer="14 days", must_have=("14",), quote="They take 14 days", rule=""
):
    return dict(question=question, answer=answer, must_have=list(must_have), quote=quote, rule=rule)


WHY = case("Why so long?", "Sam decides", [], "Sam decides", "Says that Sam has to decide")


@pytest.fixture
def docs(tmp_path):
    folder = tmp_path / "docs"
    folder.mkdir()
    (folder / "refunds.md").write_text("# Refunds\nThey take **14 days**. Sam decides.")
    return folder


def test_only_proven_questions_are_kept(docs):
    drafted = [
        case(),
        case("Who decides?", "Sam", ["Sam"], "Sam decides"),
        case("Made up?", quote="They take 15 days"),
        case("Not in the quote?", must_have=["Sam"]),
        case("Is it 14 days?"),
        case("Nothing?", must_have=[]),
    ]
    llm = MockLLMProvider(
        replies=[{"cases": drafted}, {"answers": []}, {"answers": ["14 days.", "I can't tell"]}]
    )
    found = draft_cases(llm, docs, count=6)
    assert [(each.question, each.source, each.approved) for each in found.cases] == [
        ("How long?", "refunds.md", False)
    ]
    assert list(found.rejected) == [each["question"] for each in [*drafted[2:], drafted[1]]]
    assert "Write 12 questions" in llm.requests[0].messages[0].content
    assert "14 days" not in llm.requests[2].messages[0].content.split("1. How long?")[1]
    assert found.to_cases() == []


def test_explanations_are_judged(docs):
    llm = MockLLMProvider(
        replies=[
            {"cases": [WHY, dict(WHY, question="Why not?")]},
            {"answers": []},
            {"answers": ["It is up to Sam", "No idea"]},
            {"reason": "It does", "passed": True},
            {"reason": "It doesn't", "passed": False},
        ]
    )
    found = draft_cases(llm, docs, count=2)
    assert [each.question for each in found.cases] == ["Why so long?"]
    assert list(found.rejected) == ["Why not?"]

    assert found.to_cases() == []
    found.cases[0].approved = True
    with pytest.raises(ConfigError, match="judge"):
        found.to_cases()
    [ready] = found.to_cases(MockJudgeProvider([False]))
    assert not ready.checks[0].check(Answer("Why so long?", "Sam decides")).passed


def test_facts_come_before_a_rule_if_there_are_both(docs):
    good = dict(case(), rule="Says 14 days")
    bad = dict(WHY, must_have=["a manager"])
    replies = [
        {"cases": [good, bad]},
        {"answers": []},
        {"answers": ["14 days", "Sam does"]},
        {"reason": "It does", "passed": True},
    ]
    found = draft_cases(MockLLMProvider(replies=replies), docs, count=2)
    assert [(each.must_have, bool(each.rule)) for each in found.cases] == [
        (["14"], False),
        ([], True),
    ]


def test_the_command_says_what_was_not_checked(docs, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    cases = [dict(each, source="a", approved=True) for each in (case(), WHY)]
    (tmp_path / "tests.json").write_text(DraftedCases(cases=cases).model_dump_json())
    (tmp_path / "bot.py").write_text("def ask(question): return '14, says Sam'")
    assert main(["check", "bot.py:ask", "--no-quotes"]) == 1
    shown = capsys.readouterr().out
    assert "1 of 1 passed" in shown
    assert "NOT CHECKED  Why so long?" in shown

    llm = MockLLMProvider(replies=[{"reason": "It does", "passed": True}])
    monkeypatch.setattr("agentcrux.cli.evaluate.get_llm_provider", lambda config: llm)
    assert main(["check", "bot.py:ask", "--no-quotes", "--judge", "mock"]) == 0
    assert "2 of 2 passed" in capsys.readouterr().out


def test_questions_that_need_no_document_come_last(docs):
    who = case("Who decides?", "Sam", ["Sam"], "Sam decides")
    again = case("How many days?")
    replies = [
        {"cases": [case(), again, who, WHY]},
        {"answers": ["Usually 14 days", "14", "A manager"]},  # leaves out the last one
        {"answers": ["Sam", "I can't tell"]},
        {"reason": "It doesn't", "passed": False},
        {"answers": ["14"]},
    ]
    llm = MockLLMProvider(replies=replies)
    found = draft_cases(llm, docs, count=2)
    assert [(each.question, each.guessable) for each in found.cases] == [
        ("Who decides?", False),
        ("How long?", True),
    ]
    assert list(found.rejected) == ["Why so long?", "How many days?"]
    alone = llm.requests[1].messages[0].content
    assert "1. How long?" in alone
    assert "refunds.md" not in alone and "They take" not in alone


def test_questions_are_spread_over_a_large_folder(docs):
    for number in range(9):
        (docs / f"{number}.txt").write_text("They take 14 days")
    llm = MockLLMProvider()  # drafts nothing
    draft_cases(llm, docs, count=3)
    assert len(llm.requests) == 3


def test_later_parts_know_the_earlier_questions(docs):
    (docs / "returns.md").write_text("They take 30 days")
    second = case("How long for returns?", must_have=["30"], quote="They take 30 days")
    replies = [
        {"cases": [case()]},
        {"answers": ["No idea"]},
        {"answers": ["14"]},
        {"cases": [second]},
        {"answers": ["No idea"]},
        {"answers": ["30"]},
    ]
    llm = MockLLMProvider(replies=replies)
    assert len(draft_cases(llm, docs, count=2).cases) == 2
    first, _, _, later, *_ = [request.messages[0].content for request in llm.requests]
    assert "Earlier questions" not in first
    assert "Earlier questions:\n- How long?\n" in later


def test_quotes(docs):
    check = quotes_from(docs)

    def passed(text):
        return check.check(Answer("?", text)).passed

    assert passed('Two weeks: "They take 14 days."')
    assert passed("\u201cthey take 14 days \u2026 Sam decides\u201d")
    assert passed('"They take 14 days, ..."')
    assert not passed('"They take 15 days"')
    assert not passed('"They take 14 days" and "Sam never decides anything"')
    assert not passed("14 days")
    assert not passed('It is a "refund"')
    assert passed('"14 days"')
    assert not passed('"15 days"')


def test_the_command(docs, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    replies = [
        {"cases": [case(), case("When?")]},
        {"answers": ["14", "?"]},
        {"answers": ["14", "14"]},
    ]
    llm = MockLLMProvider(replies=replies)
    monkeypatch.setattr("agentcrux.cli.evaluate.get_llm_provider", lambda config: llm)
    assert main(["draft", "docs", "--model", "mock"]) == 0
    assert "1 can be answered without the files" in capsys.readouterr().out
    assert main(["draft", "docs", "--model", "mock"]) == 2  # doesn't overwrite
    (tmp_path / "bot.py").write_text("def ask(question): return 'It is \"They take 14 days\"'")
    assert main(["check", "bot.py:ask"]) == 2  # nothing is approved

    answers = iter("ny")  # the harder question comes first
    monkeypatch.setattr("builtins.input", lambda prompt: next(answers))
    assert main(["review"]) == 0
    assert capsys.readouterr().out.count("without the file") == 1
    saved = DraftedCases.model_validate_json((tmp_path / "tests.json").read_text("utf-8"))
    assert [each.question for each in saved.cases] == ["How long?"]
    assert main(["check", "bot.py:ask"]) == 0
    assert "1 of 1 passed" in capsys.readouterr().out
    (tmp_path / "bad.py").write_text("def ask(question): return '15'")
    assert main(["check", "bad.py:ask"]) == 1
    assert main(["check", "bad.py:nope"]) == main(["check", "nope"]) == 2


@pytest.mark.parametrize(
    ("needed", "answer", "passes"),
    [
        ("9.8%", "by 9.8 \u00b1 0.8%", True),
        ("9.8%", "19.8%", False),
        ("\u22120.6", "it is 0.6 points behind", True),
        ("2,250", "2250 runs", True),
        ("Sam", "SAM does", True),
    ],
)
def test_what_an_answer_needs(needed, answer, passes):
    drafted = dict(case(must_have=[needed]), source="a", approved=True)
    [ready] = DraftedCases(cases=[drafted]).to_cases()
    assert ready.checks[0].check(Answer("?", answer)).passed == passes


def approve(file, docs="docs"):
    cases = [dict(case(), source="refunds.md", approved=True)]
    file.write_text(DraftedCases(cases=cases, docs=docs).model_dump_json())


def test_answers_must_quote_the_files(docs, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    approve(tmp_path / "tests.json")
    (tmp_path / "bot.py").write_text("def ask(question): return '14 days'")
    assert main(["check", "bot.py:ask", "--no-quotes"]) == 0
    assert "Tell the agent" not in capsys.readouterr().out
    assert main(["check", "bot.py:ask"]) == 1
    assert "Tell the agent to quote your files" in capsys.readouterr().out

    approve(tmp_path / "tests.json", docs="moved")
    (tmp_path / "bot.py").write_text("def ask(question): return '\"They take 14 days\"'")
    assert main(["check", "bot.py:ask"]) == 2
    assert main(["check", "bot.py:ask", "--docs", "docs"]) == 0
    approve(tmp_path / "tests.json", docs="")
    assert main(["check", "bot.py:ask"]) == 2
    assert "--docs" in capsys.readouterr().err


def test_the_files_are_found_from_another_folder(docs, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "kept").mkdir()
    replies = [{"cases": [case()]}, {"answers": []}, {"answers": ["14"]}]
    llm = MockLLMProvider(replies=replies)
    monkeypatch.setattr("agentcrux.cli.evaluate.get_llm_provider", lambda config: llm)
    file = tmp_path / "kept" / "tests.json"
    assert main(["draft", str(docs), "--model", "mock", "--tests", str(file)]) == 0
    found = DraftedCases.model_validate_json(file.read_text("utf-8"))
    assert found.docs == "../docs"
    found.cases[0].approved = True
    file.write_text(found.model_dump_json(), "utf-8")
    (tmp_path / "bot.py").write_text("def ask(question): return '\"They take 14 days\"'")
    monkeypatch.chdir(docs)
    assert main(["check", str(tmp_path / "bot.py:ask"), "--tests", str(file)]) == 0


def test_review_can_stop_and_go_on(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    assert main(["review"]) == 2
    assert "agentcrux draft" in capsys.readouterr().err
    (tmp_path / "tests.json").write_text("[]")
    assert main(["review"]) == 2
    cases = [dict(case(name), source="a") for name in ("One?", "Two?", "Three?")]
    (tmp_path / "tests.json").write_text(DraftedCases(cases=cases).model_dump_json())

    def approved():
        text = (tmp_path / "tests.json").read_text("utf-8")
        return [
            each.question for each in DraftedCases.model_validate_json(text).cases if each.approved
        ]

    def answer(replies):
        waiting = iter(replies)

        def read(prompt):
            try:
                return next(waiting)
            except StopIteration:
                raise EOFError from None

        monkeypatch.setattr("builtins.input", read)

    answer(["later", "yes", "q"])
    assert main(["review"]) == 0
    assert approved() == ["Two?"]
    assert "--judge" not in capsys.readouterr().out
    answer(["y"])  # and then the input ends
    assert main(["review"]) == 0
    assert approved() == ["One?", "Two?"]


def test_a_failure_does_not_lose_what_was_drafted(docs):
    (docs / "returns.md").write_text("They take 30 days")

    class Failing(MockLLMProvider):
        fail_at = 3
        error = LLMUnavailableError("busy")

        def call(self, request):
            if len(self.requests) >= self.fail_at:
                raise self.error
            return super().call(request)

    replies = [{"cases": [case()]}, {"answers": []}, {"answers": ["14"]}]
    found = draft_cases(Failing(replies=replies), docs, count=2)
    assert len(found.cases) == 1
    assert found.skipped == {"returns.md": "the model failed: busy"}

    llm = Failing(replies=replies)
    llm.fail_at = 0
    with pytest.raises(LLMUnavailableError):
        draft_cases(llm, docs, count=2)
    llm.error = LLMRequestError("bad key")
    with pytest.raises(LLMRequestError):
        draft_cases(llm, docs, count=2)


def test_what_cannot_be_drafted(docs, tmp_path):
    (tmp_path / "empty").mkdir()
    with pytest.raises(DocumentError):
        draft_cases(MockLLMProvider(), tmp_path / "empty")
    with pytest.raises(DocumentError):
        quotes_from(tmp_path / "missing")
    with pytest.raises(ConfigError):
        draft_cases(MockLLMProvider(), docs, count=0)


def test_the_example_runs():
    example = Path(__file__).parent.parent / "examples" / "document_tests.py"
    result = subprocess.run([sys.executable, example], capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr
    assert "How many days do I have to return an unused lamp? (can be guessed)" in result.stdout
    assert "2 of 2 passed" in result.stdout and "0 of 2 passed" in result.stdout


def test_the_command_says_why_nothing_is_left(docs, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    llm = MockLLMProvider(replies=[{"cases": [case(quote="They take 15 days")]}])
    monkeypatch.setattr("agentcrux.cli.evaluate.get_llm_provider", lambda config: llm)
    assert main(["draft", "docs", "--model", "mock"]) == 1
    shown = capsys.readouterr().out
    assert "thrown out: How long?" in shown and "stronger model" in shown
    assert not (tmp_path / "tests.json").exists()


def test_review_says_if_a_judge_is_needed(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    cases = [dict(WHY, source="a", approved=True)]
    (tmp_path / "tests.json").write_text(DraftedCases(cases=cases).model_dump_json())
    assert main(["review"]) == 0
    assert (
        "1 approved. Next: agentcrux check my_agent.py:ask --judge MODEL" in capsys.readouterr().out
    )
