# Tests from your documents

Does your agent really answer from your files? A model can write the test questions, with the words
in your files that prove each answer. You approve them, and then test any agent on them.

```sh
agentcrux draft docs --model anthropic:claude-opus-5-6
agentcrux review
agentcrux check assistant.py:ask --judge anthropic:claude-haiku-5-5
```

**1. Draft.** This reads the folder, and writes ten questions to `tests.json`. Ask for more with
`--count`. A question is thrown out if its proof isn't in the file, or if the model gives another
answer when it's asked again.

**2. Review.** It shows them one by one, and you decide:

```text
1 of 9: How many days do I have to return an unused lamp?
  answer: 30 days, and you get your money back.
  needs:  30
  proof:  'You can return unused lamps within 30 days' (returns.md)
Keep it? [y]es, [n]o, [l]ater, [q]uit:
```

Do read them: a model can misunderstand your files, or ask what nobody wants to know. A note tells
you if the model also got it right *without* the file. A good answer to such a question doesn't show
that your agent used your files.

**3. Check.** `assistant.py:ask` is a function that takes a question and returns the answer. It can use
agentcrux, another framework or none. The result looks like that of [`evaluate()`](evaluation.md),
and the command fails if an answer does, for use in CI.

## Quotes

Every answer must also quote your files in "quotation marks", and code checks that the words are
really there. Tell your agent to, for example with this in its instructions:

```text
End with the words that prove your answer, copied exactly from the documents, in "quotation marks".
```

Without that, an agent can pass by guessing. A quote shows that the words are in your files, not that
the agent understood them. If your agent shouldn't quote, use `--no-quotes`.

## Good to know

- **Numbers and names** are checked by code. An answer to a "why" or "how" can be worded in many ways,
  so a model judges whether it says what it should. Without `--judge`, those are listed as
  `NOT CHECKED`, and the command fails.
- **Which model:** use a strong one to draft, and a cheap one to judge. In our tests, Claude Opus 5.6
  cost about 4 cents for each question it drafted, and Claude Haiku 5.5 about 0.01 cents for each
  answer it judged.
- **Local models:** use `--model openai:qwen3:1.7b --base-url http://localhost:11434/v1`, and nothing
  leaves your computer. `check` takes `--base-url` too, for the judge. But small models are slow and
  often wrong at this: this one took 9 minutes for four questions, and one of those was wrong. They
  do better as the agent that you test.
- **Large folders:** it reads as many parts as you ask for questions, spread evenly, and not all of it.
- **Private files:** their text is sent to the model that drafts, and `tests.json` has pieces of it.
- **When files change,** the approved answers may be out of date. Delete those questions from
  `tests.json`, or draft again into another file with `--tests`.

## In Python

```python
from agentcrux import evaluate, get_judge_provider
from agentcrux.evaluation import DraftedCases, draft_cases, quotes_from

found = draft_cases(llm, "docs", count=20)
for case in found.cases:
    print(case.question, case.answer, case.quote, case.guessable)
    case.approved = True  # once you have read it

report = evaluate(ask, found.to_cases(get_judge_provider(llm=llm)))
```

`quotes_from("docs")` is the check for quotes, to use in any `Case`. Keep the questions with
`found.model_dump_json()`, and load them with `DraftedCases.model_validate_json()`.

Example: [`document_tests.py`](../examples/document_tests.py).

[All pages](README.md)
