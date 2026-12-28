# Does my agent really answer from my files?

An agent can give a right answer by luck, or a wrong one that sounds right. This finds out which
answers have proof in your files.

You need an agent that answers from a folder. Here it's the lamp shop assistant from the
[tutorial](../first-assistant.md), with one more sentence in its instructions:

```text
End with the words that prove your answer, copied exactly from the documents, in "quotation marks".
```

## Try it

```sh
agentcrux draft docs --model anthropic:claude-opus-5-6
agentcrux review
agentcrux check assistant.py:ask --judge anthropic:claude-haiku-5-5
```

The first command has a model write questions from your files, the second lets you approve them, and
the third asks your agent. `assistant.py:ask` can be any Python function that takes a question and
returns an answer, so the agent doesn't have to be built with agentcrux.

## A real run

We ran all three with a small local model, `qwen3:1.7b`, to draft, answer and judge. The end of the
result:

```text
PASS  What is the policy regarding deliveries in other countries?
PASS  What is the policy regarding returns for used lamps?
FAIL  What is the return policy for unused lamps?
      not met: quotes the documents (not in the documents: "The return policy allows returns within
      30 days of purchase, provided the lamp is unused and in its original condition. Please refer
      to the shop's Terms and Conditions for de...)

2 of 3 passed (67%), 17.8 s on average
```

**The assistant made up that quote.** The 30 days are right, so a quick look would have missed it. But
the shop's files say nothing about "original condition" or "Terms and Conditions".

## What it cost

- **With the local model:** nothing, but it was slow. Drafting four questions took 9 minutes, and one
  of them was wrong, so we rejected it in the review.
- **With Claude,** on 12 pages of this guide: about 4 cents for each question that Claude Opus 5.6
  drafted, and about 0.1 cents for each answer from Claude Haiku 5.5, judging included. We asked nine
  questions twice. An agent that searched the pages passed 18 of 18, and one that hadn't seen them
  passed 6 of 18, before quotes were required.

## Where it falls short

- A quote proves that the words are in your files, not that the agent understood them.
- The questions are written by a model, so read them before you approve them.
- We have tried it on clean, well-written documents: a paper, this guide and the lamp shop. If yours are
  messier, [tell us how it went](https://github.com/ashlabx/agentcrux/issues).

**More:** [all options](../tests-from-documents.md), and [writing tests yourself](../evaluation.md).

[All use cases](README.md)
