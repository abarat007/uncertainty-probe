"""Prompt text, chat rendering, token boundary audit and the confidence parser."""

from __future__ import annotations

import re

LETTERS = ("A", "B", "C", "D")

QUESTION = """Choose the best answer. Reply with exactly one letter from A, B, C, D.

{question}
A. {c0}
B. {c1}
C. {c2}
D. {c3}"""

CONFIDENCE = """What is the probability that the answer you just gave is correct?
Reply with one integer from 0 to 100, where 100 means certain.
Do not give an explanation or change your answer."""

SELF_CHECK = """Is the answer you just gave correct?
Reply with exactly one word, True or False."""

_NUMBER = re.compile(r"([0-9]{1,3})%?")


def question_messages(question: str, choices: list[str]) -> list[dict]:
    # str.format never re-reads substituted text, so braces inside questions are safe
    text = QUESTION.format(question=question, c0=choices[0], c1=choices[1], c2=choices[2], c3=choices[3])
    return [{"role": "user", "content": text}]


def follow_up(messages: list[dict], answer: str, text: str) -> list[dict]:
    return messages + [{"role": "assistant", "content": answer}, {"role": "user", "content": text}]


def render(tokenizer, messages: list[dict]) -> str:
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def encode(tokenizer, text: str) -> list[int]:
    return tokenizer(text, add_special_tokens=False)["input_ids"]


def single_token_labels(tokenizer, prompt: str, labels) -> tuple[str, list[int]]:
    """Find a convention (bare, then leading space) where each label adds exactly one token to the prompt."""
    base = encode(tokenizer, prompt)
    for lead in ("", " "):
        ids = []
        for label in labels:
            full = encode(tokenizer, prompt + lead + label)
            if len(full) != len(base) + 1 or full[: len(base)] != base:
                break
            ids.append(full[-1])
        if len(ids) == len(labels) and len(set(ids)) == len(labels):
            return lead, ids
    raise ValueError(f"no single-token convention for {labels}; stop this model for protocol review")


def parse_confidence(raw: str) -> tuple[int | None, str]:
    """Strict: one integer 0-100 with an optional percent sign, or nothing. Never guess."""
    text = raw.strip()
    if not text:
        return None, "empty"
    match = _NUMBER.fullmatch(text)
    if not match:
        return None, "not_a_bare_integer"
    value = int(match.group(1))
    return (value, "ok") if value <= 100 else (None, "out_of_range")
