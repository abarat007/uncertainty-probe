"""Experiment 2B: choose fresh questions whose four options are bare whole numbers, and spell the options out.

Run once, before any model sees these questions: python -m extension.exp2b_items
Writes IDs and exclusion counts to results/, question text to artifacts/extension/ (not in Git).
"""

from __future__ import annotations

import re

import pandas as pd

from uncertainty.config import read_json, sha256_text
from uncertainty.data import load_mmlu, near_pairs, normalize, schema_problem

from .common import CFG, OUT, RESULTS, ROOT, SEED, save_json, save_table

TARGET = 100
ONES = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
        "seventeen eighteen nineteen").split()  # fmt: skip
TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()
WHOLE = re.compile(r"0|[1-9]\d{0,2}")
# Stems where the written form of a number could matter, or where the options could be dates.
FORM_MATTERS = re.compile(
    r"\bdigits?\b|\bround(ed|ing)?\b|\bestimat|place value|\bnumerals?\b|\broman\b|\bbinary\b|\bhex|\boctal\b"
    r"|\bbase\b|\bdecimals?\b|\bscientific notation\b|\bword form\b|\bwritten\b|\bspell|\bletters?\b"
    r"|\byears?\b|\bcentury\b|\bdate\b|\bwhen (was|did|were)\b|\boutput\b|\bprint",
    re.I,
)  # fmt: skip


def to_words(n: int) -> str:
    """0-999 in English: 24 -> twenty-four, 315 -> three hundred fifteen."""
    if not 0 <= n <= 999:
        raise ValueError(f"{n} is outside 0-999")
    if n < 20:
        return ONES[n]
    if n < 100:
        return TENS[n // 10] + (f"-{ONES[n % 10]}" if n % 10 else "")
    return f"{ONES[n // 100]} hundred" + (f" {to_words(n % 100)}" if n % 100 else "")


def is_whole_number(option: str) -> bool:
    """A bare integer 0-999: no sign, unit, comma, leading zero, decimal point or expression."""
    return bool(WHOLE.fullmatch(option.strip()))


def versions(choices: list[str], gold: int) -> dict[str, tuple[list[str], int]]:
    """The three presentations of one question: options and the position of the correct one."""
    digits = [c.strip() for c in choices]
    return {
        "digits": (digits, gold),
        "words": ([to_words(int(c)) for c in digits], gold),
        "reversed": (digits[::-1], 3 - gold),
    }


def exclusion(question: str, choices: list[str], gold: int) -> str | None:
    if schema_problem(question, choices, gold):
        return "malformed"
    if not all(map(is_whole_number, choices)):
        return "options_not_whole_numbers"
    if FORM_MATTERS.search(question):
        return "written_form_or_date_may_matter"
    return None


def main() -> None:
    from huggingface_hub import HfApi

    source = read_json(ROOT / "configs" / "resources.lock.json")["dataset"]
    files = HfApi().list_repo_files(source["repo"], repo_type="dataset", revision=source["revision"])
    subjects = sorted({f.split("/")[0] for f in files if f.endswith("test-00000-of-00001.parquet")} - {"all"})
    raw = load_mmlu(source["repo"], source["revision"], subjects, "test")
    pilot = pd.read_parquet(ROOT / "data" / "split_manifest.parquet")
    pilot_stems = [normalize(q) for q in pd.read_parquet(ROOT / "data" / "questions.parquet").question]

    raw["reason"] = [
        exclusion(q, c, g) for q, c, g in zip(raw.question, raw.choices, raw.answer, strict=True)
    ]
    fine = raw.reason.isna()
    raw.loc[fine & raw.subject.isin(CFG["subjects"]["source"]), "reason"] = "probe_training_subject"
    raw.loc[raw.reason.isna() & raw.item_id.isin(pilot.item_id), "reason"] = "used_in_pilot"
    left = raw[raw.reason.isna()].copy()
    stems = left.question.map(normalize).tolist()
    near = {
        j
        for i, j, _ in near_pairs(pilot_stems + stems, CFG["near_duplicate_cosine"])
        if j >= len(pilot_stems)
    }
    raw.loc[left.index[[i for i in range(len(left)) if i + len(pilot_stems) in near]], "reason"] = (
        "near_duplicate"
    )

    manual = read_json(ROOT / "extension" / "exp2b_manual_exclusions.json")
    unknown = set(manual) - set(raw.item_id[raw.reason.isna()])
    if unknown:
        raise ValueError(f"manual exclusions that the rules already removed: {sorted(unknown)}")
    raw.loc[raw.item_id.isin(manual), "reason"] = "manual_review"

    eligible = raw[raw.reason.isna()].copy()
    eligible["order"] = [sha256_text(f"{SEED}exp2b{i}") for i in eligible.item_id]
    chosen = eligible.sort_values("order").head(TARGET).sort_values("item_id")
    OUT.mkdir(parents=True, exist_ok=True)
    chosen[["item_id", "subject", "question", "choices", "answer"]].to_parquet(
        OUT / "exp2b_items.parquet", index=False
    )
    eligible[["item_id", "question", "choices", "answer"]].to_parquet(
        OUT / "exp2b_eligible.parquet", index=False
    )
    save_table("exp2b_item_ids", chosen[["item_id", "subject"]])
    counts = {"mmlu_test_questions": len(raw), "excluded": raw.reason.value_counts().to_dict(),
              "eligible": len(eligible), "chosen": len(chosen), "chosen_by_subject": chosen.subject.value_counts().to_dict()}  # fmt: skip
    save_json(RESULTS / "exp2b_item_counts.json", counts)
    print(counts)


if __name__ == "__main__":
    main()
