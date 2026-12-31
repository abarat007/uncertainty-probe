"""Headline claims, checked one by one against the published tables. Runs in a fresh checkout."""

import re

import numpy as np
import pandas as pd
import pytest

from extension.check_numbers import DOCS, saved_values, unmatched
from extension.common import RESULTS, ROOT


def row(table, **where):
    t = pd.read_csv(RESULTS / f"{table}.csv")
    t = t[np.logical_and.reduce([t[k] == v for k, v in where.items()])]
    assert len(t) == 1, where
    return t.iloc[0]


@pytest.mark.parametrize(
    "model,probe,top,weighted", [("qwen", 0.687, 0.698, 0.528), ("smol", 0.625, 0.643, 0.499)]
)
def test_original_pilot_findings_are_unchanged(model, probe, top, weighted):
    for method, value in (("probe", probe), ("max_prob", top), ("weighted", weighted)):
        r = row("pilot_performance", model=model, method=method)
        assert round(r.macro_auroc, 3) == value and r.n == 1446


@pytest.mark.parametrize(
    "model,value,low,high", [("qwen", 0.642, 0.591, 0.693), ("smol", 0.512, 0.458, 0.564)]
)
def test_disagreement_claim(model, value, low, high):
    r = row("exp1_disagreement", model=model, method="probe")
    assert (round(r.macro_auroc, 3), round(r.lower, 3), round(r.upper, 3), r.n) == (value, low, high, 533)


def test_groups_cover_every_question_and_match_error_totals():
    g = pd.read_csv(RESULTS / "exp1_groups.csv").set_index("group").n
    assert g.sum() == 1446
    assert g.only_qwen_wrong + g.both_wrong == 623 and g.only_smol_wrong + g.both_wrong == 820


def test_digits_to_words_claims():
    q = row("exp2b_changes", model="qwen", version="words", measure="change_probe")
    s = row("exp2b_changes", model="smol", version="words", measure="change_probe")
    assert round(q.estimate, 3) == 0.011 and q.lower > 0 and q.n == 100
    assert round(s.estimate, 3) == -0.027 and s.upper < 0
    flips = [
        row("exp2b_changes", model=m, version="reversed", measure="answer_changed").estimate
        for m in ("qwen", "smol")
    ]
    assert flips == pytest.approx([0.66, 0.70])


def test_review_budget_matches_the_demo_and_uses_equal_budgets():
    t = pd.read_csv(RESULTS / "exp3_review_budget.csv")
    assert (t.groupby(["model", "allocation", "budget"]).reviewed.nunique() == 1).all()
    for model, found in (("qwen", (168, 182, 137)), ("smol", (194, 210, 166))):  # as in site/test.mjs
        for method, n in zip(("probe", "max_prob", "weighted"), found, strict=True):
            r = row("exp3_review_budget", model=model, allocation="within_subject", budget=0.2, method=method)
            assert (r.errors_found, r.reviewed) == (n, 289)


@pytest.mark.parametrize("name", DOCS)
def test_document_numbers_exist_and_links_resolve(name):
    text = re.sub(
        r"<!--.*?-->", "", (ROOT / name).read_text(), flags=re.S
    )  # commented-out parts are not shown
    assert unmatched(text, saved_values()) == []
    for link in re.findall(r"\]\((?!http|#)([^)#]+)\)", text):
        assert (ROOT / link).exists(), link


def test_number_check_catches_a_wrong_value():
    assert unmatched("AUROC 0.6871 and 12.34%", np.array([0.687, 0.5])) == ["0.6871", "12.34%"]


def test_leave_out_claims():
    t = pd.read_csv(RESULTS / "exp4_leave_subject_out.csv").set_index("left_out")
    original, maths = t.percentile_gap["none"], t.percentile_gap["high_school_mathematics"]
    controls = t.percentile_gap.drop(["none", "high_school_mathematics"])
    assert len(controls) == 5 and (t.n_train.drop("none") == 850).all()
    assert round(original, 3) == 0.407 and round(maths, 3) == 0.226
    assert original / 2 < maths < controls.min()  # the "partly" reading
