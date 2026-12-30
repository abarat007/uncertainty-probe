"""Extension logic on small synthetic fixtures. No saved results or models are needed."""

import numpy as np
import pandas as pd
import pytest

from extension import common
from extension import exp1_cross_model as e1
from extension import exp2a_numeric_existing as e2a
from extension import exp2b_analyse as e2b
from extension import exp2b_items as items
from extension import exp3_review_budget as e3
from extension import exp4_leave_subject_out as e4
from uncertainty.metrics import macro_auroc


def predictions():
    rows = []
    for model, chosen in (("qwen", [0, 0, 1, 1]), ("smol", [0, 1, 0, 1])):
        for i, c in enumerate(chosen):
            rows.append({"model": model, "item_id": f"q{i}", "subject": "s", "split": "ood_test", "gold": 0,
                         "predicted_index": c, "y": int(c != 0), "probe": 0.1 * i, "max_prob": 0.2})  # fmt: skip
    return pd.DataFrame(rows)


# Experiment 1
def test_matching_builds_the_four_groups_regardless_of_row_order():
    both = e1.match_models(predictions().sample(frac=1, random_state=0)).set_index("item_id")
    assert both.group.to_dict() == {"q0": "both_correct", "q1": "only_smol_wrong", "q2": "only_qwen_wrong", "q3": "both_wrong"}  # fmt: skip


@pytest.mark.parametrize("column,value", [("gold", 3), ("subject", "other"), ("split", "train")])
def test_matching_rejects_questions_that_differ(column, value):
    p = predictions()
    p.loc[5, column] = value
    with pytest.raises(ValueError, match=column):
        e1.match_models(p)


def test_matching_rejects_missing_and_repeated_questions():
    p = predictions()
    with pytest.raises(ValueError, match="same questions"):
        e1.match_models(p.iloc[:-1])
    with pytest.raises(pd.errors.MergeError):
        e1.match_models(pd.concat([p, p.iloc[[0]]]))


def test_on_disagreement_questions_labels_are_opposite():
    both = e1.match_models(predictions())
    d = both[both.group.isin(["only_qwen_wrong", "only_smol_wrong"])]
    assert (d.y_qwen + d.y_smol == 1).all()
    a = macro_auroc(d.y_qwen, d.probe_qwen, d.subject)
    assert a + macro_auroc(d.y_smol, d.probe_qwen, d.subject) == pytest.approx(1)


# Bootstrap
def test_bootstrap_keeps_stratum_sizes_and_is_reproducible():
    strata = np.array(["a"] * 3 + ["b"] * 5)
    f = lambda i: np.array([(strata[i] == "a").sum(), i.sum()])  # noqa: E731
    one, two = (common.stratified_bootstrap(strata, f, draws=50) for _ in range(2))
    assert (one[:, 0] == 3).all() and (one == two).all()


def test_interval_ignores_undefined_draws():
    assert common.interval(np.array([1.0, 1.0, np.nan])) == (1.0, 1.0)
    assert np.isnan(common.interval(np.array([np.nan]))).all()


# Experiment 2A
def test_within_subject_gap_ignores_difficulty_between_subjects():
    subjects = np.array(["easy"] * 4 + ["hard"] * 4)
    numeric = np.array([1, 0, 0, 0, 1, 1, 1, 0], bool)
    value = np.array([0.0] * 4 + [1.0] * 4)  # only the subject matters
    assert e2a.within_subject_gap(value, numeric, subjects) == 0
    assert np.isnan(e2a.within_subject_gap(value, np.zeros(8, bool), subjects))


# Experiment 2B
@pytest.mark.parametrize("n,words", [(0, "zero"), (13, "thirteen"), (20, "twenty"), (24, "twenty-four"), (50, "fifty"),
                                     (100, "one hundred"), (105, "one hundred five"), (999, "nine hundred ninety-nine")])  # fmt: skip
def test_number_words(n, words):
    assert items.to_words(n) == words


def test_number_words_are_unique_and_bounded():
    assert len({items.to_words(n) for n in range(1000)}) == 1000
    for bad in (-1, 1000):
        with pytest.raises(ValueError):
            items.to_words(bad)


@pytest.mark.parametrize(
    "text", ["-3", "3.5", "1/2", "3 cm", "$5", "1,000", "1945", "007", "2^3", "5%", "", "x"]
)
def test_only_bare_whole_numbers_qualify(text):
    assert not items.is_whole_number(text)
    assert items.is_whole_number(" 24 ")


def test_versions_keep_the_correct_answer_and_order():
    choices, gold = ["5", "24", "100", "7"], 1
    v = items.versions(choices, gold)
    assert v["words"] == (["five", "twenty-four", "one hundred", "seven"], 1)
    assert v["reversed"] == (["7", "100", "24", "5"], 2)
    for options, g in v.values():
        assert options[g] in ("24", "twenty-four")


def test_exclusion_rules():
    good = ["1", "2", "3", "4"]
    assert items.exclusion("How many apples are left?", good, 0) is None
    assert items.exclusion("What is the tens digit of 42?", good, 0) == "written_form_or_date_may_matter"
    assert items.exclusion("How many?", ["1", "2", "3", "4 kg"], 0) == "options_not_whole_numbers"
    assert items.exclusion("How many?", ["1", "2", "3", "3"], 0) == "malformed"


def runs():
    base = {"item_id": ["a", "b"], "probe_log_odds": [0.0, 0.0], "max_prob": [0.3, 0.3]}
    digits = pd.DataFrame(
        base
        | {
            "version": "digits",
            "probe": [0.5, 0.6],
            "chosen": [0, 1],
            "chosen_value": [5, 7],
            "wrong": [0, 1],
        }
    )
    words = pd.DataFrame(
        base
        | {"version": "words", "probe": [0.4, 0.6], "chosen": [0, 2], "chosen_value": [5, 9], "wrong": [0, 0]}
    )
    return pd.concat([digits, words.iloc[::-1]])


def test_paired_changes_match_by_question():
    c = e2b.paired(runs(), "words")
    assert c.change_probe.tolist() == pytest.approx([-0.1, 0.0])
    assert c.same_answer.tolist() == [True, False] and c.wrong_to_right.tolist() == [False, True]


def test_paired_changes_reject_missing_versions_and_broken_answer_keys():
    with pytest.raises(ValueError, match="same questions"):
        e2b.paired(runs().iloc[:-1], "words")
    broken = runs()
    broken["chosen_value"] = 5
    with pytest.raises(ValueError, match="answer key"):
        e2b.paired(broken, "words")


# Experiment 3
def test_review_takes_the_riskiest_answers_first():
    risk, y = np.array([0.1, 0.9, 0.5, 0.2]), np.array([0, 1, 1, 0])
    rows = e3.reviewed(risk, [np.arange(4)], 0.5)
    assert sorted(rows) == [1, 2]  # higher score means more risk
    assert e3.summarise(int(y[rows].sum()), 2, 2, 4) == {"reviewed": 2, "errors_found": 2, "recall": 1.0, "precision": 1.0, "error_rate_unreviewed": 0.0}  # fmt: skip


def test_review_quota_applies_inside_each_subject_and_ties_keep_order():
    subjects = np.array(["a"] * 4 + ["b"] * 4)
    risk = np.r_[np.full(4, 0.9), np.full(4, 0.1)]
    assert e3.reviewed(risk, e3.blocks_of(subjects), 0.25).tolist() == [0, 4]
    assert e3.reviewed(risk, [np.arange(8)], 0.25).tolist() == [0, 1]


def test_random_review_and_empty_cases():
    y = np.array([1, 0, 0, 0, 1, 1, 1, 1])
    blocks = [np.arange(4), np.arange(4, 8)]
    assert e3.expected_random(y, blocks, 0.5) == pytest.approx(2 * 0.25 + 2 * 1.0)
    none = e3.summarise(0, 0, 0, 4)
    assert np.isnan(none["recall"]) and np.isnan(none["precision"]) and none["error_rate_unreviewed"] == 0
    assert np.isnan(e3.summarise(2, 4, 2, 4)["error_rate_unreviewed"])


# Follow-up: leaving out one training subject
@pytest.mark.parametrize(
    "maths,expected", [(0.2, "supported"), (0.19, "supported"), (0.3, "partly"), (0.35, "not supported"), (0.5, "not supported")]
)  # fmt: skip
def test_leave_out_reading_rule(maths, expected):
    assert e4.reading(0.4, maths, [0.35, 0.42]) == expected


def test_percentiles_stay_inside_each_subject():
    got = e4.percentile_within(np.array([0.1, 0.9, 5.0, 4.0]), np.array(["a", "a", "b", "b"]))
    assert got.tolist() == [0.5, 1.0, 1.0, 0.5]
