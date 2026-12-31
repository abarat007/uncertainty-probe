"""Supplementary checks, run settings, public predictions and the site summary."""

import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from extension import (
    common,
    exp3_review_budget,
    exp5_supplementary,
    exp6_matched_error_rate,
    publish_predictions,
    site_summary,
)
from extension.common import PREDICTIONS, PUBLISHED, ROOT, RunError, load_published
from extension.exp1_cross_model import match_models
from extension.reproduce_analysis import compare


# Direct comparison of the two probes
def disagreement(n=40):
    """Half the questions are wrong for Qwen only, half for SmolLM2 only."""
    rng = np.random.default_rng(0)
    qwen_wrong = np.arange(n) % 2
    return pd.DataFrame({"item_id": [f"q{i}" for i in range(n)], "subject": np.repeat(["a", "b"], n // 2),
                         "group": np.where(qwen_wrong, "only_qwen_wrong", "only_smol_wrong"), "y_qwen": qwen_wrong, "y_smol": 1 - qwen_wrong,
                         "probe_qwen": qwen_wrong + 0.0, "probe_smol": rng.random(n)})  # fmt: skip


def test_model_comparison_uses_each_models_own_labels():
    d = disagreement()
    d["probe_smol"] = 1.0 - d.y_smol  # always wrong way round
    r = exp5_supplementary.compare_models(d, "probe", {})
    assert (r["estimate"], r["lower"], r["upper"], r["n"], r["subjects"]) == (1.0, 1.0, 1.0, 40, 2)


def test_model_comparison_resamples_the_same_questions_for_both_models():
    d = disagreement()
    d["probe_smol"] = 1 - (d.probe_qwen + np.random.default_rng(1).random(40))
    d["probe_qwen"] = 1 - d.probe_smol  # both scores rank every pair identically for their own labels
    r = exp5_supplementary.compare_models(d, "probe", {})
    assert (
        abs(r["estimate"]) < 1e-12 and abs(r["lower"]) < 1e-12 and abs(r["upper"]) < 1e-12
    )  # independent draws would not cancel


def test_model_comparison_is_deterministic():
    a, b = (exp5_supplementary.compare_models(disagreement(), "probe", {}) for _ in range(2))
    assert a == b


def test_small_subjects_need_ten_questions_in_both_groups():
    d = pd.DataFrame(
        {"subject": ["a"] * 20 + ["b"] * 19, "group": ["x"] * 10 + ["y"] * 10 + ["x"] * 10 + ["y"] * 9}
    )
    assert exp5_supplementary.small_subjects(d) == ["b"]


# Overlap
def test_overlap_counts_and_metrics():
    y = np.array([1, 0, 1, 1, 0, 0])
    r = exp5_supplementary.overlap(np.array([0, 1, 2]), np.array([2, 3]), y)
    assert (r["n_both"], r["n_only_a"], r["n_only_b"]) == (1, 2, 1)
    assert (r["errors_both"], r["errors_only_a"], r["errors_only_b"]) == (1, 1, 1)
    assert r["precision_only_a"] == 0.5 and r["overlap_coefficient"] == 0.5 and r["jaccard"] == 0.25


def test_overlap_of_identical_and_empty_selections():
    y = np.ones(3, int)
    same = exp5_supplementary.overlap(np.array([0, 1]), np.array([1, 0]), y)
    assert same["overlap_coefficient"] == same["jaccard"] == 1.0 and np.isnan(same["precision_only_a"])
    assert np.isnan(exp5_supplementary.overlap(np.array([], int), np.array([], int), y)["jaccard"])


def test_review_quota_rounds_half_to_even():
    # Python and JavaScript differ here; site/logic.js must follow this rule.
    assert [
        exp3_review_budget.quota(n, b) for n, b in ((150, 0.05), (150, 0.15), (100, 0.005), (146, 0.2))
    ] == [8, 22, 0, 29]


# Run settings
def fake_run(tmp_path, **changes):
    run, data = tmp_path / "run", tmp_path / "data"
    data.mkdir()
    (data / "questions.parquet").write_bytes(b"x")
    info = {"fixture": False, "config": {"models": {"qwen": "", "smol": ""}}, "config_hash": common.config_hash(common.CFG),
            "data_hashes": {"questions.parquet": common.sha256_file(data / "questions.parquet")}} | changes  # fmt: skip
    for f in ("run.json", *common.RUN_FILES):
        (run / f).parent.mkdir(parents=True, exist_ok=True)
        (run / f).write_text(json.dumps(info))
    return run, data


def test_valid_run_is_accepted(tmp_path):
    run, data = fake_run(tmp_path)
    assert common.validate_run(run, data) == run


@pytest.mark.parametrize(
    "changes,message",
    [({"fixture": True}, "fabricated"), ({"config": {"models": {"qwen": ""}}}, "covers models"), ({"config_hash": "other"}, "configuration"),
     ({"data_hashes": {"questions.parquet": "other"}}, "not the file"), ({"data_hashes": {"gone.parquet": ""}}, "missing")],
)  # fmt: skip
def test_unsuitable_runs_are_refused(tmp_path, changes, message):
    with pytest.raises(RunError, match=message):
        common.validate_run(*fake_run(tmp_path, **changes))


def test_missing_and_incomplete_runs_are_explained(tmp_path):
    with pytest.raises(RunError, match="reproduce_analysis"):
        common.validate_run(tmp_path / "none", tmp_path)
    run, data = fake_run(tmp_path)
    (run / "scored.parquet").unlink()
    with pytest.raises(RunError, match="missing scored.parquet"):
        common.validate_run(run, data)


def test_explicit_run_setting_is_used_and_checked(tmp_path):
    env = os.environ | {"UNCERTAINTY_RUN": str(tmp_path / "nowhere")}
    r = subprocess.run(
        [sys.executable, "-c", "from extension.common import pilot_run; pilot_run()"],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
    )
    assert r.returncode != 0 and "no pilot run at" in r.stderr


def test_no_run_folder_is_written_into_the_code():
    for path in (ROOT / "extension").glob("*.py"):
        lines = [line for line in path.read_text().splitlines() if "pilot-2026" in line]
        assert all(line.startswith("PUBLISHED_RUN = ") for line in lines), path.name


# Public predictions
def test_published_predictions_schema():
    raw = pd.read_csv(PREDICTIONS)
    assert list(raw.columns) == list(common.COLUMNS)
    assert raw.groupby("model").question_id.nunique().to_dict() == {"qwen": 1446, "smol": 1446}
    assert not raw.isna().any().any() and raw.subject.nunique() == 10
    risks = [c for c in raw if c.endswith("_risk") or c == "p_false"]
    assert raw[risks].to_numpy().min() >= 0 and raw[risks].to_numpy().max() <= 1
    assert set(raw.wrong) == {0, 1} and set(raw.chosen_index) == {0, 1, 2, 3}
    assert raw.question_id.str.fullmatch(r"q\d{4}").all()  # no text columns beyond IDs and labels
    assert common.sha256_file(PREDICTIONS) in (PUBLISHED / "README.md").read_text()


def test_published_labels_match_and_oppose_on_disagreement():
    both = match_models(load_published())
    split = both[both.group.isin(["only_qwen_wrong", "only_smol_wrong"])]
    assert len(both) == 1446 and len(split) == 533 and (split.y_qwen + split.y_smol == 1).all()


def test_neutral_ids_keep_the_original_order():
    d = pd.DataFrame(
        {c: 0 for c in set(common.COLUMNS.values()) - {"numeric_choices"}}, index=range(3)
    ).assign(item_id=["b/2", "a/9", "b/10"])
    out = publish_predictions.build(d, {"a/9"})
    assert out.question_id.tolist() == ["q0003", "q0001", "q0002"] and out.numeric_choices.tolist() == [
        0,
        1,
        0,
    ]


def test_compare_reports_changes(tmp_path):
    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    pd.DataFrame({"model": ["qwen"], "x": [1.0]}).to_csv(a, index=False)
    for frame, message in (({"model": ["qwen"], "x": [1.0]}, None), ({"model": ["qwen"], "x": [1.001]}, "column x"), ({"model": ["smol"], "x": [1.0]}, "column model")):  # fmt: skip
        pd.DataFrame(frame).to_csv(b, index=False)
        problem = compare(a, b)
        assert problem is None if message is None else message in problem


def test_site_summary_is_current():
    assert json.loads(site_summary.PATH.read_text()) == json.loads(json.dumps(site_summary.build()))


# Matched error rate
def test_matched_training_sets_differ_in_mathematics_error_rate():
    y = np.r_[np.zeros(591), np.ones(259), np.zeros(56), np.ones(114)].astype(
        int
    )  # the pilot's counts for Qwen
    maths = np.arange(1020) >= 850
    rng = np.random.default_rng(0)
    sets = {
        k: exp6_matched_error_rate.choose(y, maths, *n, rng) for k, n in exp6_matched_error_rate.MIXES.items()
    }
    for rows in sets.values():
        assert len(rows) == len(set(rows)) == 931 and maths[rows].sum() == 81 and set(range(850)) <= set(rows)
    rate = {k: y[rows][maths[rows]].mean() for k, rows in sets.items()}
    assert abs(rate["matched"] - 259 / 850) < 0.01 and abs(rate["usual"] - 114 / 170) < 0.01


@pytest.mark.parametrize(
    "args,want",
    [((-0.1, 0.3, 0.2, 0.9), "inconclusive"), ((0.1, 0.3, 0.2, 0.7), "mainly the error rate"), ((0.1, 0.1, 0.05, 0.5), "both"),
     ((0.1, 0.1, 0.05, 0.3), "not mainly the error rate"), ((0.1, 0.1, -0.01, 0.9), "not mainly the error rate"),
     ((0.1, -0.1, -0.2, -0.5), "not mainly the error rate")],
)  # fmt: skip
def test_matched_reading_rule(args, want):
    assert exp6_matched_error_rate.reading(*args) == want


def test_saved_matched_result():
    t = pd.read_csv(PUBLISHED / "exp6_matched_error_rate.csv").set_index("training_set")
    e = pd.read_csv(PUBLISHED / "exp6_effects.csv").set_index("effect")
    d = e.loc["error_rate_effect"]
    assert abs(t.percentile_gap.usual - t.percentile_gap.matched - d.estimate) < 1e-5
    share = e.estimate.share_from_error_rate
    assert (
        exp6_matched_error_rate.reading(e.lower.mathematics_effect, d.estimate, d.lower, share)
        == "mainly the error rate"
    )
    assert (
        abs(t.numeric_train_questions.usual - t.numeric_train_questions.matched) < 1
    )  # numeric content is held fixed
