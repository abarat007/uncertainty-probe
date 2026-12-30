import numpy as np
import pytest

from uncertainty import metrics as M


def test_auroc_known_cases():
    y = [1, 1, 0, 0]
    assert M.auroc(y, [0.9, 0.8, 0.2, 0.1]) == 1.0
    assert M.auroc(y, [0.1, 0.2, 0.8, 0.9]) == 0.0
    assert M.auroc(y, [0.5] * 4) == 0.5
    assert np.isnan(M.auroc([1, 1], [0.1, 0.2]))


def test_metrics_match_sklearn():
    from sklearn.metrics import average_precision_score, roc_auc_score

    rng = np.random.default_rng(0)
    y, r = rng.integers(0, 2, 300), rng.integers(0, 12, 300) / 11  # many ties
    assert M.auroc(y, r) == pytest.approx(roc_auc_score(y, r))
    assert M.average_precision(y, r) == pytest.approx(average_precision_score(y, r))


def test_macro_ignores_topic_shortcut():
    # risk only identifies the subject: pooled looks good, macro is chance
    subjects = np.repeat(["easy", "hard"], 100)
    y = np.r_[np.r_[np.ones(10), np.zeros(90)], np.r_[np.ones(90), np.zeros(10)]].astype(int)
    risk = (subjects == "hard").astype(float)
    assert M.auroc(y, risk) == pytest.approx(0.9)
    assert M.macro_auroc(y, risk, subjects) == 0.5


def test_within_fold_auroc_ignores_fold_offsets():
    y = np.array([1, 0, 1, 0])
    folds = np.array([0, 0, 1, 1])
    risk = np.array([1.0, 0.0, 101.0, 100.0])
    assert M.within_fold_macro_auroc(y, risk, ["s"] * 4, folds) == 1.0


def test_brier_and_ece_boundaries():
    assert M.brier([1], [0.10]) == pytest.approx(0.81)  # wrong answer reported at 90% confidence
    table = M.reliability([1, 0], [1.0, 0.0])
    assert table[9]["count"] == 1 and table[0]["count"] == 1
    assert M.ece([1, 0], [1.0, 0.0]) == 0.0
    assert M.reliability([0], [1 - 0.7])[3]["count"] == 1
    with pytest.raises(ValueError):
        M.ece([1], [1.2])


def test_abstention_with_ties():
    y = np.array([0, 1, 0, 1])
    assert M.accepted_error(y, [0.5] * 4, 0.5) == pytest.approx(0.5)  # all tied: same as random
    assert M.accepted_error(y, [0.1, 0.9, 0.2, 0.8], 0.5) == 0.0
    assert (
        M.accepted_error(y, [0.1, 0.9, 0.2, 0.8], 1.0)
        == M.accepted_error(y, [0.3, 0.3, 0.1, 0.2], 1.0)
        == 0.5
    )
    assert M.accepted_error([0, 1, 1], [0.1, 0.5, 0.5], 2 / 3) == pytest.approx(0.5)


def test_bootstrap_identical_methods_is_exactly_zero():
    rng = np.random.default_rng(1)
    y, r, s = rng.integers(0, 2, 80), rng.random(80), np.repeat(["a", "b"], 40)
    out = M.paired_bootstrap(y, r, r, s, 100, 1729)
    assert out["delta"] == out["lower"] == out["upper"] == 0.0


def test_bootstrap_matches_direct_resampling():
    rng = np.random.default_rng(2)
    y = np.tile([0, 1], 60)
    s = np.repeat(["a", "b", "c"], 40)
    a, b = y + rng.normal(0, 1, 120), y + rng.normal(0, 2, 120)
    fast = M.paired_bootstrap(y, a, b, s, 4000, 1)
    assert fast["delta"] == pytest.approx(M.macro_auroc(y, a, s) - M.macro_auroc(y, b, s))
    slow = []
    for _ in range(1500):
        idx = np.concatenate([
            rng.choice(np.flatnonzero((s == k) & (y == c)), 20) for k in "abc" for c in (0, 1)
        ])  # fmt: skip
        slow.append(M.macro_auroc(y[idx], a[idx], s[idx]) - M.macro_auroc(y[idx], b[idx], s[idx]))
    assert np.allclose(np.percentile(slow, [2.5, 97.5]), [fast["lower"], fast["upper"]], atol=0.02)
