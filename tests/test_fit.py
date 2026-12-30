import copy

import numpy as np
import pandas as pd
import pytest

from uncertainty import fit as F
from uncertainty.config import ROOT, load_config


@pytest.fixture(scope="module")
def cfg():
    c = copy.deepcopy(load_config(ROOT / "configs/pilot.yaml"))
    c["fit"] |= {"c_grid": [0.001, 0.1], "folds": 3, "repeats": 1, "permutations": 4, "train_resamples": 3}
    return c


def synthetic(n=240, seed=0):
    """Features carry an error signal that the logits do not."""
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    logits = rng.normal(size=(n, 4)).astype(np.float32)
    p = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)
    obs = pd.DataFrame({
        "model": "m", "item_id": [f"i{k}" for k in range(n)], "subject": np.tile(["a", "b", "c"], n // 3), "split": "train",
        "predicted_index": logits.argmax(1), **{f"logit_{i}": logits[:, i] for i in range(4)},
        **{f"prob_{i}": p[:, i] for i in range(4)}, "candidate_mass": rng.random(n), "p_false": rng.random(n), "weighted_percent": 100 * rng.random(n), "number_mass": 1.0,
        "parsed_percent": rng.choice([80.0, 90.0, np.nan], n), "stem_chars": rng.integers(10, 99, n),
        "option_chars": rng.integers(10, 99, n), "token_count": rng.integers(10, 99, n),
    })  # fmt: skip
    noise = rng.normal(size=(n, 20))
    signal = noise.copy()
    signal[:, 0] += 2.0 * y
    return obs, {1: noise, 3: signal}, y, np.array([f"g{k // 2}" for k in range(n)])


@pytest.fixture(scope="module")
def fitted(cfg):
    obs, feats, y, groups = synthetic()
    return F.fit_detectors(obs, feats, y, groups, cfg, jobs=1)


def test_selects_informative_layer_and_controls_are_null(fitted):
    _, record = fitted
    assert record["chosen"]["probe"]["layer"] == 3
    assert record["chosen"]["probe"]["cv_macro_auroc"] > 0.85
    assert abs(np.mean(record["permutation_cv_macro_auroc"]) - 0.5) < 0.1


def test_combined_beats_output_when_probe_has_extra_signal(cfg, fitted):
    models, record = fitted
    obs, feats, y, _ = synthetic(seed=5)
    p = F.predict(obs, feats, models, record["verbal_train_mean_risk"])
    from uncertainty.metrics import auroc

    assert auroc(y, p.combined) > auroc(y, p.output_stack) + 0.2
    assert p.verbal.isna().equals(~p.verbal_valid) and p.verbal_filled.notna().all()


def test_scaling_uses_only_fitting_rows():
    x = np.arange(20.0)[:, None]
    m = F.fit_logistic(x[:10], np.tile([0, 1], 5), 1.0)
    assert m["mean"][0] == pytest.approx(4.5) and m["scale"][0] == pytest.approx(x[:10].std())


def test_folds_keep_groups_whole():
    _, _, y, groups = synthetic()
    for fold in F.make_folds(y, np.tile(["a", "b", "c"], 80), groups, 3, 2, 0):
        assert pd.DataFrame({"g": groups, "f": fold}).groupby("g").f.nunique().max() == 1


def test_tie_break_prefers_small_c_then_early_layer(cfg, monkeypatch):
    monkeypatch.setattr(F, "_cv_cell", lambda *a: (0.7, True))
    best, _ = F.select({1: None, 3: None}, None, None, [0], cfg["fit"], 1)
    assert (best["layer"], best["c"]) == (1, 0.001)


def test_output_features():
    obs, *_ = synthetic(6)
    out = F.add_output_features(obs)
    p = obs[[f"prob_{i}" for i in range(4)]].to_numpy()
    assert np.allclose(out.max_risk, 1 - p.max(1), atol=1e-6)
    assert ((out.entropy_risk >= 0) & (out.entropy_risk <= 1)).all()


def test_permutation_stays_within_subject():
    y, s = np.array([1, 1, 0, 0, 0, 0]), np.array(["a"] * 3 + ["b"] * 3)
    p = F.permute_within(y, s, np.random.default_rng(0))
    assert p[:3].sum() == 2 and p[3:].sum() == 0
