import numpy as np
import pandas as pd
import pytest

from uncertainty import pipeline as L
from uncertainty.config import ROOT, load_config, read_json
from uncertainty.evaluate import CONTRASTS, verdict
from uncertainty.smoke import offline


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    return offline(
        load_config(ROOT / "configs/pilot.yaml"), tmp_path_factory.mktemp("art"), log=lambda *_: None
    )


def test_outputs_are_complete(run):
    info = read_json(run / "run.json")
    assert info["fixture"] is True
    scored = pd.read_parquet(run / "scored.parquet")
    assert not scored.duplicated(["model", "item_id"]).any() and scored.model.nunique() == 2
    c = pd.read_csv(run / "contrasts.csv")
    assert set(c.contrast) == {x[0] for x in CONTRASTS}
    assert (
        len(list((run / "report" / "figures").glob("*.png")))
        == len(list((run / "report" / "figures").glob("*.svg")))
        == 4
    )


def test_contrast_reproduces_from_saved_predictions(run):
    from uncertainty.metrics import macro_auroc

    s = pd.read_parquet(run / "scored.parquet")
    d = s[(s.model == "qwen") & (s.split == "ood_test") & s.verbal_valid]
    c = pd.read_csv(run / "contrasts.csv").query(
        "model=='qwen' and split=='ood_test' and subjects=='all_heldout'"
    )
    row = c.set_index("contrast").loc["probe_vs_verbal"]
    assert row.n == len(d)
    assert row.delta == pytest.approx(
        macro_auroc(d.y, d.probe, d.subject) - macro_auroc(d.y, d.verbal, d.subject)
    )


def test_fitting_never_needs_test_labels(run):
    """Fitting with the test label file missing must give byte-identical parameters and predictions."""
    data, cfg = run.parent / "data", read_json(run / "run.json")["config"]
    before = {p: p.read_bytes() for p in [run / "predictions.parquet", run / "selection.json"]}
    weights = L.load_models(run / "fits" / "qwen.npz")
    hidden = data / "labels_test.parquet"
    moved = hidden.rename(data / "hidden.parquet")
    try:
        L.run_fit(run, data, ["qwen", "smol"], cfg, jobs=1)
    finally:
        moved.rename(hidden)
    assert all(p.read_bytes() == b for p, b in before.items())
    again = L.load_models(run / "fits" / "qwen.npz")
    assert np.array_equal(weights["probe"]["coef"], again["probe"]["coef"])


def test_verdict_rules():
    assert verdict(0.01, 0.1, True, "co_primary") == "favours_method"
    assert verdict(-0.1, -0.01, True, "co_primary") == "favours_comparator"
    assert verdict(-0.1, 0.1, True, "co_primary") == "uncertain"
    assert verdict(0.01, 0.1, False, "co_primary") == "inconclusive_quality_gate"
    assert verdict(0.01, 0.1, True, "secondary") == "exploratory_favours_method"
    assert verdict(0.01, 0.1, True, "co_primary", collapsed=True) == "favours_method_vs_collapsed_report"


def test_collapsed_literal_report_is_flagged(run):
    from uncertainty.evaluate import contrast_rows, quality_gates

    cfg = read_json(run / "run.json")["config"]
    s = pd.read_parquet(run / "scored.parquet")
    d = s[(s.model == "qwen") & (s.split == "ood_test")].assign(
        verbal=0.0, verbal_filled=0.0, verbal_valid=True
    )
    gates = quality_gates(d, cfg) | {"probe_vs_verbal_ok": True, "probe_vs_weighted_ok": True}
    assert gates["literal_collapsed"]
    rows = {r["contrast"]: r for r in contrast_rows(d, "qwen", "ood_test", "all_heldout", cfg, gates)}
    assert rows["probe_vs_verbal"]["auroc_comparator"] == 0.5
    assert rows["probe_vs_verbal"]["status"].endswith("vs_collapsed_report")
    assert "collapsed" not in rows["probe_vs_weighted"]["status"]


def test_verifier_passes_then_catches_tampering(run):
    import importlib.util

    spec = importlib.util.spec_from_file_location("verify", ROOT / "scripts" / "verify_artifacts.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    data, report = run.parent / "data", run / "report"
    module.verify(run, data, report, fixture_allowed=True)
    with pytest.raises(SystemExit):  # fixtures must never pass as results
        module.verify(run, data, report)
    path = run / "contrasts.csv"
    original = path.read_bytes()
    c = pd.read_csv(path)
    c.loc[0, "delta"] += 0.01
    c.to_csv(path, index=False)
    try:
        with pytest.raises(SystemExit):
            module.verify(run, data, report, fixture_allowed=True)
    finally:
        path.write_bytes(original)
