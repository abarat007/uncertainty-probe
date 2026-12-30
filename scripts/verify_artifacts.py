"""Independent consistency check of a finished run. Exits non-zero on the first problem."""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from uncertainty.cli import DATA, active
from uncertainty.config import ROOT, load_config, read_json, sha256_file
from uncertainty.metrics import macro_auroc


def check(ok, message):
    print(("ok    " if ok else "FAIL  ") + message)
    if not ok:
        sys.exit(1)


def verify(run: Path, data: Path, report: Path, fixture_allowed=False):
    info, cfg = read_json(run / "run.json"), read_json(run / "run.json")["config"]
    check(fixture_allowed or not info["fixture"], "run is not a fixture")
    manifest = pd.read_parquet(data / "split_manifest.parquet")
    scored = pd.read_parquet(run / "scored.parquet")
    for model, d in scored.groupby("model"):
        check(
            sorted(d.item_id) == sorted(manifest.item_id),
            f"{model}: every manifest question appears exactly once",
        )
        risks = d.drop(
            columns=["model", "item_id", "subject", "split", "verbal", "verbal_recal"], errors="ignore"
        )
        check(np.isfinite(risks.to_numpy(float)).all(), f"{model}: all nonverbal scores are finite")
        check(d.verbal[d.verbal_valid].between(0, 1).all(), f"{model}: verbal risks lie in [0, 1]")
        check(((d.predicted_index != d.gold) == d.y.astype(bool)).all(), f"{model}: y agrees with gold")
    contrasts = pd.read_csv(run / "contrasts.csv")
    for r in contrasts[contrasts.subjects == "all_heldout"].itertuples():
        d = scored[(scored.model == r.model) & (scored.split == r.split)]
        d = d[d.verbal_valid] if r.rows == "valid_report" else d
        delta = macro_auroc(d.y, d[r.method], d.subject) - macro_auroc(d.y, d[r.comparator], d.subject)
        check(len(d) == r.n and int(d.y.sum()) == r.errors, f"{r.model} {r.contrast}: counts match")
        check(abs(delta - r.delta) < 1e-9, f"{r.model} {r.contrast}: difference reproduces")
        check(
            r.lower <= r.upper and r.draws == cfg["evaluate"]["bootstrap_draws"],
            f"{r.model} {r.contrast}: interval valid",
        )
    fresh = read_json(report / "provenance.json")
    check(
        fresh["run_id"] == run.name and fresh["contrasts_sha256"] == sha256_file(run / "contrasts.csv"),
        "report is current",
    )
    check(len(list((report / "figures").glob("fig*.png"))) == 4, "four figures exist")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs" / "pilot.yaml"))
    verify(active(load_config(parser.parse_args().config)), DATA, ROOT / "report")
