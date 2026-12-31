"""Recompute the published analyses from saved predictions and compare them with results/.

python -m extension.reproduce_analysis [--out DIR]
Reads only results/pilot_predictions.csv.gz. No model, GPU, download or local pilot run is needed.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import os
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TABLES = {
    "Pilot AUROCs": ("pilot_performance", "pilot_by_subject"),
    "Pilot differences": ("pilot_contrasts",),
    "Cross-model errors": ("exp1_groups", "exp1_groups_by_subject", "exp1_own_vs_other", "exp1_disagreement", "exp1_contrasts",
                           "exp1_question_type_check"),
    "Numeric subgroups": ("exp2a_groups", "exp2a_within_subject_gaps", "exp2a_counts_by_subject"),
    "Review budgets": ("exp3_review_budget", "exp3_recall_differences"),
    "Supplementary checks": ("exp5_model_comparison", "exp5_review_overlap"),
}  # fmt: skip
NOT_COVERED = """Not covered, because they need more than these predictions:
  - digits to words (results/exp2b_*): needs the models, or the saved runs in artifacts/extension/
  - refits on other training questions (results/exp4_*, results/exp6_*): need the saved activations
  - training error rates, reply quality and the walkthrough: need the pilot run"""


def pilot_differences() -> None:
    """The pilot's paired comparisons, recomputed with the pilot's own bootstrap."""
    import pandas as pd

    from uncertainty.evaluate import CONTRASTS
    from uncertainty.metrics import paired_bootstrap

    from .common import DRAWS, PUBLISHED, SEED, load_heldout, save_table

    pairs = {
        name: (a, "verbal" if b == "verbal_filled" else b) for name, _, a, b, _ in CONTRASTS
    }  # no reply was invalid
    out = pd.read_csv(PUBLISHED / "pilot_contrasts.csv")
    frames = dict(list(load_heldout().groupby("model")))
    for i, r in out.iterrows():
        d, (a, b) = frames[r.model], pairs[r.contrast]
        res = paired_bootstrap(d.y, d[a], d[b], d.subject, DRAWS, SEED)
        out.loc[i, ["delta", "lower", "upper", "n"]] = [res["delta"], res["lower"], res["upper"], len(d)]
    save_table("pilot_contrasts", out)


def run(name: str) -> str:
    """One group of tables. The settings are already in the environment, so the analyses read the public file."""
    from . import (
        exp1_cross_model,
        exp2a_numeric_existing,
        exp3_review_budget,
        exp5_supplementary,
        pilot_summary,
    )

    steps = {"Pilot AUROCs": pilot_summary.method_table, "Pilot differences": pilot_differences, "Cross-model errors": exp1_cross_model.main,
             "Numeric subgroups": exp2a_numeric_existing.main, "Review budgets": exp3_review_budget.main, "Supplementary checks": exp5_supplementary.main}  # fmt: skip
    with contextlib.redirect_stdout(io.StringIO()):
        steps[name]()
    return name


def compare(new: Path, published: Path) -> str | None:
    """None if the two tables agree to the published precision, else what differs."""
    import numpy as np
    import pandas as pd

    a, b = pd.read_csv(new), pd.read_csv(published)
    if list(a.columns) != list(b.columns) or len(a) != len(b):
        return "different columns or number of rows"
    for column in a:
        if pd.api.types.is_numeric_dtype(a[column]) and pd.api.types.is_numeric_dtype(b[column]):
            if not np.allclose(a[column], b[column], rtol=2e-5, atol=1e-9, equal_nan=True):
                return f"values differ in column {column}"
        elif not a[column].fillna("").equals(b[column].fillna("")):
            return f"labels differ in column {column}"
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", type=Path, help="keep the recomputed tables here (default: a temporary folder)"
    )
    out = parser.parse_args().out
    with tempfile.TemporaryDirectory() as tmp:
        folder = (out or Path(tmp)).resolve()
        if folder == ROOT / "results":
            sys.exit("choose another folder: results/ holds the tables being checked")
        os.environ |= {"UNCERTAINTY_SOURCE": "published", "UNCERTAINTY_RESULTS": str(folder)}
        bad = 0
        with ProcessPoolExecutor(max_workers=4) as pool:
            for name in pool.map(run, TABLES):
                for table in TABLES[name]:
                    problem = compare(folder / f"{table}.csv", ROOT / "results" / f"{table}.csv")
                    bad += problem is not None
                    print(
                        f"{'FAIL' if problem else 'ok  '}  {name}: {table}{f' ({problem})' if problem else ''}",
                        flush=True,
                    )
        print(
            f"\n{'Some tables do not match results/.' if bad else 'All recomputed tables match results/.'}\n\n{NOT_COVERED}"
        )
    sys.exit(bool(bad))


if __name__ == "__main__":
    main()
