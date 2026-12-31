"""Shared loading and statistics for the extension. Reads the frozen pilot; never writes to it.

Conventions, same as the pilot: y = 1 means the model answered wrongly; a higher score means more risk.

Settings, all optional environment variables:
  UNCERTAINTY_RUN      pilot run to read: a path, or a folder name inside artifacts/ (default: artifacts/ACTIVE_RUN)
  UNCERTAINTY_RESULTS  where tables are written (default: results/, reserved for the published run)
  UNCERTAINTY_SOURCE   "published" reads results/pilot_predictions.csv.gz instead of a pilot run
"""

from __future__ import annotations

import json
import os
import sys
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from uncertainty.config import ROOT, config_hash, load_config, read_json, sha256_file

sys.path.insert(0, str(ROOT / "scripts"))
from audit_patterns_rules import is_numeric  # noqa: E402

CFG = load_config(ROOT / "configs" / "pilot.yaml")
PUBLISHED_RUN = "pilot-2026-12-30-2e24e062"  # the run behind results/ and every number in the documents
PUBLISHED = ROOT / "results"
RESULTS = Path(os.environ.get("UNCERTAINTY_RESULTS", PUBLISHED)).resolve()  # aggregate tables
# Per-question outputs: local only, ignored by Git.
OUT = ROOT / "artifacts" / "extension" if RESULTS == PUBLISHED else RESULTS / "per_question"
PREDICTIONS = PUBLISHED / "pilot_predictions.csv.gz"
FROM_PUBLISHED = os.environ.get("UNCERTAINTY_SOURCE") == "published"
RUN_FILES = ("scored.parquet", "metrics.csv", "contrasts.csv", "gates.json", "selection.json", "fits/qwen.npz", "fits/smol.npz",
             "cache/qwen/model.json", "cache/smol/model.json")  # fmt: skip
SEED, DRAWS = CFG["seed"], 2000
MODELS = {"qwen": "Qwen2.5-1.5B", "smol": "SmolLM2-1.7B"}
METHODS = {"probe": "Activation probe", "max_prob": "Max answer probability"}


class RunError(RuntimeError):
    """The pilot run is missing, incomplete or does not match this repository's settings."""


def validate_run(run: Path, data: Path = ROOT / "data") -> Path:
    """Refuse a run whose files, models, configuration or question split differ from what the analyses expect."""
    if not (run / "run.json").is_file():
        raise RunError(
            f"no pilot run at {run}. Set UNCERTAINTY_RUN, create a run (README, option B), "
            "or use saved predictions: python -m extension.reproduce_analysis"
        )
    missing = [f for f in RUN_FILES if not (run / f).is_file()]
    if missing:
        raise RunError(f"{run.name} is incomplete; missing {', '.join(missing)}")
    info = read_json(run / "run.json")
    if info["fixture"]:
        raise RunError(f"{run.name} is an offline test run with fabricated data, not a result")
    if set(info["config"]["models"]) != set(MODELS):
        raise RunError(f"{run.name} covers models {sorted(info['config']['models'])}, not {sorted(MODELS)}")
    if info["config_hash"] != config_hash(CFG):
        raise RunError(f"{run.name} used a different configuration from configs/pilot.yaml")
    for name, digest in info["data_hashes"].items():
        if not (data / name).is_file():
            raise RunError(f"data/{name} is missing; run `uv run uncertainty prepare`")
        if sha256_file(data / name) != digest:
            raise RunError(f"data/{name} is not the file {run.name} was made from")
    return run


@lru_cache
def pilot_run() -> Path:
    """The pilot run to read: UNCERTAINTY_RUN if set, else artifacts/ACTIVE_RUN. Never guessed."""
    chosen, active = os.environ.get("UNCERTAINTY_RUN"), ROOT / "artifacts" / "ACTIVE_RUN"
    if not chosen and not active.is_file():
        raise RunError(
            "no pilot run found. Set UNCERTAINTY_RUN, create a run (README, option B), "
            "or use saved predictions: python -m extension.reproduce_analysis"
        )
    name = Path(chosen or active.read_text().strip())
    run = validate_run((name if name.is_dir() else ROOT / "artifacts" / name).resolve())
    if run.name != PUBLISHED_RUN and RESULTS == PUBLISHED:
        raise RunError(
            f"results/ holds the published run {PUBLISHED_RUN}. Set UNCERTAINTY_RESULTS to a new folder for {run.name}"
        )
    return run


# Published column -> name used in the code.
COLUMNS = {
    "question_id": "item_id", "subject": "subject", "model": "model", "chosen_index": "predicted_index", "wrong": "y",
    "numeric_choices": "numeric_choices", "probe_risk": "probe", "max_prob_risk": "max_prob", "weighted_confidence_risk": "weighted",
    "literal_confidence_risk": "verbal", "p_false": "p_false", "surface_risk": "surface", "output_only_risk": "output_only",
    "combined_risk": "combined", "output_stack_risk": "output_stack",
}  # fmt: skip


def load_published() -> pd.DataFrame:
    frame = pd.read_csv(PREDICTIONS, float_precision="round_trip").rename(columns=COLUMNS)
    if len(frame) != 2892 or frame.isna().any().any() or set(frame.model) != set(MODELS):
        raise RunError(f"{PREDICTIONS.name} is damaged or incomplete")
    return frame


def load_heldout() -> pd.DataFrame:
    """Saved predictions and error labels for the 1,446 held-out questions, both models."""
    if FROM_PUBLISHED:
        return load_published()
    scored = pd.read_parquet(pilot_run() / "scored.parquet")
    return scored[scored.split == "ood_test"].reset_index(drop=True)


def numeric_question_ids() -> set[str]:
    """Pilot questions that the error audit's rule calls numeric (scripts/audit_patterns_rules.py)."""
    if FROM_PUBLISHED:
        frame = load_published()
        return set(frame.item_id[frame.numeric_choices == 1])
    questions = pd.read_parquet(ROOT / "data" / "questions.parquet")
    return set(questions.item_id[[is_numeric(c) for c in questions.choices]])


def add_risk_percentiles(frame: pd.DataFrame, methods=("probe", "max_prob")) -> pd.DataFrame:
    """Rank within model and subject, scaled to (0, 1]; 1 is the riskiest question in the subject."""
    out = frame.copy()
    for m in methods:
        out[f"{m}_pct"] = out.groupby(["model", "subject"])[m].rank(pct=True)
    return out


def stratified_bootstrap(
    strata: np.ndarray, statistic: Callable[[np.ndarray], np.ndarray], draws: int = DRAWS, seed: int = SEED
) -> np.ndarray:
    """Resample row numbers with replacement inside each stratum; return `statistic(rows)` for every draw."""
    rng = np.random.default_rng(seed)
    members = [np.flatnonzero(strata == s) for s in pd.unique(strata)]
    return np.array(
        [statistic(np.concatenate([rng.choice(m, len(m)) for m in members])) for _ in range(draws)]
    )


def interval(draws: np.ndarray) -> tuple[float, float]:
    """Percentile 95% interval, ignoring draws where the statistic was undefined."""
    if np.isnan(draws).all():
        return float("nan"), float("nan")
    low, high = np.nanpercentile(draws, [2.5, 97.5])
    return float(low), float(high)


def save_table(name: str, rows: list[dict] | pd.DataFrame) -> pd.DataFrame:
    RESULTS.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(rows)
    table.to_csv(RESULTS / f"{name}.csv", index=False, float_format="%.6g")
    return table


def save_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=1, sort_keys=True) + "\n")
