"""Shared loading and statistics for the extension. Reads the frozen pilot; never writes to it.

Conventions, same as the pilot: y = 1 means the model answered wrongly; a higher score means more risk.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd

from uncertainty.config import ROOT, load_config

sys.path.insert(0, str(ROOT / "scripts"))
from audit_patterns_rules import is_numeric  # noqa: E402

CFG = load_config(ROOT / "configs" / "pilot.yaml")
PILOT = ROOT / "artifacts" / "pilot-2026-12-30-2e24e062"
OUT = ROOT / "artifacts" / "extension"  # per-question outputs: local only, ignored by Git
RESULTS = ROOT / "results"  # aggregate tables: published
SEED, DRAWS = CFG["seed"], 2000
MODELS = {"qwen": "Qwen2.5-1.5B", "smol": "SmolLM2-1.7B"}
METHODS = {"probe": "Activation probe", "max_prob": "Max answer probability"}


def load_heldout() -> pd.DataFrame:
    """Saved predictions, gold answers and error labels for the 1,446 held-out questions, both models."""
    scored = pd.read_parquet(PILOT / "scored.parquet")
    return scored[scored.split == "ood_test"].reset_index(drop=True)


def numeric_question_ids() -> set[str]:
    """Pilot questions that the error audit's rule calls numeric (scripts/audit_patterns_rules.py)."""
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
    RESULTS.mkdir(exist_ok=True)
    table = pd.DataFrame(rows)
    table.to_csv(RESULTS / f"{name}.csv", index=False, float_format="%.6g")
    return table


def save_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=1, sort_keys=True) + "\n")
