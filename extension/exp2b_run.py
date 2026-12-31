"""Experiment 2B: run the three versions of each question through the frozen models and frozen probes.

python -m extension.exp2b_run qwen     (then smol)
Nothing is trained. Before the new questions, 20 pilot questions are re-run to confirm the saved scores reproduce.
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from uncertainty.config import read_json
from uncertainty.fit import score, sigmoid
from uncertainty.models import load_adapter
from uncertainty.pipeline import load_models

from .common import CFG, OUT, ROOT, load_heldout, pilot_run, save_json
from .exp2b_items import versions


def measure(adapter, probe: dict, question: str, choices: list[str]) -> dict:
    """One forward pass: chosen option, maximum probability and frozen-probe risk just before the answer."""
    d = adapter.decide(question, choices)
    log_odds = float(score(probe, d["features"][probe["layer"]][None])[0])
    # softmax in float64, exactly as the pilot computed max_prob
    logits = d["logits"].astype(np.float64)
    p = np.exp(logits - logits.max())
    return {
        "chosen": d["predicted_index"],
        "probe_log_odds": log_odds,
        "probe": float(sigmoid(log_odds)),
        "max_prob": float(1 - (p / p.sum()).max()),
        "letter_mass": d["candidate_mass"],
        "tokens": d["token_count"],
    }


def check_against_pilot(adapter, probe: dict, n: int = 20) -> dict:
    saved = load_heldout().query("model == @adapter.name").iloc[:: 1446 // n].head(n)
    text = pd.read_parquet(ROOT / "data" / "questions.parquet").set_index("item_id")
    gaps = {"probe": 0.0, "max_prob": 0.0}
    for r in saved.itertuples():
        now = measure(adapter, probe, text.question[r.item_id], list(text.choices[r.item_id]))
        assert now["chosen"] == r.predicted_index, f"{r.item_id}: answer differs from the pilot"
        for k in gaps:
            gaps[k] = max(gaps[k], abs(now[k] - getattr(r, k)))
    assert max(gaps.values()) < 1e-3, f"pilot scores not reproduced: {gaps}"
    return {"questions": len(saved), "largest_difference": gaps}


def main(name: str) -> None:
    adapter = load_adapter(name, read_json(ROOT / "configs" / "resources.lock.json"), CFG)
    probe = load_models(pilot_run() / "fits" / f"{name}.npz")["probe"]
    check = check_against_pilot(adapter, probe)
    print(name, "pilot check", check, flush=True)
    rows = []
    for item in pd.read_parquet(OUT / "exp2b_items.parquet").itertuples():
        for version, (choices, gold) in versions(list(item.choices), int(item.answer)).items():
            m = measure(adapter, probe, item.question, choices)
            rows.append({"model": name, "item_id": item.item_id, "subject": item.subject, "version": version, "gold": gold,
                         "wrong": int(m["chosen"] != gold), "chosen_value": int(item.choices[3 - m["chosen"] if version == "reversed" else m["chosen"]]), **m})  # fmt: skip
    pd.DataFrame(rows).to_parquet(OUT / f"exp2b_{name}.parquet", index=False)
    save_json(OUT / f"exp2b_{name}_check.json", check)
    print(name, "done", len(rows), "passes")


if __name__ == "__main__":
    main(sys.argv[1])
