"""Two supplementary checks (exploratory): do the probes differ between models, and which answers do scores pick?

python -m extension.exp5_supplementary
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .common import METHODS, load_heldout, save_table
from .exp1_cross_model import SMALL, difference_row, match_models
from .exp3_review_budget import blocks_of, quota, reviewed

BUDGET = 0.20


def compare_models(split: pd.DataFrame, method: str, label: dict) -> dict:
    """AUROC of Qwen's score for Qwen's errors minus that of SmolLM2's for SmolLM2's, on the same resampled questions."""
    row = difference_row(split, ("y_qwen", f"{method}_qwen"), ("y_smol", f"{method}_smol"), label)
    return row | {"subjects": split.subject.nunique()}


def small_subjects(split: pd.DataFrame) -> list[str]:
    """Subjects with fewer than SMALL questions in either disagreement group."""
    counts = split.pivot_table(index="subject", columns="group", aggfunc="size", fill_value=0)
    return sorted(counts.index[counts.min(axis=1) < SMALL])


def overlap(a: np.ndarray, b: np.ndarray, y: np.ndarray) -> dict:
    """Two sets of reviewed rows: how many are shared, and how many errors each part holds."""
    a, b = set(a.tolist()), set(b.tolist())
    parts = {"both": a & b, "only_a": a - b, "only_b": b - a}
    out = {f"n_{k}": len(v) for k, v in parts.items()}
    out |= {f"errors_{k}": int(y[sorted(v)].sum()) for k, v in parts.items()}
    out |= {f"precision_{k}": float(y[sorted(v)].mean()) if v else float("nan") for k, v in parts.items()}
    smaller, union = min(len(a), len(b)), len(a | b)
    return out | {
        "overlap_coefficient": len(a & b) / smaller if smaller else float("nan"),
        "jaccard": len(a & b) / union if union else float("nan"),
    }


def main() -> None:
    heldout = load_heldout()
    both = match_models(heldout)
    split = both[both.group.isin(["only_qwen_wrong", "only_smol_wrong"])].reset_index(drop=True)
    small = small_subjects(split)
    rows = []
    for name, part in (
        ("all", split),
        ("without_small_subjects", split[~split.subject.isin(small)].reset_index(drop=True)),
    ):
        left_out = "" if name == "all" else ";".join(small)
        for method in METHODS:
            rows.append(
                compare_models(part, method, {"questions": name, "method": method})
                | {"excluded_subjects": left_out}
            )
    save_table("exp5_model_comparison", rows)

    table = []
    for model, m in heldout.groupby("model"):
        m = m.sort_values("item_id").reset_index(
            drop=True
        )  # question-ID order breaks ties, as in Experiment 3
        y, blocks = m.y.to_numpy(), blocks_of(m.subject.to_numpy())
        probe, top = (reviewed(m[s].to_numpy(float), blocks, BUDGET) for s in ("probe", "max_prob"))
        found = {
            k.replace("only_a", "probe_only").replace("only_b", "max_prob_only"): v
            for k, v in overlap(probe, top, y).items()
        }
        unrelated = sum(quota(len(b), BUDGET) ** 2 / len(b) for b in blocks)
        table.append({"model": model, "budget": BUDGET, "n_probe": len(probe), "n_max_prob": len(top), **found,
                      "n_both_if_unrelated": unrelated})  # fmt: skip
    save_table("exp5_review_overlap", table)
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    print(pd.DataFrame(table).round(3).T.to_string())


if __name__ == "__main__":
    main()
