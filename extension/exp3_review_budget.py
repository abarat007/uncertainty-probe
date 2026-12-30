"""Experiment 3: with room to review only some answers, how many errors does each ranking find?

python -m extension.exp3_review_budget
Assumes a reviewer recognises every error they look at. No human data is involved.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .common import RESULTS, interval, load_heldout, save_table, stratified_bootstrap

BUDGETS = (0.05, 0.10, 0.20, 0.30, 0.50)
RANKINGS = ("weighted", "max_prob", "probe", "output_only", "combined")
COMPARISONS = (("probe", "max_prob"), ("probe", "weighted"), ("combined", "output_only"))


def quota(n: int, budget: float) -> int:
    """Answers reviewed out of n, rounded to the nearest whole answer."""
    return int(np.round(budget * n))


def reviewed(risk: np.ndarray, blocks: list[np.ndarray], budget: float) -> np.ndarray:
    """Row numbers of the riskiest answers in each block. Rows must be in question-ID order, which breaks ties."""
    return np.concatenate([b[np.argsort(-risk[b], kind="stable")[: quota(len(b), budget)]] for b in blocks])


def summarise(found: float, n_reviewed: int, errors: int, n: int) -> dict:
    left = n - n_reviewed
    return {
        "reviewed": n_reviewed,
        "errors_found": found,
        "recall": found / errors if errors else float("nan"),
        "precision": found / n_reviewed if n_reviewed else float("nan"),
        "error_rate_unreviewed": (errors - found) / left if left else float("nan"),
    }


def expected_random(y: np.ndarray, blocks: list[np.ndarray], budget: float) -> float:
    """Average errors found by reviewing the same quota at random."""
    return float(sum(quota(len(b), budget) * y[b].mean() for b in blocks))


def blocks_of(labels: np.ndarray) -> list[np.ndarray]:
    return [np.flatnonzero(labels == s) for s in pd.unique(labels)]


def main() -> None:
    table, gaps = [], []
    for model, m in load_heldout().groupby("model"):
        m = m.sort_values("item_id").reset_index(drop=True)
        y, subjects = m.y.to_numpy(), m.subject.to_numpy()
        risks = {r: m[r].to_numpy(float) for r in RANKINGS}
        assert np.isfinite(np.array(list(risks.values()))).all()
        for allocation, blocks in (("within_subject", blocks_of(subjects)), ("global", [np.arange(len(m))])):
            for budget in BUDGETS:
                base = {"model": model, "allocation": allocation, "budget": budget}
                n_reviewed = sum(quota(len(b), budget) for b in blocks)
                random = expected_random(y, blocks, budget)
                table.append(
                    base | {"method": "random"} | summarise(random, n_reviewed, int(y.sum()), len(y))
                )
                for name, risk in risks.items():
                    rows = reviewed(risk, blocks, budget)
                    table.append(
                        base
                        | {"method": name}
                        | summarise(int(y[rows].sum()), len(rows), int(y.sum()), len(y))
                    )

        strata = np.array([f"{s}|{k}" for s, k in zip(subjects, y, strict=True)])

        def recalls(i, y=y, subjects=subjects, risks=risks):
            i = np.sort(i)  # question-ID order, so ties behave as in the point estimate
            blocks, yy = blocks_of(subjects[i]), y[i]
            r = {
                k: [yy[reviewed(v[i], blocks, b)].sum() / yy.sum() for b in BUDGETS] for k, v in risks.items()
            }
            return np.array([np.subtract(r[a], r[c]) for a, c in COMPARISONS]).ravel()

        point, draws = recalls(np.arange(len(y))), stratified_bootstrap(strata, recalls)
        for k, ((a, c), budget) in enumerate((pair, b) for pair in COMPARISONS for b in BUDGETS):
            low, high = interval(draws[:, k])
            gaps.append({"model": model, "budget": budget, "comparison": f"{a}_minus_{c}", "recall_difference": point[k],
                         "lower": low, "upper": high})  # fmt: skip
    save_table("exp3_review_budget", table)
    save_table("exp3_recall_differences", gaps)
    t = pd.read_csv(RESULTS / "exp3_review_budget.csv")
    print(t[(t.budget == 0.2) & (t.allocation == "within_subject")].round(3).to_string(index=False))
    print(
        t[t.allocation == "within_subject"]
        .pivot_table(index=["model", "method"], columns="budget", values="recall")
        .round(3)
    )
    print(
        t[t.allocation == "global"]
        .pivot_table(index=["model", "method"], columns="budget", values="recall")
        .round(3)
    )
    print(pd.DataFrame(gaps).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
