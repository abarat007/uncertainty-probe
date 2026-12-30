"""Metrics written from their definitions, so each can be explained and unit tested.

Convention everywhere: y = 1 means the model answered WRONG, and a higher score means more risk.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import rankdata


def auroc(y: np.ndarray, risk: np.ndarray) -> float:
    """P(random error outranks random correct answer), ties counting one half. NaN if one class is absent."""
    y = np.asarray(y).astype(bool)
    pos, neg = int(y.sum()), int((~y).sum())
    if pos == 0 or neg == 0:
        return float("nan")
    ranks = rankdata(risk)
    return float((ranks[y].sum() - pos * (pos + 1) / 2) / (pos * neg))


def subject_aurocs(y, risk, subjects) -> dict[str, float]:
    y, risk, subjects = map(np.asarray, (y, risk, subjects))
    return {s: auroc(y[subjects == s], risk[subjects == s]) for s in sorted(set(subjects))}


def macro_auroc(y, risk, subjects) -> float:
    """Average of per-subject AUROCs: comparing across topics cannot inflate it."""
    values = [v for v in subject_aurocs(y, risk, subjects).values() if not np.isnan(v)]
    return float(np.mean(values)) if values else float("nan")


def within_fold_macro_auroc(y, risk, subjects, folds) -> float:
    """Macro AUROC of out-of-fold scores, comparing only pairs scored by the same fold's model.

    Different folds have different intercepts, so ranking across folds would mix incomparable scores.
    """
    y, risk, subjects, folds = map(np.asarray, (y, risk, subjects, folds))
    per_subject = []
    for s in np.unique(subjects):
        wins = pairs = 0.0
        for f in np.unique(folds):
            m = (subjects == s) & (folds == f)
            n = y[m].sum() * (1 - y[m]).sum()
            if n:
                wins += auroc(y[m], risk[m]) * n
                pairs += n
        if pairs:
            per_subject.append(wins / pairs)
    return float(np.mean(per_subject)) if per_subject else float("nan")


def average_precision(y, risk) -> float:
    """Area under precision-recall with tied scores handled as one threshold."""
    y, risk = np.asarray(y, float), np.asarray(risk, float)
    if y.sum() == 0:
        return float("nan")
    order = np.argsort(-risk, kind="stable")
    y, risk = y[order], risk[order]
    last = np.r_[np.flatnonzero(np.diff(risk)), len(risk) - 1]
    tp = np.cumsum(y)[last]
    recall, precision = tp / y.sum(), tp / (last + 1)
    return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))


def brier(y, risk) -> float:
    return float(np.mean((np.asarray(risk, float) - np.asarray(y, float)) ** 2))


def reliability(y, risk, bins: int = 10) -> list[dict]:
    """Equal-width bins; risk exactly 1 belongs to the last bin."""
    y, risk = np.asarray(y, float), np.asarray(risk, float)
    if ((risk < 0) | (risk > 1)).any() or not np.isfinite(risk).all():
        raise ValueError("calibration needs finite probabilities in [0, 1]")
    # the tiny nudge keeps values such as 1 - 0.7 in the bin their decimal form belongs to
    which = np.minimum(np.floor(risk * bins + 1e-9).astype(int), bins - 1)
    out = []
    for b in range(bins):
        m = which == b
        out.append({"bin": b, "count": int(m.sum()),
                    "mean_risk": float(risk[m].mean()) if m.any() else float("nan"),
                    "error_rate": float(y[m].mean()) if m.any() else float("nan")})  # fmt: skip
    return out


def ece(y, risk, bins: int = 10) -> float:
    table = reliability(y, risk, bins)
    n = sum(r["count"] for r in table)
    return float(sum(r["count"] / n * abs(r["mean_risk"] - r["error_rate"]) for r in table if r["count"]))


def accepted_error(y, risk, coverage: float) -> float:
    """Error rate after answering only the lowest-risk share. Ties at the cutoff are split fractionally."""
    y, risk = np.asarray(y, float), np.asarray(risk, float)
    budget, errors = coverage * len(y), 0.0
    total = budget
    for value in np.unique(risk):
        m = risk == value
        take = min(1.0, budget / m.sum())
        errors += take * y[m].sum()
        budget -= take * m.sum()
        if budget <= 1e-9:
            break
    return float(errors / total)


def paired_bootstrap(y, risk_a, risk_b, subjects, draws: int, seed: int) -> dict:
    """Percentile interval for macro AUROC(a) - macro AUROC(b).

    Resamples errors and correct answers separately within each subject and applies the same draw to both
    methods. AUROC is a mean over (error, correct) pairs, so each draw is just a reweighting of a fixed table.
    """
    y, a, b, subjects = map(np.asarray, (y, risk_a, risk_b, subjects))
    assert len(y) == len(a) == len(b) == len(subjects)
    rng = np.random.default_rng(seed)
    deltas, points, used = np.zeros(draws), [], []

    def table(s, pos, neg):
        d = s[pos][:, None] - s[neg][None, :]
        return (d > 0) + 0.5 * (d == 0)

    for s in sorted(set(subjects)):
        pos, neg = np.flatnonzero((subjects == s) & (y == 1)), np.flatnonzero((subjects == s) & (y == 0))
        if not len(pos) or not len(neg):
            continue
        diff = table(a, pos, neg) - table(b, pos, neg)
        w_pos = rng.multinomial(len(pos), np.full(len(pos), 1 / len(pos)), size=draws) / len(pos)
        w_neg = rng.multinomial(len(neg), np.full(len(neg), 1 / len(neg)), size=draws) / len(neg)
        deltas += np.einsum("dp,dp->d", w_pos, w_neg @ diff.T)
        points.append(diff.mean())
        used.append(s)
    if not used:
        return {
            "delta": float("nan"),
            "lower": float("nan"),
            "upper": float("nan"),
            "draws": 0,
            "subjects": [],
        }
    lower, upper = np.percentile(deltas / len(used), [2.5, 97.5])
    return {"delta": float(np.mean(points)), "lower": float(lower), "upper": float(upper),
            "draws": draws, "subjects": used}  # fmt: skip
