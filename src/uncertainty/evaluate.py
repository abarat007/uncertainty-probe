"""Score frozen predictions against test labels: metrics, paired contrasts and quality gates."""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import metrics as M
from .fit import score

ALWAYS = ["weighted", "weighted_recal", "max_prob", "margin", "entropy", "p_false", "surface", "output_only", "probe", "output_stack", "combined",
          "prevalence", "max_recal", "p_false_recal"]  # fmt: skip
VERBAL = ["verbal", "verbal_recal"]
PROBABILITIES = {"weighted", "weighted_recal", "prevalence", "verbal", "max_prob", "p_false", "surface", "output_only", "probe", "output_stack",
                 "combined", "max_recal", "p_false_recal", "verbal_recal"}  # fmt: skip

# (name, role, method, comparator, rows)
CONTRASTS = [
    ("probe_vs_weighted", "co_primary", "probe", "weighted", "all"),
    ("probe_vs_verbal", "co_primary", "probe", "verbal", "valid_report"),
    ("weighted_vs_verbal", "secondary", "weighted", "verbal", "valid_report"),
    ("probe_vs_max_prob", "key_secondary", "probe", "max_prob", "all"),
    ("combined_vs_output", "key_secondary", "combined", "output_stack", "all"),
    ("probe_vs_p_false", "secondary", "probe", "p_false", "all"),
    ("probe_vs_output_only", "secondary", "probe", "output_only", "all"),
    ("max_prob_vs_verbal", "secondary", "max_prob", "verbal", "valid_report"),
    ("probe_vs_surface", "control", "probe", "surface", "all"),
    ("probe_vs_verbal_filled", "sensitivity", "probe", "verbal_filled", "all"),
]


def attach_labels(pred: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    """Join gold by ID. Gold is only ever used here and for the training rows."""
    out = pred.merge(labels[["item_id", "gold"]], on="item_id", how="left", validate="m:1")
    if out.gold.isna().any() or len(out) != len(pred):
        raise ValueError("labels missing for some predictions")
    out["y"] = (out.predicted_index != out.gold).astype(int)
    return out


def metric_rows(frame: pd.DataFrame, model: str, split: str, subset: str, cfg: dict) -> list[dict]:
    rows, y, subj = [], frame.y.to_numpy(), frame.subject.to_numpy()
    base = {"model": model, "split": split, "subset": subset}

    def add(scope, method, metric, value, yy):
        rows.append(base | {"scope": scope, "method": method, "metric": metric, "estimate": value, "n": len(yy),
                            "errors": int(yy.sum()), "correct": int(len(yy) - yy.sum())})  # fmt: skip

    for s in ["ALL", *sorted(set(subj))]:
        m = np.full(len(y), True) if s == "ALL" else subj == s
        add(s, "model", "answer_accuracy", 1 - y[m].mean(), y[m])
        add(s, "model", "parse_coverage", frame.verbal_valid[m].mean(), y[m])
    for method in ALWAYS + (VERBAL if subset == "valid_report" else []):
        if method not in frame:
            continue
        r = frame[method].to_numpy(float)
        for s, value in M.subject_aurocs(y, r, subj).items():
            add(s, method, "auroc", value, y[subj == s])
        add("ALL", method, "macro_auroc", M.macro_auroc(y, r, subj), y)
        add("ALL", method, "pooled_auroc", M.auroc(y, r), y)
        add("ALL", method, "average_precision", M.average_precision(y, r), y)
        for c in cfg["evaluate"]["coverages"]:
            add("ALL", method, f"accepted_error@{c}", M.accepted_error(y, r, c), y)
        if method in PROBABILITIES:
            add("ALL", method, "brier", M.brier(y, r), y)
            add("ALL", method, "ece", M.ece(y, r), y)
    return rows


def quality_gates(ood: pd.DataFrame, cfg: dict) -> dict:
    """Is the primary comparison trustworthy? Decided by rule, not by looking at the result."""
    e, valid = cfg["evaluate"], ood[ood.verbal_valid]
    by_subject = ood.groupby("subject").verbal_valid.mean()
    counts = valid.groupby("subject").y.agg(["sum", "size"])
    thin = [s for s in cfg["subjects"]["heldout"]
            if s not in counts.index or min(counts["sum"][s], counts["size"][s] - counts["sum"][s]) < e["min_per_class"]]  # fmt: skip
    coverage_ok = (
        ood.verbal_valid.mean() >= e["overall_parse_gate"] and (by_subject >= e["subject_parse_gate"]).all()
    )
    all_counts = (
        ood.groupby("subject").y.agg(["sum", "size"]).reindex(cfg["subjects"]["heldout"], fill_value=0)
    )
    enough = np.minimum(all_counts["sum"], all_counts["size"] - all_counts["sum"]).min() >= e["min_per_class"]
    shares = valid.verbal.value_counts(normalize=True)
    return {
        "coverage": float(ood.verbal_valid.mean()),
        "lowest_subject_coverage": float(by_subject.min()),
        "coverage_ok": bool(coverage_ok),
        "subjects_below_class_minimum": thin,
        "distinct_reports": int(len(shares)),
        "modal_report_share": float(shares.iloc[0]) if len(shares) else float("nan"),
        "median_number_mass": float(ood.number_mass.median()),
        "literal_collapsed": bool(len(shares) and shares.iloc[0] >= e["collapse_share"]),
        "probe_vs_verbal_ok": bool(coverage_ok and not thin),
        "probe_vs_weighted_ok": bool(enough),
    }


def verdict(lower: float, upper: float, gate_ok: bool, role: str, collapsed: bool = False) -> str:
    if np.isnan(lower):
        return "undefined"
    if role == "co_primary" and not gate_ok:
        return "inconclusive_quality_gate"
    direction = "favours_method" if lower > 0 else "favours_comparator" if upper < 0 else "uncertain"
    if role != "co_primary":
        return f"exploratory_{direction}"
    return f"{direction}_vs_collapsed_report" if collapsed else direction


def contrast_rows(
    frame: pd.DataFrame, model: str, split: str, subset: str, cfg: dict, gates: dict
) -> list[dict]:
    rows = []
    for name, role, a, b, need in CONTRASTS:
        if role == "co_primary" and subset != "all_heldout":
            role = "sensitivity"  # confirmatory only on the full held-out set
        if a not in frame or b not in frame:
            continue
        d = frame[frame.verbal_valid] if need == "valid_report" else frame
        if not np.isfinite(d[[a, b]].to_numpy(float)).all():
            raise ValueError(f"{name}: non-finite scores on compared rows")
        r = M.paired_bootstrap(d.y, d[a], d[b], d.subject, cfg["evaluate"]["bootstrap_draws"], cfg["seed"])
        rows.append({"model": model, "split": split, "subjects": subset, "contrast": name, "role": role,
                     "method": a, "comparator": b, "rows": need, "n": len(d), "errors": int(d.y.sum()),
                     "auroc_method": M.macro_auroc(d.y, d[a], d.subject),
                     "auroc_comparator": M.macro_auroc(d.y, d[b], d.subject),
                     "delta": r["delta"], "lower": r["lower"], "upper": r["upper"], "draws": r["draws"],
                     "n_subjects": len(r["subjects"]), "status": verdict(r["lower"], r["upper"], gates.get(f"{name}_ok", True), role, b == "verbal" and gates["literal_collapsed"])})  # fmt: skip
    return rows


def training_variability(ood: pd.DataFrame, probe_x: np.ndarray, resamples: dict) -> dict:
    """Spread of both co-primary differences when the probe is refit on resampled training data."""
    probe_x, out = np.asarray(probe_x, np.float64), {}
    for comparator, mask in (("weighted", np.full(len(ood), True)), ("verbal", ood.verbal_valid.to_numpy())):
        d, x = ood[mask], probe_x[mask]
        reference = M.macro_auroc(d.y, d[comparator], d.subject)
        deltas = []
        for coef, intercept in zip(resamples["coef"], resamples["intercept"], strict=True):
            flat = {"mean": 0.0, "scale": 1.0, "coef": coef, "intercept": intercept}
            deltas.append(M.macro_auroc(d.y, score(flat, x), d.subject) - reference)
        low, mid, high = np.percentile(deltas, [2.5, 50, 97.5])
        out[f"probe_vs_{comparator}"] = {"refits": len(deltas), "p2.5": low, "median": mid, "p97.5": high}
    return out
