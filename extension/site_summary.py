"""Write site/research_summary.json: every number on the demo's Research page, taken from the tables in results/.

python -m extension.site_summary
"""

from __future__ import annotations

import json

import pandas as pd

from .common import MODELS, PUBLISHED, ROOT

PATH = ROOT / "site" / "research_summary.json"
METHODS = ("weighted", "max_prob", "output_only", "probe", "combined")


def one(table: pd.DataFrame, **where) -> pd.Series:
    """The single row that matches; an error if there are none or several."""
    for column, value in where.items():
        table = table[table[column] == value]
    if len(table) != 1:
        raise ValueError(f"{len(table)} rows for {where}")
    return table.iloc[0]


def estimate(row: pd.Series, value: str, low: str = "lower", high: str = "upper") -> dict:
    return {"value": float(row[value]), "lower": float(row[low]), "upper": float(row[high])}


def build() -> dict:
    t = {p.stem: pd.read_csv(p) for p in PUBLISHED.glob("*.csv")}
    groups = t["exp1_groups"].set_index("group").n
    counts = json.loads((PUBLISHED / "exp2b_item_counts.json").read_text())
    ablation, review = t["exp4_leave_subject_out"], t["exp3_review_budget"]
    numeric = t["exp2a_groups"][t["exp2a_groups"].questions == "numeric"]
    overlap = t["exp5_review_overlap"].set_index("model")
    return {
        "models": MODELS,
        "sizes": {"heldout_questions": int(groups.sum()), "heldout_subjects": int(t["exp2a_counts_by_subject"].subject.nunique()),
                  "fresh_questions": counts["chosen"], "numeric_questions": int(numeric.n.iloc[0]),
                  "numeric_questions_in_macro_auroc": int(numeric.macro_n.iloc[0])},
        "auroc": {m: {k: estimate(one(t["pilot_performance"], model=m, method=k), "macro_auroc") for k in METHODS} for m in MODELS},
        "cross_model": {
            "groups": {k: int(v) for k, v in groups.items()},
            "disagreement_auroc": {m: {k: estimate(one(t["exp1_disagreement"], model=m, method=k), "macro_auroc")
                                       for k in ("probe", "max_prob")} for m in MODELS},
            "probe_difference": {q: estimate(one(t["exp5_model_comparison"], questions=q, method="probe"), "estimate")
                                 for q in ("all", "without_small_subjects")},
        },
        "ablation": [{"left_out": r.left_out, "auroc": r.macro_auroc, "gap": r.percentile_gap, "lower": r.percentile_gap_lower,
                      "upper": r.percentile_gap_upper} for r in ablation.itertuples()],
        "matched_error_rate": {r.training_set: {"value": r.percentile_gap, "lower": r.lower, "upper": r.upper, "auroc": r.macro_auroc,
                                                "mathematics_questions": r.n_mathematics, "mathematics_error_rate": r.mathematics_error_rate}
                               for r in t["exp6_matched_error_rate"].itertuples() if r.training_set in ("matched", "usual")},
        "review_20": {m: {k: {f: float(one(review, model=m, method=k, allocation="within_subject", budget=0.2)[f])
                              for f in ("reviewed", "errors_found", "recall", "precision")} for k in ("random", *METHODS)} for m in MODELS},
        "review_overlap_20": {m: {k: int(overlap.loc[m, k]) for k in ("n_probe", "n_both", "n_probe_only", "n_max_prob_only", "errors_both",
                                                                      "errors_probe_only", "errors_max_prob_only")} for m in MODELS},
        "digits_to_words": {m: {v: {"risk_change": estimate(one(t["exp2b_changes"], model=m, version=v, measure="change_probe"), "estimate"),
                                    "answer_changed": float(one(t["exp2b_changes"], model=m, version=v, measure="answer_changed").estimate)}
                                for v in ("words", "reversed")} for m in MODELS},
    }  # fmt: skip


def main() -> None:
    PATH.write_text(json.dumps(build(), indent=1) + "\n")
    print(f"wrote {PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
