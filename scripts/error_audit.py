"""Error audit (post hoc, descriptive): cases picked by a fixed rule, plus counts over the whole held-out test.

Rule, from the spec: up to five wrong answers given with stated confidence >= 90, and up to five correct answers,
both ordered by probe risk minus stated (literal) risk, largest first, ties broken by item ID.
"Flagged" in the counts means the riskiest 20% of questions within each subject.
Writes IDs and scores only. `--show` prints the question text locally; never commit that output.
"""

import argparse
import json

import pandas as pd

from uncertainty.cli import DATA, active
from uncertainty.config import ROOT, load_config

FLAG, HIGH = 0.20, 0.90
ap = argparse.ArgumentParser()
ap.add_argument("--show", action="store_true")
show = ap.parse_args().show

d = pd.read_parquet(active(load_config(ROOT / "configs" / "pilot.yaml")) / "scored.parquet")
d = d[d.split == "ood_test"].copy()
d["discrepancy"] = d.probe - d.verbal
by = d.groupby(["model", "subject"])
for s in ("probe", "max_prob", "weighted"):
    d[f"{s}_pct"] = by[s].rank(pct=True)
    # exact within-subject budget; ties broken by item ID
    rank = (
        d.sort_values([s, "item_id"], ascending=[False, True])
        .groupby(["model", "subject"])
        .cumcount()
        .reindex(d.index)
    )
    d[f"{s}_flag"] = rank < (FLAG * by.y.transform("size")).round()

cases, summary = [], {}
for model, m in d.groupby("model"):
    order = m.sort_values(["discrepancy", "item_id"], ascending=[False, True])
    cases.append(
        order[(order.y == 1) & (order.verbal <= 1 - HIGH + 1e-9)].head(5).assign(kind="confident_error")
    )
    cases.append(order[order.y == 0].head(5).assign(kind="flagged_correct"))
    n, err, letters = len(m), m[m.y == 1], range(4)
    p, q = m.probe_flag, m.max_prob_flag
    summary[model] = {
        "n": n,
        "errors": len(err),
        "errors_with_stated_confidence_90_plus": int((err.verbal <= 1 - HIGH + 1e-9).sum()),
        "errors_with_max_probability_90_plus": int((err.max_prob <= 0.1).sum()),
        "answers_with_max_probability_90_plus": int((m.max_prob <= 0.1).sum()),
        "share_chosen_ABCD": [round((m.predicted_index == k).mean(), 3) for k in letters],
        "share_gold_ABCD": [round((m.gold == k).mean(), 3) for k in letters],
        "error_rate_when_chosen_ABCD": [round(m.y[m.predicted_index == k].mean(), 3) for k in letters],
        "probe_flag_rate_when_chosen_ABCD": [round(p[m.predicted_index == k].mean(), 3) for k in letters],
        "spearman_probe_vs_max_prob_mean_over_subjects": round(
            m.groupby("subject")[["probe", "max_prob"]].apply(lambda g: g.corr("spearman").iloc[0, 1]).mean(), 3
        ),
        "flagged": {
            name: {"n": int(f.sum()), "wrong": int(m.y[f].sum()), "error_rate": round(m.y[f].mean(), 3)}
            for name, f in {
                "both": p & q, "probe_only": p & ~q, "max_prob_only": q & ~p, "neither": ~p & ~q,
                "probe_total": p, "max_prob_total": q, "weighted_total": m.weighted_flag,
            }.items()
        },
    }  # fmt: skip
cases = pd.concat(cases)
cols = ["model", "kind", "item_id", "subject", "predicted_index", "gold", "verbal", "weighted", "max_prob", "probe",
        "discrepancy", "probe_pct", "max_prob_pct", "weighted_pct", "probe_flag", "max_prob_flag"]  # fmt: skip
cases[cols].round(4).to_csv(ROOT / "report" / "error_audit_cases.csv", index=False)
(ROOT / "report" / "error_audit_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
print(json.dumps(summary, indent=1))
if show:
    text = pd.read_parquet(DATA / "questions.parquet").set_index("item_id")
    for r in cases.itertuples():
        print(f"\n## {r.model} {r.kind} {r.item_id} chose {'ABCD'[r.predicted_index]} gold {'ABCD'[r.gold]} "
              f"probe {r.probe:.2f} (pct {r.probe_pct:.2f}) maxp-risk {r.max_prob:.2f} (pct {r.max_prob_pct:.2f}) "
              f"stated-risk {r.verbal:.2f} weighted pct {r.weighted_pct:.2f}")  # fmt: skip
        print(text.question[r.item_id])
        for letter, c in zip("ABCD", text.choices[r.item_id], strict=True):
            print(f"  {letter}. {c}")
