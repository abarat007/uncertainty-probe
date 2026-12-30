"""Experiment 2A: numeric against other questions in the pilot's held-out set. Exploratory.

python -m extension.exp2a_numeric_existing
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from uncertainty.metrics import auroc, macro_auroc

from .common import (
    METHODS,
    RESULTS,
    add_risk_percentiles,
    interval,
    load_heldout,
    numeric_question_ids,
    save_table,
    stratified_bootstrap,
)

SMALL = 10


def within_subject_gap(value: np.ndarray, numeric: np.ndarray, subjects: np.ndarray) -> float:
    """Numeric minus other, averaged over subjects with weights equal to their number of numeric questions."""
    gaps, weights = [], []
    for s in np.unique(subjects):
        m = subjects == s
        a, b = value[m & numeric], value[m & ~numeric]
        if len(a) and len(b):
            gaps.append(a.mean() - b.mean())
            weights.append(len(a))
    return float(np.average(gaps, weights=weights)) if gaps else float("nan")


def main() -> None:
    numeric_ids = numeric_question_ids()
    d = add_risk_percentiles(load_heldout())
    d["numeric"] = d.item_id.isin(numeric_ids)

    groups, gaps = [], []
    for model, m in d.groupby("model"):
        for is_num, g in m.groupby("numeric"):
            c = g.groupby("subject").y.agg(["sum", "size"])
            enough = c.index[np.minimum(c["sum"], c["size"] - c["sum"]) >= SMALL]
            big = g[g.subject.isin(enough)]
            strata, wrong = g.subject.to_numpy(), g.y.to_numpy()
            rate = interval(stratified_bootstrap(strata, lambda i, y=wrong: y[i].mean()))
            row = {"model": model, "questions": "numeric" if is_num else "other", "n": len(g), "errors": int(g.y.sum()),
                   "error_rate": g.y.mean(), "error_rate_lower": rate[0], "error_rate_upper": rate[1],
                   "macro_subjects": len(enough), "macro_n": len(big)}  # fmt: skip
            for method in METHODS:
                y, r, pct = g.y.to_numpy(), g[method].to_numpy(), g[f"{method}_pct"].to_numpy()
                by_class = (g.subject + "|" + g.y.astype(str)).to_numpy()
                p = interval(stratified_bootstrap(strata, lambda i, v=pct: v[i].mean()))
                pooled = interval(stratified_bootstrap(by_class, lambda i, y=y, r=r: auroc(y[i], r[i])))
                by, br, bs = big.y.to_numpy(), big[method].to_numpy(), big.subject.to_numpy()
                bc = (big.subject + "|" + big.y.astype(str)).to_numpy()
                macro = interval(
                    stratified_bootstrap(bc, lambda i, y=by, r=br, s=bs: macro_auroc(y[i], r[i], s[i]))
                )
                row |= {f"{method}_mean_percentile": pct.mean(), f"{method}_percentile_lower": p[0], f"{method}_percentile_upper": p[1],
                        f"{method}_pooled_auroc": auroc(y, r), f"{method}_pooled_lower": pooled[0], f"{method}_pooled_upper": pooled[1],
                        f"{method}_macro_auroc": macro_auroc(by, br, bs), f"{method}_macro_lower": macro[0], f"{method}_macro_upper": macro[1]}  # fmt: skip
            groups.append(row)
        num, subj = m.numeric.to_numpy(), m.subject.to_numpy()
        log_odds = np.log(m.probe / (1 - m.probe)).to_numpy()
        for name, v in {"error_rate": m.y.to_numpy(float), "probe_percentile": m.probe_pct.to_numpy(), "max_prob_percentile": m.max_prob_pct.to_numpy(),
                        "probe_risk": m.probe.to_numpy(), "probe_log_odds": log_odds, "max_prob_risk": m.max_prob.to_numpy()}.items():  # fmt: skip
            f = lambda i, v=v, num=num, subj=subj: within_subject_gap(v[i], num[i], subj[i])  # noqa: E731
            low, high = interval(stratified_bootstrap(subj, f))
            gaps.append(
                {
                    "model": model,
                    "quantity": name,
                    "numeric_minus_other": f(np.arange(len(m))),
                    "lower": low,
                    "upper": high,
                }
            )
    save_table("exp2a_groups", groups)
    save_table("exp2a_within_subject_gaps", gaps)
    counts = d[d.model == "qwen"].groupby("subject").numeric.agg(numeric="sum", total="size").reset_index()
    save_table("exp2a_counts_by_subject", counts)
    print(pd.read_csv(RESULTS / "exp2a_groups.csv").round(3).T.to_string())
    print(pd.DataFrame(gaps).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
