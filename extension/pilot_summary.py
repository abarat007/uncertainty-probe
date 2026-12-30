"""Restate the pilot's published AUROCs with an interval for each method. Reads saved files; changes nothing.

python -m extension.pilot_summary
"""

from __future__ import annotations

import pandas as pd

from uncertainty.metrics import macro_auroc, subject_aurocs

from .common import PILOT, interval, load_heldout, save_table, stratified_bootstrap

ORDER = ["verbal", "weighted", "p_false", "surface", "max_prob", "output_only", "probe", "combined"]


def main() -> None:
    saved = pd.read_csv(PILOT / "metrics.csv")
    saved = saved[(saved.split == "ood_test") & (saved.metric == "macro_auroc")]
    rows, subjects = [], []
    for model, m in load_heldout().groupby("model"):
        y, s, strata = m.y.to_numpy(), m.subject.to_numpy(), (m.subject + "|" + m.y.astype(str)).to_numpy()
        for method in ORDER:
            r = m[method].to_numpy(float)
            rows_used = "valid_report" if method == "verbal" else "all"
            published = saved[
                (saved.model == model) & (saved.method == method) & (saved.subset == rows_used)
            ].estimate.item()
            value = macro_auroc(y, r, s)
            assert abs(value - published) < 1e-12, f"{model} {method} differs from the pilot"
            low, high = interval(
                stratified_bootstrap(strata, lambda i, y=y, r=r, s=s: macro_auroc(y[i], r[i], s[i]))
            )
            rows.append({"model": model, "method": method, "macro_auroc": value, "lower": low, "upper": high,
                         "n": len(m), "errors": int(y.sum()), "accuracy": 1 - y.mean()})  # fmt: skip
            if method in ("probe", "max_prob"):
                for name, v in subject_aurocs(y, r, s).items():
                    e = int(y[s == name].sum())
                    subjects.append({"model": model, "method": method, "subject": name, "auroc": v, "errors": e, "correct": int((s == name).sum()) - e})  # fmt: skip
    save_table("pilot_performance", rows)
    save_table("pilot_by_subject", subjects)
    print(pd.DataFrame(rows).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
