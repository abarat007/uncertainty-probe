"""Experiment 1: does each probe track its own model's errors, or errors the two models share?

python -m extension.exp1_cross_model
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from uncertainty.metrics import auroc, macro_auroc, paired_bootstrap, subject_aurocs

from .common import (
    DRAWS,
    FROM_PUBLISHED,
    METHODS,
    RESULTS,
    ROOT,
    SEED,
    interval,
    load_heldout,
    numeric_question_ids,
    pilot_run,
    save_table,
    stratified_bootstrap,
)

GROUPS = {
    (0, 0): "both_correct",
    (0, 1): "only_smol_wrong",
    (1, 0): "only_qwen_wrong",
    (1, 1): "both_wrong",
}
OTHER = {"qwen": "smol", "smol": "qwen"}
SMALL = 10


def match_models(scored: pd.DataFrame) -> pd.DataFrame:
    """One row per question with both models side by side. Raises if any question does not match exactly."""
    qwen, smol = (scored[scored.model == m].drop(columns="model") for m in ("qwen", "smol"))
    if set(qwen.item_id) != set(smol.item_id):
        raise ValueError("the two models did not answer the same questions")
    both = qwen.merge(smol, on="item_id", suffixes=("_qwen", "_smol"), validate="1:1")
    shared = [c for c in ("subject", "split", "gold", "numeric_choices") if c in qwen]
    for column in shared:
        if (both[f"{column}_qwen"] != both[f"{column}_smol"]).any():
            raise ValueError(f"matched questions disagree on {column}")
        both = both.rename(columns={f"{column}_qwen": column}).drop(columns=f"{column}_smol")
    both["group"] = [GROUPS[k] for k in zip(both.y_qwen, both.y_smol, strict=True)]
    return both


def check_same_text() -> None:
    """Both caches must come from the same question file, with prompts rebuilt from identical text."""
    from uncertainty.cache import load_cache
    from uncertainty.config import read_json, sha256_file

    run = read_json(pilot_run() / "run.json")
    assert sha256_file(ROOT / "data" / "questions.parquet") == run["data_hashes"]["questions.parquet"]
    ids = pd.read_parquet(ROOT / "data" / "split_manifest.parquet").item_id.tolist()
    q, s = (load_cache(pilot_run() / "cache" / m, ids)[0] for m in ("qwen", "smol"))
    for column in ("item_id", "stem_chars", "option_chars"):
        assert (q[column].to_numpy() == s[column].to_numpy()).all(), column


def difference_row(rows: pd.DataFrame, a: tuple, b: tuple, label: dict) -> dict:
    """Macro AUROC of (label, score) pair a minus pair b, resampling questions within subject and group."""
    subjects = rows.subject.to_numpy()
    ya, ra, yb, rb = (rows[c].to_numpy() for c in (*a, *b))
    strata = (rows.subject + "|" + rows.group).to_numpy()

    def statistic(i):
        return macro_auroc(ya[i], ra[i], subjects[i]) - macro_auroc(yb[i], rb[i], subjects[i])

    low, high = interval(stratified_bootstrap(strata, statistic))
    return label | {"estimate": statistic(np.arange(len(rows))), "lower": low, "upper": high, "n": len(rows)}


def main() -> None:
    if not FROM_PUBLISHED:  # the public file has no question text; this was checked when it was made
        check_same_text()
    both = match_models(load_heldout())
    assert len(both) == 1446

    counts = both.groupby("group").size().reindex(GROUPS.values())
    save_table(
        "exp1_groups", [{"group": g, "n": n, "percent": 100 * n / len(both)} for g, n in counts.items()]
    )
    by_subject = both.pivot_table(index="subject", columns="group", aggfunc="size", fill_value=0)
    save_table("exp1_groups_by_subject", by_subject[list(GROUPS.values())].reset_index())

    split = both[both.group.isin(["only_qwen_wrong", "only_smol_wrong"])]
    table, disagreement = [], []
    for model, other in OTHER.items():
        own_y, other_y = f"y_{model}", f"y_{other}"
        for method in METHODS:
            r = f"{method}_{model}"
            base = {"model": model, "method": method}
            row = difference_row(both, (own_y, r), (other_y, r), base)
            table.append(base | {"n": len(both), "subjects": both.subject.nunique(),
                                 "auroc_own_errors": macro_auroc(both[own_y], both[r], both.subject),
                                 "auroc_other_model_errors": macro_auroc(both[other_y], both[r], both.subject),
                                 "difference": row["estimate"], "lower": row["lower"], "upper": row["upper"]})  # fmt: skip

            y, risk, subjects = split[own_y].to_numpy(), split[r].to_numpy(), split.subject.to_numpy()
            strata = (split.subject + "|" + split.group).to_numpy()
            macro = lambda i, y=y, risk=risk, s=subjects: macro_auroc(y[i], risk[i], s[i])  # noqa: E731
            low, high = interval(stratified_bootstrap(strata, macro))
            pooled = lambda i, y=y, risk=risk: auroc(y[i], risk[i])  # noqa: E731
            plow, phigh = interval(stratified_bootstrap(strata, pooled))
            small = [
                s for s, g in split.groupby("subject") if min(g[own_y].sum(), (1 - g[own_y]).sum()) < SMALL
            ]
            enough = ~split.subject.isin(small)
            disagreement.append(base | {"n": len(split), "own_wrong": int(y.sum()), "own_right": int((1 - y).sum()),
                "subjects": len([v for v in subject_aurocs(y, risk, subjects).values() if not np.isnan(v)]),
                "macro_auroc": macro(np.arange(len(split))), "lower": low, "upper": high,
                "pooled_auroc": pooled(np.arange(len(split))), "pooled_lower": plow, "pooled_upper": phigh,
                "small_subjects": len(small), "macro_auroc_without_small": macro_auroc(y[enough], risk[enough], subjects[enough]),
                "mean_risk_own_wrong": risk[y == 1].mean(), "mean_risk_own_right": risk[y == 0].mean()})  # fmt: skip
    save_table("exp1_own_vs_other", table)
    save_table("exp1_disagreement", disagreement)

    contrasts = []
    for model, other in OTHER.items():
        p, m = f"probe_{model}", f"max_prob_{model}"
        own_y, other_y = f"y_{model}", f"y_{other}"
        b = paired_bootstrap(split[own_y], split[p], split[m], split.subject, DRAWS, SEED)
        contrasts.append({"model": model, "contrast": "disagreement_probe_minus_max_prob", "estimate": b["delta"],
                          "lower": b["lower"], "upper": b["upper"], "n": len(split)})  # fmt: skip
        # Is the probe's own-minus-other gap different from that of maximum probability?
        s, strata = both.subject.to_numpy(), (both.subject + "|" + both.group).to_numpy()
        cols = {c: both[c].to_numpy() for c in (p, m, own_y, other_y)}

        def gap(i, c=cols, p=p, m=m, a=own_y, o=other_y, s=s):
            f = lambda y, r: macro_auroc(c[y][i], c[r][i], s[i])  # noqa: E731
            return (f(a, p) - f(o, p)) - (f(a, m) - f(o, m))

        low, high = interval(stratified_bootstrap(strata, gap))
        contrasts.append({"model": model, "contrast": "specificity_gap_probe_minus_max_prob", "estimate": gap(np.arange(len(both))),
                          "lower": low, "upper": high, "n": len(both)})  # fmt: skip
    save_table("exp1_contrasts", contrasts)

    # Added after the results were seen (see Deviations): could question type alone explain them?
    numeric_ids = numeric_question_ids()
    checks = []
    for name, part in (
        ("all", split),
        ("without_numeric", split[~split.item_id.isin(numeric_ids)]),
        ("numeric_only", split[split.item_id.isin(numeric_ids)]),
    ):
        for model in OTHER:
            for method in (*METHODS, "surface"):
                y, r, s = (
                    part[f"y_{model}"].to_numpy(),
                    part[f"{method}_{model}"].to_numpy(),
                    part.subject.to_numpy(),
                )
                f = lambda i, y=y, r=r, s=s: macro_auroc(y[i], r[i], s[i])  # noqa: E731
                low, high = interval(stratified_bootstrap((part.subject + "|" + part.group).to_numpy(), f))
                checks.append({"questions": name, "model": model, "method": method, "n": len(part), "own_wrong": int(y.sum()),
                               "macro_auroc": f(np.arange(len(part))), "lower": low, "upper": high})  # fmt: skip
    save_table("exp1_question_type_check", checks)
    print(pd.DataFrame(checks).round(3).to_string(index=False))
    for name in ("exp1_groups", "exp1_own_vs_other", "exp1_disagreement", "exp1_contrasts"):
        print(f"\n{name}\n", pd.read_csv(RESULTS / f"{name}.csv").round(3).to_string(index=False))


if __name__ == "__main__":
    main()
