"""Restate the pilot's published AUROCs with an interval for each method. Reads saved files; changes nothing.

python -m extension.pilot_summary
"""

from __future__ import annotations

import json

import pandas as pd

from uncertainty.cache import load_cache
from uncertainty.fit import score
from uncertainty.metrics import macro_auroc, subject_aurocs
from uncertainty.pipeline import load_models

from .common import (
    MODELS,
    RESULTS,
    ROOT,
    add_risk_percentiles,
    interval,
    load_heldout,
    numeric_question_ids,
    pilot_run,
    save_json,
    save_table,
    stratified_bootstrap,
)

ORDER = ["verbal", "weighted", "p_false", "surface", "max_prob", "output_only", "probe", "combined"]


def walkthrough(model: str, item: str = "high_school_chemistry/test/37") -> dict:
    """Every saved number for one question, as a worked example. No question text."""
    ids = pd.read_parquet(ROOT / "data" / "split_manifest.parquet").item_id.tolist()
    obs, features = load_cache(pilot_run() / "cache" / model, ids)
    i, probe = ids.index(item), load_models(pilot_run() / "fits" / f"{model}.npz")["probe"]
    row = add_risk_percentiles(load_heldout(), ("probe", "max_prob", "weighted"))
    mine = row[(row.model == model) & (row.subject == item.split("/")[0])]
    row = mine[mine.item_id == item].iloc[0]
    saved = [
        "token_count",
        "predicted_index",
        *(f"logit_{k}" for k in range(4)),
        *(f"prob_{k}" for k in range(4)),
        "weighted_percent",
    ]
    scores = ["probe", "max_prob", "gold", "y", "probe_pct", "max_prob_pct", "weighted_pct"]
    right = mine[mine.y == 0].probe
    return {k: float(obs.iloc[i][k]) for k in saved} | {k: float(row[k]) for k in scores} | {
        "item_id": item, "stated_reply": str(obs.iloc[i].raw_confidence), "probe_layer": probe["layer"],
        "probe_log_odds": float(score(probe, features[probe["layer"]][i][None])[0]), "probe_intercept": probe["intercept"],
        "correct_answers_in_subject": len(right), "correct_answers_ranked_below": int((right < row.probe).sum()),
    }  # fmt: skip


def method_table() -> pd.DataFrame:
    """Each method's macro AUROC with an interval, plus per-subject values for the two headline methods."""
    rows, subjects = [], []
    for model, m in load_heldout().groupby("model"):
        y, s, strata = m.y.to_numpy(), m.subject.to_numpy(), (m.subject + "|" + m.y.astype(str)).to_numpy()
        for method in ORDER:
            r = m[method].to_numpy(float)
            value = macro_auroc(y, r, s)
            low, high = interval(
                stratified_bootstrap(strata, lambda i, y=y, r=r, s=s: macro_auroc(y[i], r[i], s[i]))
            )
            rows.append({"model": model, "method": method, "macro_auroc": value, "lower": low, "upper": high,
                         "n": len(m), "errors": int(y.sum()), "accuracy": 1 - y.mean()})  # fmt: skip
            if method in ("probe", "max_prob"):
                for name, v in subject_aurocs(y, r, s).items():
                    e = int(y[s == name].sum())
                    subjects.append({"model": model, "method": method, "subject": name, "auroc": v, "errors": e, "correct": int((s == name).sum()) - e})  # fmt: skip
    save_table("pilot_by_subject", subjects)
    return save_table("pilot_performance", rows)


def check_against_pilot(table: pd.DataFrame) -> None:
    """The values above must equal the ones the pilot saved when it was evaluated."""
    saved = pd.read_csv(pilot_run() / "metrics.csv")
    saved = saved[(saved.split == "ood_test") & (saved.metric == "macro_auroc")]
    for r in table.itertuples():
        rows_used = "valid_report" if r.method == "verbal" else "all"
        pilot = saved[(saved.model == r.model) & (saved.method == r.method) & (saved.subset == rows_used)]
        assert abs(r.macro_auroc - pilot.estimate.item()) < 1e-12, (
            f"{r.model} {r.method} differs from the pilot"
        )


def probe_selection() -> dict:
    """Chosen block and penalty, the shuffled-label control, and the spread when the probe is refitted."""
    chosen = json.loads((pilot_run() / "selection.json").read_text())
    spread = json.loads((pilot_run() / "gates.json").read_text())["training_variability"]
    return {m: {"blocks_compared": s["layers"], "n_blocks": s["n_blocks"], **s["chosen"]["probe"],
                "shuffled_label_cv_macro_auroc": sum(s["permutation_cv_macro_auroc"]) / len(s["permutation_cv_macro_auroc"]),
                "refits_probe_minus_weighted": spread[m]["probe_vs_weighted"]} for m, s in chosen.items()}  # fmt: skip


def main() -> None:
    table = method_table()
    check_against_pilot(table)

    contrasts = pd.read_csv(pilot_run() / "contrasts.csv")  # copied, not recomputed
    contrasts = contrasts[(contrasts.split == "ood_test") & (contrasts.subjects == "all_heldout")]
    keep = ["model", "contrast", "role", "delta", "lower", "upper", "n", "status"]
    save_table("pilot_contrasts", contrasts[keep])

    # Where the probe's training errors came from: used to interpret Experiment 2.
    train = pd.read_parquet(pilot_run() / "scored.parquet").query("split == 'train'")
    train = train.assign(numeric=train.item_id.isin(numeric_question_ids()))
    parts = []
    for scope in ("subject", "numeric"):
        g = train.groupby(["model", scope]).y.agg(n="size", error_rate="mean").reset_index()
        parts.append(g.rename(columns={scope: "group"}).assign(scope=scope))
    save_table("pilot_training_errors", pd.concat(parts)[["model", "scope", "group", "n", "error_rate"]])
    gates = json.loads((pilot_run() / "gates.json").read_text())["gates"]
    save_json(
        RESULTS / "pilot_reply_quality.json", gates
    )  # reply coverage and how often one number was repeated
    save_json(RESULTS / "pilot_probe_selection.json", probe_selection())
    calibration = pd.read_csv(pilot_run() / "metrics.csv").query(
        "split == 'ood_test' and scope == 'ALL' and subset == 'all' and metric in ['pooled_auroc', 'brier', 'ece']"
    )
    calibration = calibration[
        calibration.method.isin(["weighted", "max_prob", "output_only", "probe", "combined"])
    ]
    save_table("pilot_calibration", calibration[["model", "method", "metric", "estimate", "n"]])
    save_json(RESULTS / "walkthrough.json", {m: walkthrough(m) for m in MODELS})
    print(table.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
