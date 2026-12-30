"""Experiment 2B: paired effect of spelling out the options, with reversed option order as a yardstick.

python -m extension.exp2b_analyse      (after exp2b_run for both models)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .common import (
    MODELS,
    OUT,
    RESULTS,
    interval,
    load_heldout,
    numeric_question_ids,
    save_table,
    stratified_bootstrap,
)

SCORES = {"probe": "probe risk", "probe_log_odds": "probe log-odds", "max_prob": "max-probability risk"}


def paired(runs: pd.DataFrame, version: str) -> pd.DataFrame:
    """One row per question: digits against another version. Raises unless every question has both."""
    a, b = (runs[runs.version == v].set_index("item_id").sort_index() for v in ("digits", version))
    if not a.index.equals(b.index) or not a.index.is_unique:
        raise ValueError("versions do not cover the same questions once each")
    out = pd.DataFrame({f"change_{s}": b[s] - a[s] for s in SCORES})
    out["same_answer"] = a.chosen_value == b.chosen_value  # by content, so reversal is remapped
    out["same_letter"] = (
        a.chosen == b.chosen
    )  # added after results were seen: does the model keep its position?
    out["same_correctness"] = a.wrong == b.wrong
    if (out.same_answer & ~out.same_correctness).any():
        raise ValueError("same option chosen but correctness changed: the answer key was not preserved")
    return out.assign(right_to_wrong=(a.wrong < b.wrong), wrong_to_right=(a.wrong > b.wrong))


def mean_with_interval(values: np.ndarray) -> dict:
    """Mean over questions with a bootstrap interval that resamples questions."""
    v = np.asarray(values, float)
    if not len(v):
        return {"estimate": float("nan"), "lower": float("nan"), "upper": float("nan"), "n": 0}
    low, high = interval(stratified_bootstrap(np.zeros(len(v)), lambda i: v[i].mean()))
    return {"estimate": v.mean(), "lower": low, "upper": high, "n": len(v)}


def pick_examples(change: pd.Series) -> dict[str, str]:
    """Fixed rule: the largest fall, the change closest to the median, and the largest rise. Ties go to the first ID."""
    c = change.sort_index()
    return {"largest_fall": c.idxmin(), "median": (c - c.median()).abs().idxmin(), "largest_rise": c.idxmax()}


def main() -> None:
    gaps = pd.read_csv(RESULTS / "exp2a_within_subject_gaps.csv").set_index(["model", "quantity"])
    rows, levels, examples = [], [], []
    pilot = load_heldout()
    numeric_ids = numeric_question_ids()
    for model in MODELS:
        runs = pd.read_parquet(OUT / f"exp2b_{model}.parquet")
        for v, g in runs.groupby("version"):
            levels.append({"model": model, "version": v, "n": len(g), "error_rate": g.wrong.mean(), "mean_probe_risk": g.probe.mean(),
                           "mean_max_prob_risk": g.max_prob.mean(), "mean_tokens": g.tokens.mean(), "lowest_letter_mass": g.letter_mass.min()})  # fmt: skip
        mine = pilot[pilot.model == model]
        for v, g in (
            ("pilot_numeric", mine[mine.item_id.isin(numeric_ids)]),
            ("pilot_other", mine[~mine.item_id.isin(numeric_ids)]),
        ):
            levels.append({"model": model, "version": v, "n": len(g), "error_rate": g.y.mean(), "mean_probe_risk": g.probe.mean(),
                           "mean_max_prob_risk": g.max_prob.mean()})  # fmt: skip
        changes = {v: paired(runs, v) for v in ("words", "reversed")}
        for version, c in changes.items():
            add = lambda name, values, v=version, m=model: rows.append(  # noqa: E731
                {"model": m, "version": v, "measure": name} | mean_with_interval(values)
            )
            same = c[c.same_answer]
            for s in SCORES:
                add(f"change_{s}", c[f"change_{s}"])
                add(f"change_{s}_same_answer", same[f"change_{s}"])
                add(f"absolute_change_{s}", c[f"change_{s}"].abs())
            add("answer_changed", ~c.same_answer)
            add("letter_kept", c.same_letter)
            add("correctness_changed", ~c.same_correctness)
            add("right_to_wrong", c.right_to_wrong)
            add("wrong_to_right", c.wrong_to_right)
        both = runs.set_index(["version", "item_id"])
        for kind, item in pick_examples(changes["words"].change_probe).items():
            d, t = both.loc[("digits", item)], both.loc[("words", item)]
            examples.append({"model": model, "example": kind, "item_id": item, "chosen_digits": "ABCD"[d.chosen], "chosen_words": "ABCD"[t.chosen],
                             "correct": "ABCD"[d.gold], "probe_risk_digits": d.probe, "probe_risk_words": t.probe,
                             "max_prob_digits": 1 - d.max_prob, "max_prob_words": 1 - t.max_prob})  # fmt: skip
        w, r = changes["words"], changes["reversed"]
        for s in SCORES:
            rows.append({"model": model, "version": "words_vs_reversed", "measure": f"absolute_change_{s}"}
                        | mean_with_interval(w[f"change_{s}"].abs() - r[f"change_{s}"].abs()))  # fmt: skip
        for quantity, measure in (("probe_risk", "probe"), ("probe_log_odds", "probe_log_odds")):
            gap = gaps.loc[(model, quantity), "numeric_minus_other"]
            effect = mean_with_interval(w[f"change_{measure}"])
            rows.append({"model": model, "version": "words", "measure": f"fraction_of_pilot_gap_{quantity}", "estimate": -effect["estimate"] / gap,
                         "lower": -effect["upper"] / gap, "upper": -effect["lower"] / gap, "n": effect["n"]})  # fmt: skip
    save_table("exp2b_changes", rows)
    save_table("exp2b_levels", levels)
    save_table("exp2b_examples", examples)
    print(pd.DataFrame(levels).round(3).to_string(index=False))
    print(pd.DataFrame(rows).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
