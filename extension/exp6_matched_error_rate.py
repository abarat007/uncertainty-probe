"""Second follow-up: is it the error rate of mathematics, or its content, that makes Qwen's probe rank numeric questions as risky?

python -m extension.exp6_matched_error_rate
Keeps 81 mathematics questions in training, either with the error rate of the other subjects or with the usual one. Settings stay frozen.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from uncertainty.cache import load_cache
from uncertainty.fit import fit_logistic, score, sigmoid
from uncertainty.metrics import macro_auroc
from uncertainty.pipeline import load_models

from .common import (
    CFG,
    RESULTS,
    ROOT,
    SEED,
    interval,
    numeric_question_ids,
    pilot_run,
    save_table,
    stratified_bootstrap,
)
from .exp2a_numeric_existing import within_subject_gap
from .exp4_leave_subject_out import MATHS, percentile_within

REPEATS = 100
MIXES = {"matched": (56, 25), "usual": (27, 54)}  # mathematics questions kept: (right, wrong)


def choose(y: np.ndarray, maths: np.ndarray, right: int, wrong: int, rng: np.random.Generator) -> np.ndarray:
    """Training rows: every question from the other subjects, plus this many right and wrong mathematics answers."""
    parts = [np.flatnonzero(~maths)]
    for label, n in ((0, right), (1, wrong)):
        parts.append(rng.choice(np.flatnonzero(maths & (y == label)), n, replace=False))
    return np.sort(np.concatenate(parts))


def reading(total_low: float, d: float, d_low: float, share: float) -> str:
    """The rule fixed in EXTENSION_PROTOCOL.md before training."""
    if total_low <= 0:
        return "inconclusive"
    if d <= 0 or d_low <= 0 or share <= 1 / 3:
        return "not mainly the error rate"
    return "mainly the error rate" if share >= 2 / 3 else "both"


def main(model: str = "qwen") -> None:
    ids = pd.read_parquet(ROOT / "data" / "split_manifest.parquet").item_id.tolist()
    _, features = load_cache(pilot_run() / "cache" / model, ids)
    saved = load_models(pilot_run() / "fits" / f"{model}.npz")["probe"]
    x = features[saved["layer"]]
    scored = pd.read_parquet(pilot_run() / "scored.parquet").query("model == @model").set_index("item_id")
    train, test = scored[scored.split == "train"], scored[scored.split == "ood_test"]
    row = {item: i for i, item in enumerate(ids)}
    x_train, x_test = x[[row[i] for i in train.index]], x[[row[i] for i in test.index]]
    y_train, maths = train.y.to_numpy(), train.subject.to_numpy() == MATHS
    y, subject = test.y.to_numpy(), test.subject.to_numpy()
    numeric, train_numeric = (f.index.isin(numeric_question_ids()) for f in (test, train))

    rng = np.random.default_rng(SEED)
    sets = {"all": [np.arange(len(y_train))], "no_mathematics": [np.flatnonzero(~maths)]}
    for name, (right, wrong) in MIXES.items():
        sets[name] = [choose(y_train, maths, right, wrong, rng) for _ in range(REPEATS)]

    def refit(rows):
        probe = fit_logistic(x_train[rows], y_train[rows], saved["c"], CFG["fit"]["max_iter"])
        assert probe["converged"]
        return sigmoid(score(probe, x_test))

    risks = {
        name: np.array(Parallel(n_jobs=4)(delayed(refit)(rows) for rows in group))
        for name, group in sets.items()
    }
    ranks = {name: np.array([percentile_within(r, subject) for r in group]) for name, group in risks.items()}
    mean = {name: group.mean(0) for name, group in ranks.items()}

    def gap(values, i):
        return within_subject_gap(values[i], numeric[i], subject[i])

    everything = np.arange(len(y))
    earlier = pd.read_csv(RESULTS / "exp4_leave_subject_out.csv").set_index("left_out").percentile_gap
    for name, old in (("all", "none"), ("no_mathematics", MATHS)):
        assert abs(gap(mean[name], everything) - earlier[old]) < 1e-5, (
            f"{name} does not reproduce the earlier result"
        )

    names = list(sets)
    draws = stratified_bootstrap(subject, lambda i: np.array([gap(mean[n], i) for n in names]))
    at = dict(zip(names, draws.T, strict=True))
    table = []
    for name in names:
        each = np.array([gap(r, everything) for r in ranks[name]])
        aurocs = [macro_auroc(y, r, subject) for r in risks[name]]
        rows = np.concatenate(sets[name])
        lower, upper = interval(at[name])
        table.append({"training_set": name, "refits": len(sets[name]), "n_train": len(sets[name][0]), "n_mathematics": int(maths[sets[name][0]].sum()),
                      "train_error_rate": y_train[rows].mean(),
                      "mathematics_error_rate": y_train[rows][maths[rows]].mean() if maths[rows].any() else float("nan"),
                      "numeric_train_questions": train_numeric[rows].sum() / len(sets[name]),
                      "numeric_train_error_rate": y_train[rows][train_numeric[rows]].mean(),
                      "percentile_gap": gap(mean[name], everything), "lower": lower, "upper": upper,
                      "refit_low": np.percentile(each, 2.5), "refit_high": np.percentile(each, 97.5),
                      "macro_auroc": np.mean(aurocs), "macro_auroc_low": np.percentile(aurocs, 2.5), "macro_auroc_high": np.percentile(aurocs, 97.5)})  # fmt: skip
    table = save_table("exp6_matched_error_rate", table)

    point = table.set_index("training_set").percentile_gap
    d, total = at["usual"] - at["matched"], at["usual"] - at["no_mathematics"]
    estimates = {"error_rate_effect": (point.usual - point.matched, d), "mathematics_effect": (point.usual - point.no_mathematics, total),
                 "remaining_effect": (point.matched - point.no_mathematics, total - d)}  # fmt: skip
    share = estimates["error_rate_effect"][0] / estimates["mathematics_effect"][0]
    estimates["share_from_error_rate"] = (share, d / total)
    effects = save_table(
        "exp6_effects",
        [
            {"effect": k, "estimate": v, "lower": interval(b)[0], "upper": interval(b)[1]}
            for k, (v, b) in estimates.items()
        ],
    )
    print(table.round(3).T.to_string(), effects.round(3).to_string(), sep="\n")
    e = effects.set_index("effect")
    print(
        "reading:",
        reading(e.lower.mathematics_effect, e.estimate.error_rate_effect, e.lower.error_rate_effect, share),
    )


if __name__ == "__main__":
    main()
