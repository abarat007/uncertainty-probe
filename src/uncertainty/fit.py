"""Error detectors. This module only ever receives training labels."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold

from .metrics import within_fold_macro_auroc


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -500, 500)))


def fit_logistic(x: np.ndarray, y: np.ndarray, c: float, max_iter: int = 3000) -> dict:
    """L2 logistic regression on features standardised with these rows only."""
    x = np.asarray(x, np.float64)
    mean, scale = x.mean(0), x.std(0)
    scale = np.where(scale > 1e-12, scale, 1.0)
    clf = LogisticRegression(C=c, solver="lbfgs", max_iter=max_iter)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        clf.fit((x - mean) / scale, y)
    converged = not any(issubclass(w.category, ConvergenceWarning) for w in caught)
    return {"mean": mean, "scale": scale, "coef": clf.coef_[0], "intercept": float(clf.intercept_[0]),
            "c": c, "converged": converged}  # fmt: skip


def score(model: dict, x: np.ndarray) -> np.ndarray:
    """Decision score (log-odds of an error)."""
    return (np.asarray(x, np.float64) - model["mean"]) / model["scale"] @ model["coef"] + model["intercept"]


LETTER = ["chose_A", "chose_B", "chose_C", "chose_D"]
OUTPUT = ["prob_0", "prob_1", "prob_2", "prob_3", "centred_logit_0", "centred_logit_1", "centred_logit_2",
          "centred_logit_3", "logit_margin", "max_risk", "margin_risk", "entropy_risk", "candidate_mass",
          *LETTER]  # fmt: skip
SURFACE = ["stem_chars", "option_chars", "token_count", *LETTER]


def add_output_features(obs: pd.DataFrame) -> pd.DataFrame:
    """Quantities available from the answer logits alone."""
    out = obs.copy()
    logits = obs[[f"logit_{i}" for i in range(4)]].to_numpy(np.float64)
    p = np.exp(logits - logits.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    ranked, top = np.sort(p, 1), np.sort(logits, 1)
    out["max_risk"] = 1 - ranked[:, -1]
    out["margin_risk"] = 1 - (ranked[:, -1] - ranked[:, -2])
    out["entropy_risk"] = -np.where(p > 0, p * np.log(np.where(p > 0, p, 1)), 0).sum(1) / np.log(4)
    out["logit_margin"] = top[:, -1] - top[:, -2]
    for i in range(4):
        out[f"centred_logit_{i}"] = logits[:, i] - logits.mean(1)
        out[LETTER[i]] = (obs.predicted_index == i).astype(float)
    out["verbal_risk"] = 1 - obs.parsed_percent / 100
    out["weighted_risk"] = 1 - obs.weighted_percent / 100
    return out


def make_folds(y, subjects, groups, folds: int, repeats: int, seed: int) -> list[np.ndarray]:
    """Fold numbers balanced by subject and error, keeping each passage group intact."""
    strata = pd.factorize(pd.Series(subjects).astype(str) + "|" + pd.Series(y).astype(str))[0]
    out = []
    for r in range(repeats):
        fold = np.empty(len(y), int)
        splitter = StratifiedGroupKFold(folds, shuffle=True, random_state=seed + r)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)  # rare strata can be smaller than the fold count
            for k, (_, held) in enumerate(splitter.split(np.zeros(len(y)), strata, groups)):
                fold[held] = k
        out.append(fold)
    return out


def out_of_fold(x, y, fold, c, max_iter, y_fit=None) -> tuple[np.ndarray, bool]:
    """Score each row with a model that never saw its fold. `y_fit` allows permuted training labels."""
    y_fit = y if y_fit is None else y_fit
    scores, ok = np.empty(len(y)), True
    for k in np.unique(fold):
        model = fit_logistic(x[fold != k], y_fit[fold != k], c, max_iter)
        scores[fold == k] = score(model, x[fold == k])
        ok &= model["converged"]
    return scores, ok


def _cv_cell(x, y, subjects, fold, c, max_iter):
    scores, ok = out_of_fold(x, y, fold, c, max_iter)
    return within_fold_macro_auroc(y, scores, subjects, fold), ok


def select(candidates: dict, y, subjects, folds, cfg: dict, jobs: int) -> tuple[dict, list[dict]]:
    """Choose (layer, C) by repeated grouped CV. Near-ties go to smaller C, then the earlier layer."""
    keys = [(layer, c) for layer in candidates for c in cfg["c_grid"]]
    cells = Parallel(n_jobs=jobs)(
        delayed(_cv_cell)(candidates[layer], y, subjects, fold, c, cfg["max_iter"])
        for layer, c in keys
        for fold in folds
    )
    grid = []
    for i, (layer, c) in enumerate(keys):
        mine = cells[i * len(folds) : (i + 1) * len(folds)]
        values = [v for v, _ in mine]
        grid.append({"layer": layer, "c": c, "cv_macro_auroc": float(np.mean(values)),
                     "per_repeat": values, "converged": all(ok for _, ok in mine)})  # fmt: skip
    best = max(g["cv_macro_auroc"] for g in grid)
    tied = [g for g in grid if g["cv_macro_auroc"] >= best - cfg["tie_tolerance"]]
    return min(tied, key=lambda g: (g["c"], g["layer"] if g["layer"] is not None else -1)), grid


def permute_within(y, subjects, rng) -> np.ndarray:
    out = np.asarray(y).copy()
    for s in np.unique(subjects):
        m = np.flatnonzero(np.asarray(subjects) == s)
        out[m] = out[rng.permutation(m)]
    return out


def fit_detectors(obs: pd.DataFrame, feats: dict[int, np.ndarray], y: np.ndarray, groups, cfg: dict, jobs=4):
    """Fit everything on the training rows. Returns (models, selection record)."""
    f, seed = cfg["fit"], cfg["seed"]
    obs = add_output_features(obs)
    subjects = obs.subject.to_numpy()
    folds = make_folds(y, subjects, groups, f["folds"], f["repeats"], seed)
    fit = lambda x, c: fit_logistic(x, y, c, f["max_iter"])  # noqa: E731
    models: dict[str, dict] = {"prevalence": {"rate": float(np.mean(y))}}
    record: dict = {"n_train": len(y), "train_errors": int(np.sum(y)), "grids": {}, "chosen": {}}

    inputs = {
        "surface": {None: obs[SURFACE].to_numpy(np.float64)},
        "output_only": {None: obs[OUTPUT].to_numpy(np.float64)},
        "probe": feats,
    }
    for name, candidates in inputs.items():
        best, grid = select(candidates, y, subjects, folds, f, jobs)
        models[name] = fit(candidates[best["layer"]], best["c"]) | {"layer": best["layer"]}
        record["grids"][name] = grid
        edge = best["c"] in (min(f["c_grid"]), max(f["c_grid"]))
        record["chosen"][name] = {k: best[k] for k in ("layer", "c", "cv_macro_auroc")} | {
            "c_at_grid_edge": edge
        }

    # Stacking: does the probe add anything to the output features? Both stacks use identical folds.
    probe_x, output_x = feats[models["probe"]["layer"]], inputs["output_only"][None]
    p_oof, _ = out_of_fold(probe_x, y, folds[0], models["probe"]["c"], f["max_iter"])
    o_oof, _ = out_of_fold(output_x, y, folds[0], models["output_only"]["c"], f["max_iter"])
    record["stacking_ok"] = bool(min(y.sum(), len(y) - y.sum()) >= 5 * f["folds"])
    if record["stacking_ok"]:
        models["stack_both"] = fit(np.c_[o_oof, p_oof], 1.0)
        models["stack_output"] = fit(o_oof[:, None], 1.0)

    # One-variable recalibrations, so calibration is compared fairly with the supervised methods.
    valid = obs.verbal_risk.notna().to_numpy()
    record["verbal_train_coverage"] = float(valid.mean())
    record["verbal_train_mean_risk"] = float(obs.verbal_risk.mean()) if valid.any() else 0.5
    for name, column, mask in (("verbal_recal", "verbal_risk", valid), ("weighted_recal", "weighted_risk", np.full(len(y), True)), ("max_recal", "max_risk", np.full(len(y), True)),
                               ("p_false_recal", "p_false", np.full(len(y), True))):  # fmt: skip
        if len(np.unique(y[mask])) == 2:
            models[name] = fit_logistic(obs.loc[mask, [column]].to_numpy(), y[mask], 1.0)
            record[f"{name}_reversed"] = bool(models[name]["coef"][0] < 0)

    # Controls, at the probe's chosen settings.
    rng = np.random.default_rng(seed)
    shuffled = [permute_within(y, subjects, rng) for _ in range(f["permutations"])]

    def permuted(y_perm):
        scores, _ = out_of_fold(probe_x, y, folds[0], models["probe"]["c"], f["max_iter"], y_fit=y_perm)
        return within_fold_macro_auroc(y, scores, subjects, folds[0])

    record["permutation_cv_macro_auroc"] = Parallel(n_jobs=jobs)(delayed(permuted)(p) for p in shuffled)

    unique = np.unique(groups)
    rows_of = {g: np.flatnonzero(np.asarray(groups) == g) for g in unique}

    def resample(s):
        pick = np.random.default_rng([seed, s]).choice(unique, len(unique))
        idx = np.concatenate([rows_of[g] for g in pick])
        m = fit_logistic(probe_x[idx], y[idx], models["probe"]["c"], f["max_iter"])
        raw = m["coef"] / m["scale"]
        return raw, m["intercept"] - float(raw @ m["mean"])

    boots = Parallel(n_jobs=jobs)(delayed(resample)(s) for s in range(f["train_resamples"]))
    models["probe_resamples"] = {
        "coef": np.stack([b[0] for b in boots]),
        "intercept": np.array([b[1] for b in boots]),
    }
    record["folds"] = {"repeat_0": folds[0].tolist()}
    record["converged"] = {k: v["converged"] for k, v in models.items() if "converged" in v}
    return models, record


def predict(
    obs: pd.DataFrame, feats: dict[int, np.ndarray], models: dict, verbal_fill: float
) -> pd.DataFrame:
    """Every risk score for every row. Verbal scores stay NaN where the report was invalid."""
    obs = add_output_features(obs)
    out = obs[["model", "item_id", "subject", "split", "predicted_index"]].copy()
    out["verbal_valid"] = obs.verbal_risk.notna()
    out["prevalence"] = models["prevalence"]["rate"]
    out["verbal"], out["weighted"] = obs.verbal_risk, obs.weighted_risk
    out["verbal_filled"] = obs.verbal_risk.fillna(verbal_fill)
    out["max_prob"], out["margin"], out["entropy"] = obs.max_risk, obs.margin_risk, obs.entropy_risk
    out["p_false"], out["number_mass"] = obs.p_false, obs.number_mass
    probe_score = score(models["probe"], feats[models["probe"]["layer"]])
    output_score = score(models["output_only"], obs[OUTPUT].to_numpy(np.float64))
    out["surface"] = sigmoid(score(models["surface"], obs[SURFACE].to_numpy(np.float64)))
    out["output_only"], out["probe"] = sigmoid(output_score), sigmoid(probe_score)
    if "stack_both" in models:
        out["combined"] = sigmoid(score(models["stack_both"], np.c_[output_score, probe_score]))
        out["output_stack"] = sigmoid(score(models["stack_output"], output_score[:, None]))
    for name, column in (
        ("verbal_recal", "verbal_risk"),
        ("weighted_recal", "weighted_risk"),
        ("max_recal", "max_risk"),
        ("p_false_recal", "p_false"),
    ):
        if name in models:
            out[name] = sigmoid(score(models[name], obs[[column]].to_numpy(np.float64)))
    return out
