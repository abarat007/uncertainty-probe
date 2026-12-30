"""Why is the within-subject permutation control above 0.5? Training rows and labels only.

within  - labels shuffled inside each subject (keeps subject error rates): the protocol's control
global  - labels shuffled across all training questions (destroys subject error rates too)
rates   - each question's label redrawn from its subject's error rate only
"""

import json
import sys

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from uncertainty.cache import load_cache
from uncertainty.cli import DATA, active
from uncertainty.config import ROOT, load_config, read_json
from uncertainty.evaluate import attach_labels
from uncertainty.fit import make_folds, out_of_fold, permute_within
from uncertainty.metrics import within_fold_macro_auroc
from uncertainty.pipeline import load_items

DRAWS = 200
cfg = load_config(ROOT / "configs" / "pilot.yaml")
run, items, f = active(cfg), load_items(DATA), cfg["fit"]
train = (items.split == "train").to_numpy()
labels = pd.read_parquet(DATA / "labels_train.parquet")
result = {}
for name, chosen in read_json(run / "selection.json").items():
    obs, feats = load_cache(run / "cache" / name, items.item_id.tolist())
    y = attach_labels(obs[train], labels).y.to_numpy()
    subjects, groups = items.subject[train].to_numpy(), items.group[train].to_numpy()
    x, c = feats[chosen["chosen"]["probe"]["layer"]][train], chosen["chosen"]["probe"]["c"]
    fold = make_folds(y, subjects, groups, f["folds"], 1, cfg["seed"])[0]
    rate = pd.Series(y).groupby(subjects).transform("mean").to_numpy()

    def one(kind, k, y=y, subjects=subjects, x=x, c=c, fold=fold, rate=rate):
        rng = np.random.default_rng([7, k])
        fake = {"within": lambda: permute_within(y, subjects, rng), "global": lambda: rng.permutation(y),
                "rates": lambda: (rng.random(len(y)) < rate).astype(int)}[kind]()  # fmt: skip
        scores, _ = out_of_fold(x, y, fold, c, f["max_iter"], y_fit=fake)
        return within_fold_macro_auroc(y, scores, subjects, fold)

    result[name] = {"error_rate_by_subject": pd.Series(y).groupby(subjects).mean().round(3).to_dict()}
    for kind in ("within", "global", "rates"):
        v = np.array(Parallel(n_jobs=6)(delayed(one)(kind, k) for k in range(DRAWS)))
        result[name][kind] = {"mean": round(v.mean(), 4), "standard_error": round(v.std() / DRAWS**0.5, 4),
                              "p2.5": round(np.percentile(v, 2.5), 3), "p97.5": round(np.percentile(v, 97.5), 3)}  # fmt: skip
json.dump(result, sys.stdout, indent=1)
(ROOT / "report").mkdir(exist_ok=True)
(ROOT / "report" / "permutation_diagnostic.json").write_text(json.dumps(result, indent=1) + "\n")
