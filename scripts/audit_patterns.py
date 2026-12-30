"""Do the patterns noticed in the audited cases hold on all held-out questions? Post hoc, descriptive.

numeric   - at least three of the four options start with a number (after an optional $, sign or bracket)
composite - options combine several judgements: true/false pairs, roman-numeral lists, or two-column directions
"effect" is a within-subject difference in mean risk percentile (group minus rest), weighted by group size, with a
95% bootstrap interval over questions within subject. A positive effect means the method ranks the group as riskier.
"""

import json
import re

import numpy as np
import pandas as pd

from uncertainty.cli import DATA, active
from uncertainty.config import ROOT, load_config
from uncertainty.metrics import auroc, macro_auroc, paired_bootstrap

NUM = re.compile(r"^\s*[\(\$£€+\-−–]*\s*[\d.]*\d")
WORDS = (
    r"(true|false|yes|no effect|no|higher|lower|increases?|decreases?|overstated|understated|not wrong|wrong)"
)
COMP = re.compile(rf"^\s*(\(E\)\s*)?({WORDS}[\s,]+{WORDS}|(i|ii|iii|iv)(,|\s+and|\s+only|\s*$).*)\s*$", re.I)
DRAWS = 1000

q = pd.read_parquet(DATA / "questions.parquet")
q["numeric"] = [sum(bool(NUM.match(str(c))) for c in cs) >= 3 for cs in q.choices]
q["composite"] = [sum(bool(COMP.match(str(c))) for c in cs) >= 3 for cs in q.choices]
d = pd.read_parquet(active(load_config(ROOT / "configs" / "pilot.yaml")) / "scored.parquet")
d = d[d.split == "ood_test"].merge(q[["item_id", "numeric", "composite"]], on="item_id", validate="m:1")
for s in ("probe", "max_prob"):
    d[f"{s}_pct"] = d.groupby(["model", "subject"])[s].rank(pct=True)
d["gap"] = d.probe_pct - d.max_prob_pct
for k, letter in enumerate("ABCD"):
    d[f"chose_{letter}"] = d.predicted_index == k


def effect(groups, col):
    parts = [(v[g].mean() - v[~g].mean(), g.sum()) for v, g in groups[col] if 0 < g.sum() < len(g)]
    return np.average([p[0] for p in parts], weights=[p[1] for p in parts]) if parts else np.nan


out = {}
cols = ["probe_pct", "max_prob_pct", "gap", "y"]
for model, m in d.groupby("model"):
    out[model] = {}
    for flag in ("numeric", "composite", "chose_A", "chose_B", "chose_C", "chose_D"):
        subs = [g for _, g in m.groupby("subject") if 0 < g[flag].sum() < len(g)]
        arr = [(g[cols].to_numpy(float), g[flag].to_numpy()) for g in subs]
        point = {c: effect({c: [(v[:, i], f) for v, f in arr]}, c) for i, c in enumerate(cols)}
        rng, draws = np.random.default_rng(0), {c: [] for c in cols}
        for _ in range(DRAWS):
            boot = [(v[ix], f[ix]) for v, f in arr for ix in [rng.integers(0, len(f), len(f))]]
            for i, c in enumerate(cols):
                draws[c].append(effect({c: [(v[:, i], f) for v, f in boot]}, c))
        hit, rest = m[m[flag]], m[~m[flag]]
        out[model][flag] = {
            "n": len(hit),
            "error_rate": round(hit.y.mean(), 3),
            "error_rate_rest": round(rest.y.mean(), 3),
            "pooled_auroc_in_group": {s: round(auroc(hit.y.to_numpy(), hit[s].to_numpy()), 3) for s in ("probe", "max_prob")},
            "within_subject_effect": {
                c: [round(x, 3) for x in (point[c], *np.nanpercentile(draws[c], [2.5, 97.5]))] for c in cols
            },
        }  # fmt: skip
# Is the probe's lead only question-type spotting? Re-score without numeric questions, and on numeric ones alone.
for model, m in d.groupby("model"):
    sets = {"all": m, "without_numeric": m[~m.numeric],
            "numeric_in_chem_physics_accounting": m[m.numeric & m.subject.isin(
                ["high_school_chemistry", "high_school_physics", "professional_accounting"])]}  # fmt: skip
    out[model]["rescored"] = {}
    for name, g in sets.items():
        y, subj = g.y.to_numpy(), g.subject.to_numpy()
        out[model]["rescored"][name] = {
            "n": len(g),
            "macro_auroc": {s: round(macro_auroc(y, g[s].to_numpy(), subj), 3) for s in ("weighted", "max_prob", "probe")},
            **{f"probe_minus_{s}": paired_bootstrap(y, g.probe.to_numpy(), g[s].to_numpy(), subj, 2000, 0)
               for s in ("weighted", "max_prob")},
        }  # fmt: skip
counts = d[d.model == "qwen"].groupby("subject")[["numeric", "composite"]].sum()
out["counts_by_subject"] = counts.astype(int).to_dict()
(ROOT / "report" / "error_audit_patterns.json").write_text(json.dumps(out, indent=1) + "\n")
print(counts)
for model in ("qwen", "smol"):
    for k, v in out[model].items():
        print(model, k, json.dumps(v))
e = q[q.composite].merge(d[d.model == "qwen"][["item_id"]]).sample(12, random_state=0)
print(*[list(c) for c in e.choices], sep="\n")
