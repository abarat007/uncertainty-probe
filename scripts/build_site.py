"""Write site/data.json and copy the paper for the demo. Held-out questions only; no model is run.

The file contains MMLU question text, so Git ignores it. Rebuild it before serving or deploying the site.
"""

import json
import shutil

import pandas as pd
from audit_patterns_rules import is_numeric

from uncertainty.cache import load_cache
from uncertainty.cli import DATA, active
from uncertainty.config import ROOT, load_config
from uncertainty.pipeline import load_items

run = active(load_config(ROOT / "configs" / "pilot.yaml"))
items = load_items(DATA)
scored = pd.read_parquet(run / "scored.parquet")
scored = scored[scored.split == "ood_test"]
q = pd.read_parquet(DATA / "questions.parquet").set_index("item_id")
ids = sorted(scored.item_id.unique())


def num(x):
    return float(f"{x:.9g}")


base = scored[scored.model == "qwen"].set_index("item_id").loc[ids]
out = {
    "items": [
        {
            "id": i,
            "subject": base.subject[i],
            "question": q.question[i],
            "choices": [str(c) for c in q.choices[i]],
            "gold": int(base.gold[i]),
            "numeric": is_numeric(q.choices[i]),
        }
        for i in ids
    ],
    "models": {},
}
for model, m in scored.groupby("model"):
    m = m.set_index("item_id").loc[ids]
    obs = load_cache(run / "cache" / model, items.item_id.tolist())[0].set_index("item_id").loc[ids]
    assert (obs.predicted_index == m.predicted_index).all()
    out["models"][model] = {
        "chosen": m.predicted_index.astype(int).tolist(),
        "probs": [[num(p) for p in row] for row in obs[[f"prob_{k}" for k in range(4)]].to_numpy()],
        "stated": [None if pd.isna(v) else float(v) for v in obs.parsed_percent],
        "weighted_percent": [num(v) for v in obs.weighted_percent],
        "risk": {
            s: [num(v) for v in m[s]] for s in ("probe", "max_prob", "weighted", "output_only", "combined")
        },
    }
path = ROOT / "site" / "data.json"
path.write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":"), allow_nan=False))
print(f"{path}: {len(ids)} questions, {path.stat().st_size / 1e6:.1f} MB")
shutil.copyfile(ROOT / "RESEARCH_REPORT.pdf", ROOT / "site" / "paper.pdf")
