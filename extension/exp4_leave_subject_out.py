"""Follow-up: does Qwen's probe rank numeric questions as risky because of its mathematics training questions?

python -m extension.exp4_leave_subject_out
Refits the pilot probe with one training subject left out at a time. Settings stay frozen and the pilot is only read.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from uncertainty.cache import load_cache
from uncertainty.fit import fit_logistic, score, sigmoid
from uncertainty.metrics import macro_auroc
from uncertainty.pipeline import load_models

from .common import CFG, ROOT, interval, numeric_question_ids, pilot_run, save_table, stratified_bootstrap
from .exp2a_numeric_existing import within_subject_gap

MATHS = "high_school_mathematics"


def percentile_within(risk: np.ndarray, subjects: np.ndarray) -> np.ndarray:
    return pd.Series(risk).groupby(subjects).rank(pct=True).to_numpy()


def reading(original: float, maths: float, controls: list[float]) -> str:
    """The rule fixed in EXTENSION_PROTOCOL.md before training."""
    if maths >= min([original, *controls]):
        return "not supported"
    return "supported" if maths <= original / 2 else "partly"


def main(model: str = "qwen") -> None:
    ids = pd.read_parquet(ROOT / "data" / "split_manifest.parquet").item_id.tolist()
    _, features = load_cache(pilot_run() / "cache" / model, ids)
    saved = load_models(pilot_run() / "fits" / f"{model}.npz")["probe"]
    x = features[saved["layer"]]
    scored = pd.read_parquet(pilot_run() / "scored.parquet").query("model == @model").set_index("item_id")
    train, test = scored[scored.split == "train"], scored[scored.split == "ood_test"]
    row = {item: i for i, item in enumerate(ids)}
    x_train, x_test = x[[row[i] for i in train.index]], x[[row[i] for i in test.index]]
    y_train, train_subject = train.y.to_numpy(), train.subject.to_numpy()
    y, subject = test.y.to_numpy(), test.subject.to_numpy()
    numeric = test.index.isin(numeric_question_ids())

    risks = {}
    for left_out in ["none", *sorted(set(train_subject))]:
        keep = train_subject != left_out
        probe = fit_logistic(x_train[keep], y_train[keep], saved["c"], CFG["fit"]["max_iter"])
        assert probe["converged"], left_out
        risks[left_out] = (sigmoid(score(probe, x_test)), int(keep.sum()), float(y_train[keep].mean()))
    worst = np.abs(risks["none"][0] - test.probe.to_numpy()).max()
    assert worst < 1e-6, f"refit on all subjects does not reproduce the saved probe: {worst}"
    print(f"saved probe reproduced, largest difference {worst:.1e}")

    everything = np.arange(len(y))
    values = {k: {"percentile": percentile_within(r, subject), "risk": r} for k, (r, _, _) in risks.items()}
    rows = []
    for left_out, (risk, n, rate) in risks.items():
        out = {"left_out": left_out, "n_train": n, "train_error_rate": rate}
        for name, v in values[left_out].items():
            base = values["none"][name]
            gap = lambda i, v=v: within_subject_gap(v[i], numeric[i], subject[i])  # noqa: E731
            draws = stratified_bootstrap(
                subject, lambda i, v=v, b=base, gap=gap: np.array([gap(i), gap(i) - gap(i, b)])
            )
            lo, hi = interval(draws[:, 0])
            dlo, dhi = interval(draws[:, 1])
            out |= {f"{name}_gap": gap(everything), f"{name}_gap_lower": lo, f"{name}_gap_upper": hi,
                    f"{name}_change": gap(everything) - gap(everything, base),
                    f"{name}_change_lower": dlo, f"{name}_change_upper": dhi}  # fmt: skip
        out["macro_auroc"] = macro_auroc(y, risk, subject)
        rows.append(out)
    table = save_table("exp4_leave_subject_out", rows).set_index("left_out")
    gaps = table.percentile_gap
    print(table.round(3).T.to_string())
    print("reading:", reading(gaps["none"], gaps[MATHS], gaps.drop(["none", MATHS]).tolist()))


if __name__ == "__main__":
    main()
