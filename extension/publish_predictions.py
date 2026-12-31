"""Write results/pilot_predictions.csv.gz: per-question scores for the held-out set, without any question text.

python -m extension.publish_predictions      (needs the finished pilot run)
Columns and provenance are described in results/README.md.
"""

from __future__ import annotations

import gzip
import io

import pandas as pd

from .common import COLUMNS, PREDICTIONS, PUBLISHED_RUN, load_heldout, numeric_question_ids, pilot_run


def build(heldout: pd.DataFrame, numeric: set[str]) -> pd.DataFrame:
    """Neutral question IDs in the order of the original IDs, so that ties are still broken the same way."""
    names = {item: f"q{i:04d}" for i, item in enumerate(sorted(heldout.item_id.unique()), 1)}
    out = heldout.assign(
        numeric_choices=heldout.item_id.isin(numeric).astype(int), item_id=heldout.item_id.map(names)
    )
    return out[list(COLUMNS.values())].set_axis(list(COLUMNS), axis=1)


def main() -> None:
    if pilot_run().name != PUBLISHED_RUN:
        raise SystemExit("only the published run belongs in results/")
    frame = build(load_heldout(), numeric_question_ids())
    text = io.StringIO()
    frame.to_csv(text, index=False)  # shortest text that reads back to the same number
    with (
        open(PREDICTIONS, "wb") as raw,
        gzip.GzipFile(fileobj=raw, mode="wb", filename="", mtime=0) as handle,
    ):
        handle.write(text.getvalue().encode())
    print(f"{PREDICTIONS.name}: {len(frame)} rows, {PREDICTIONS.stat().st_size / 1e3:.0f} kB")


if __name__ == "__main__":
    main()
