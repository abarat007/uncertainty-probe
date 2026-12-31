"""Check that numbers quoted in the documents exist in results/, at the precision quoted.

python -m extension.check_numbers
Covers every decimal and percentage. A match means the value exists in the saved results, not that the sentence around it
is right, so the headline claims are also checked one by one in tests/test_published_numbers.py.
"""

from __future__ import annotations

import json
import re
import sys

import numpy as np
import pandas as pd

from .common import CFG, RESULTS, ROOT

LOCAL_DOCS = ("RESEARCH_GUIDE.md",)  # ignored by Git, so absent from a fresh checkout
DOCS = ("README.md", "RESULTS.md", "RESEARCH_REPORT.md", *(d for d in LOCAL_DOCS if (ROOT / d).exists()))
NUMBER = re.compile(r"(?<![\w.:/])(\d+(?:,\d{3})*(?:\.\d+)?)(%?)(?![\w/]|\.\d)")
IGNORE = re.compile(
    r"```.*?```|\]\([^)]*\)|https?://\S+|arXiv:\S+|Python 3\.11|Qwen2\.5\S*|SmolLM2\S*|<!-- example -->.*?<!-- /example -->",
    re.S,
)
FIXED = {0.5, 1.0, 95.0, 100.0, *CFG["evaluate"]["coverages"], *(100 * b for b in (0.05, 0.1, 0.2, 0.3, 0.5))}


def saved_values() -> np.ndarray:
    values: list[float] = []

    def walk(x):
        if isinstance(x, dict):
            list(map(walk, x.values()))
        elif isinstance(x, (int, float)):
            values.append(float(x))

    for path in RESULTS.glob("*.csv"):
        values += pd.read_csv(path).select_dtypes("number").to_numpy(float).ravel().tolist()
    for path in RESULTS.glob("*.json"):
        walk(json.loads(path.read_text()))
    v = np.abs(np.array(values))
    return v[np.isfinite(v)]


def unmatched(text: str, values: np.ndarray) -> list[str]:
    """Decimals and percentages in the text that match no saved value when rounded the same way."""
    out = []
    for m in NUMBER.finditer(IGNORE.sub(" ", text)):
        token, is_percent = m.group(1).replace(",", ""), bool(m.group(2))
        if "." not in token and not is_percent:
            continue
        x, places = float(token), len(token.partition(".")[2])
        half = 0.5 * 10**-places + 1e-9
        if x in FIXED or (np.abs(values - x) <= half).any() or (np.abs(100 * values - x) <= half).any():
            continue
        out.append(m.group(0))
    return out


def main() -> None:
    values, bad = saved_values(), 0
    for name in DOCS:
        missing = unmatched((ROOT / name).read_text(), values)
        bad += len(missing)
        print(f"{name}: {'all numbers found' if not missing else f'NOT FOUND {missing}'}")
    sys.exit(bool(bad))


if __name__ == "__main__":
    main()
