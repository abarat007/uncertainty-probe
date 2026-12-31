"""The demo must select the same answers as the Python analysis at every slider position."""

import json
import shutil
import subprocess

import pytest

from extension.common import ROOT, load_published
from extension.exp3_review_budget import blocks_of, reviewed

SITE = ROOT / "site"
needs_site = pytest.mark.skipif(
    not (shutil.which("node") and (SITE / "data.json").exists()),
    reason="needs Node and a built site/data.json",
)
SCRIPT = """
import { readFileSync } from "node:fs";
import { METHODS, TRAINED, makeRows, flag } from "./logic.js";
const data = JSON.parse(readFileSync("data.json"));
const out = {};
for (const m of ["qwen", "smol"]) { const rows = makeRows(data, m);
  for (const s of [...METHODS, ...TRAINED]) out[`${m} ${s}`] = Array.from({ length: 101 }, (_, k) => { const r = flag(rows, s, k / 100); return [r.flagged, r.caught]; }); }
console.log(JSON.stringify(out));
"""


@needs_site
def test_flagging_matches_python_at_every_whole_percent():
    r = subprocess.run(
        ["node", "--input-type=module", "-e", SCRIPT], cwd=SITE, capture_output=True, text=True
    )
    assert r.returncode == 0, r.stderr
    page, checked = json.loads(r.stdout), 0
    for model, m in load_published().groupby("model"):
        m = m.sort_values("item_id")
        y, blocks = m.y.to_numpy(), blocks_of(m.subject.to_numpy())
        for method in ("probe", "max_prob", "weighted", "output_only", "combined"):
            want = [reviewed(m[method].to_numpy(), blocks, k / 100) for k in range(101)]
            assert page[f"{model} {method}"] == [[len(i), int(y[i].sum())] for i in want], (model, method)
            checked += 1
    assert checked == 10


@needs_site
def test_page_logic():
    r = subprocess.run(["node", "site/test.mjs"], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


def test_old_wording_is_gone():
    text = (SITE / "app.js").read_text() + (SITE / "index.html").read_text()
    for phrase in (
        "Calculations only",
        "Without calculations",
        "Calculations vs",
        "know when they are wrong",
    ):
        assert phrase not in text
