"""The one-command reproduction, run as a reader would run it: no pilot run, no models, no network."""

import os
import subprocess
import sys

from extension.common import ROOT


def test_published_tables_can_be_recomputed_from_public_predictions(tmp_path):
    env = os.environ | {
        "UNCERTAINTY_RUN": str(tmp_path / "absent"),
        "HF_HUB_OFFLINE": "1",
        "CUDA_VISIBLE_DEVICES": "",
    }
    r = subprocess.run(
        [sys.executable, "-m", "extension.reproduce_analysis"],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
    )
    assert r.returncode == 0, r.stdout + r.stderr
    assert r.stdout.count("ok    ") == 16 and "FAIL" not in r.stdout
