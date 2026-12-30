"""Fetch both pinned checkpoints in parallel (about 7 GB) into the normal Hugging Face cache."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from huggingface_hub import snapshot_download

lock = json.loads((Path(__file__).parents[1] / "configs" / "resources.lock.json").read_text())
keep = ["*.json", "*.safetensors", "*.txt", "*.jinja"]


def fetch(m):
    # top-level files only: the repos also hold ONNX and other exports we never use
    return snapshot_download(m["repo"], revision=m["revision"], allow_patterns=keep, ignore_patterns=["*/*"])


with ThreadPoolExecutor(2) as pool:
    for path in pool.map(fetch, lock["models"].values()):
        print(path)
