"""Configuration loading, hashing and run bookkeeping."""

from __future__ import annotations

import hashlib
import json
import os
from datetime import UTC, datetime
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def load_config(path: str | Path) -> dict:
    cfg = yaml.safe_load(Path(path).read_text())
    if "base" in cfg:
        base = load_config(ROOT / cfg.pop("base"))
        base.update(cfg)
        cfg = base
    return cfg


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def config_hash(cfg: dict) -> str:
    return sha256_text(json.dumps(cfg, sort_keys=True))


def code_digest(root: Path = ROOT) -> str:
    """One hash over every source file, so results can be tied to exact code."""
    parts = [f"{p.relative_to(root)}:{sha256_file(p)}" for p in sorted((root / "src").rglob("*.py"))]
    return sha256_text("\n".join(parts))


def write_json(path: str | Path, payload) -> None:
    """Atomic write: a crash can never leave a half-written file behind."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    os.replace(tmp, path)


def read_json(path: str | Path):
    return json.loads(Path(path).read_text())


def utc_now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
