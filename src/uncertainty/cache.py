"""Extraction with verified, resumable shards."""

from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from safetensors.numpy import load_file, save_file

from .config import read_json, sha256_file, sha256_text, write_json
from .prompts import parse_confidence


class CacheError(RuntimeError):
    pass


def observe(adapter, item, run_id: str) -> tuple[dict, dict]:
    a = adapter.decide(item.question, item.choices)
    raw = adapter.verbal_confidence(item.question, item.choices, a["predicted_index"])
    p_false, tf_mass = adapter.self_check(item.question, item.choices, a["predicted_index"])
    expected, number_mass = adapter.weighted_confidence(item.question, item.choices, a["predicted_index"])
    value, status = parse_confidence(raw)
    row = {
        "run_id": run_id, "model": adapter.name, "item_id": item.item_id, "subject": item.subject,
        "split": item.split, "prompt_hash": sha256_text(a["prompt"]), "token_count": a["token_count"],
        "stem_chars": len(item.question), "option_chars": sum(len(c) for c in item.choices),
        "predicted_index": a["predicted_index"],
        **{f"logit_{i}": float(a["logits"][i]) for i in range(4)},
        **{f"prob_{i}": float(a["probs"][i]) for i in range(4)},
        "candidate_mass": a["candidate_mass"], "raw_confidence": raw,
        "parsed_percent": np.nan if value is None else float(value), "parse_status": status,
        "weighted_percent": expected, "number_mass": number_mass, "p_false": p_false, "true_false_mass": tf_mass,
    }  # fmt: skip
    return row, a["features"]


def _verify(meta_path: Path, ids: list[str], key: str) -> bool:
    if not meta_path.exists():
        return False
    meta = read_json(meta_path)
    if meta["key"] != key:
        raise CacheError(f"{meta_path.name}: written under different settings; start a new run")
    if meta["ids"] != ids:
        raise CacheError(f"{meta_path.name}: item IDs do not match the manifest")
    for name, digest in meta["files"].items():
        path = meta_path.parent / name
        if not path.exists() or sha256_file(path) != digest:
            raise CacheError(f"{name}: checksum mismatch; inspect and delete this shard to redo it")
    return True


def extract(adapter, items: pd.DataFrame, out: Path, run_id: str, key: str, shard_size=50, log=print) -> dict:
    """Write shards of features and observations. Finished shards are checked and skipped."""
    if items.item_id.duplicated().any():
        raise CacheError("duplicate item IDs")
    out.mkdir(parents=True, exist_ok=True)
    total, done, start, fresh = len(items), 0, time.time(), 0
    for number, begin in enumerate(range(0, total, shard_size)):
        chunk = items.iloc[begin : begin + shard_size]
        stem, ids = f"shard_{number:04d}", chunk.item_id.tolist()
        meta_path = out / f"{stem}.json"
        if _verify(meta_path, ids, key):
            done += len(ids)
            continue
        rows, feats = [], {i: [] for i in adapter.layers}
        for item in chunk.itertuples():
            row, vectors = observe(adapter, item, run_id)
            rows.append(row | {"feature_ref": f"{stem}:{len(rows)}"})
            for i, vector in vectors.items():
                feats[i].append(vector)
        files = {f"{stem}.safetensors": None, f"{stem}.parquet": None}
        tmp_st, tmp_pq = out / f"{stem}.safetensors.tmp", out / f"{stem}.parquet.tmp"
        save_file({f"layer_{i:02d}": np.stack(v) for i, v in feats.items()}, tmp_st)
        pd.DataFrame(rows).to_parquet(tmp_pq, index=False)
        for name in files:
            os.replace(out / f"{name}.tmp", out / name)
            files[name] = sha256_file(out / name)
        write_json(meta_path, {"ids": ids, "key": key, "files": files})  # written last: marks completion
        done, fresh = done + len(ids), fresh + len(ids)
        rate = (time.time() - start) / fresh
        log(
            f"{adapter.name}: {done}/{total}  {rate:.2f}s/question  ~{rate * (total - done) / 60:.0f} min left"
        )
    return {"rows": total, "new_rows": fresh, "seconds": round(time.time() - start, 1)}


def load_cache(out: Path, expected_ids: list[str]) -> tuple[pd.DataFrame, dict[int, np.ndarray]]:
    """Load every shard, re-verify checksums, and return rows in the manifest's order."""
    frames, feats = [], {}
    for meta_path in sorted(out.glob("shard_*.json")):
        meta = read_json(meta_path)
        _verify(meta_path, meta["ids"], meta["key"])
        frame = pd.read_parquet(out / f"{meta_path.stem}.parquet")
        if frame.item_id.tolist() != meta["ids"]:
            raise CacheError(f"{meta_path.stem}: rows out of order")
        frames.append(frame)
        for name, array in load_file(out / f"{meta_path.stem}.safetensors").items():
            if array.shape[0] != len(frame) or not np.isfinite(array).all():
                raise CacheError(f"{meta_path.stem}: bad feature array")
            feats.setdefault(int(name.split("_")[1]), []).append(array)
    if not frames:
        raise CacheError(f"no shards in {out}")
    obs = pd.concat(frames, ignore_index=True)
    if obs.item_id.duplicated().any() or set(obs.item_id) != set(expected_ids):
        raise CacheError("cached IDs are incomplete, duplicated or unexpected")
    order = obs.reset_index().set_index("item_id").loc[expected_ids, "index"].to_numpy()
    return obs.iloc[order].reset_index(drop=True), {i: np.concatenate(v)[order] for i, v in feats.items()}
