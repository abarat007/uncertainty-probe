"""Stages shared by the real pilot and the offline smoke run."""

from __future__ import annotations

import platform
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

from . import evaluate as E
from . import plots
from .cache import extract, load_cache
from .config import ROOT, code_digest, config_hash, read_json, sha256_file, sha256_text, utc_now, write_json
from .data import build_split, write_labels
from .fit import fit_detectors, predict

EXTRACTION_FILES = ("prompts.py", "hooks.py", "models.py", "cache.py")


def save_models(models: dict, path: Path) -> None:
    flat = {f"{name}/{k}": np.asarray(v, np.float64) for name, m in models.items() for k, v in m.items()
            if k != "converged" and v is not None}  # fmt: skip
    np.savez(path, **flat)


def load_models(path: Path) -> dict:
    out: dict = {}
    with np.load(path, allow_pickle=False) as data:
        for key in data.files:
            name, field = key.split("/")
            value = data[key]
            out.setdefault(name, {})[field] = value if value.ndim else value.item()
    for m in out.values():
        if "layer" in m:
            m["layer"] = int(m["layer"])
    return out


def environment() -> dict:
    import torch

    git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    packages = ("torch", "transformers", "numpy", "scipy", "scikit-learn", "pandas", "pyarrow")
    return {
        "python": sys.version.split()[0], "platform": platform.platform(), "machine": platform.machine(),
        "mps": torch.backends.mps.is_available(), "cuda": torch.cuda.is_available(),
        "git_revision": git.stdout.strip() or None, "packages": {p: version(p) for p in packages},
    }  # fmt: skip


def prepare_data(raw: pd.DataFrame, cfg: dict, out: Path, token_length) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    manifest, exclusions, counts = build_split(raw, cfg, token_length)
    manifest.to_parquet(out / "split_manifest.parquet", index=False)
    exclusions.to_csv(out / "exclusions.csv", index=False)
    write_labels(raw, manifest, out)
    text = raw[raw.item_id.isin(manifest.item_id)][["item_id", "question", "choices"]]
    text.to_parquet(out / "questions.parquet", index=False)  # no gold column
    write_json(out / "counts.json", counts)
    return counts


def load_items(data: Path) -> pd.DataFrame:
    manifest = pd.read_parquet(data / "split_manifest.parquet")
    return manifest.merge(pd.read_parquet(data / "questions.parquet"), on="item_id", validate="1:1")


def start_run(run: Path, cfg: dict, data: Path, lock: dict, fixture: bool) -> dict:
    info = {
        "run_id": run.name, "fixture": fixture, "created": utc_now(), "config": cfg, "config_hash": config_hash(cfg),
        "code_digest": code_digest(), "resources": lock, "environment": environment(),
        "data_hashes": {n: sha256_file(data / n) for n in
                        ("split_manifest.parquet", "questions.parquet", "labels_train.parquet", "labels_test.parquet")},
        "stages": {}, "deviations": [],
    }  # fmt: skip
    write_json(run / "run.json", info)
    return info


def note_stage(run: Path, name: str, payload: dict) -> None:
    info = read_json(run / "run.json")
    info["stages"][name] = {"finished": utc_now(), **payload}
    write_json(run / "run.json", info)


def extraction_key(run: Path, model: str) -> str:
    info = read_json(run / "run.json")
    code = [sha256_file(ROOT / "src" / "uncertainty" / f) for f in EXTRACTION_FILES]
    parts = [
        info["config_hash"],
        info["data_hashes"]["questions.parquet"],
        str(info["resources"]["models"].get(model)),
        *code,
    ]
    return sha256_text("|".join(parts))


def run_extract(run: Path, data: Path, adapter, cfg: dict, log=print) -> None:
    out = run / "cache" / adapter.name
    stats = extract(adapter, load_items(data), out, run.name, extraction_key(run, adapter.name),
                    cfg["extract"]["shard_size"], log)  # fmt: skip
    write_json(out / "model.json", {"layers": adapter.layers, "layer_paths": adapter.layer_paths,
                                    "n_blocks": len(adapter.blocks), "device": adapter.device,
                                    "dtype": str(adapter.model.dtype), "letter_lead": adapter.lead,
                                    "letter_ids": adapter.letter_ids, "true_false_ids": adapter.tf_ids})  # fmt: skip
    note_stage(run, f"extract_{adapter.name}", stats)


def run_fit(run: Path, data: Path, models: list[str], cfg: dict, jobs: int = 4) -> None:
    """Uses labels_train.parquet only. The test label file is never opened here."""
    items = load_items(data)
    train_labels = pd.read_parquet(data / "labels_train.parquet")
    selection, frames = {}, []
    (run / "fits").mkdir(exist_ok=True)
    for name in models:
        obs, feats = load_cache(run / "cache" / name, items.item_id.tolist())
        train = (items.split == "train").to_numpy()
        labelled = E.attach_labels(obs[train], train_labels)
        assert labelled.item_id.tolist() == items.item_id[train].tolist()
        fitted, record = fit_detectors(
            obs[train].reset_index(drop=True), {i: x[train] for i, x in feats.items()},
            labelled.y.to_numpy(), items.group[train].to_numpy(), cfg, jobs,
        )  # fmt: skip
        meta = read_json(run / "cache" / name / "model.json")
        selection[name] = record | {"layers": meta["layers"], "n_blocks": meta["n_blocks"]}
        save_models(fitted, run / "fits" / f"{name}.npz")
        frames.append(predict(obs, feats, fitted, record["verbal_train_mean_risk"]))
    pd.concat(frames, ignore_index=True).to_parquet(run / "predictions.parquet", index=False)
    write_json(run / "selection.json", selection)
    note_stage(run, "fit", {"models": models, "predictions": sha256_file(run / "predictions.parquet")})


def run_evaluate(run: Path, data: Path, cfg: dict) -> None:
    pred = pd.read_parquet(run / "predictions.parquet")
    labels = pd.concat([pd.read_parquet(data / f"labels_{s}.parquet") for s in ("train", "test")])
    scored = E.attach_labels(pred, labels)
    rows, contrasts, gates, spread = [], [], {}, {}
    original = cfg["subjects"]["heldout"][:4]
    for name, frame in scored.groupby("model", sort=False):
        ood = frame[frame.split == "ood_test"]
        gates[name] = E.quality_gates(ood, cfg)
        for split in ("id_test", "ood_test"):
            part = frame[frame.split == split]
            for subset, d in (("all", part), ("valid_report", part[part.verbal_valid])):
                if len(d):
                    rows += E.metric_rows(d, name, split, subset, cfg)
            label = "all_heldout" if split == "ood_test" else "source"
            contrasts += E.contrast_rows(part, name, split, label, cfg, gates[name]["pass"])
        # sensitivity: the four subjects named in the original specification
        first4 = ood[ood.subject.isin(original)]
        contrasts += E.contrast_rows(first4, name, "ood_test", "original_four", cfg, gates[name]["pass"])
        fitted = load_models(run / "fits" / f"{name}.npz")
        obs, feats = load_cache(run / "cache" / name, frame.item_id.tolist())
        mask = (frame.split == "ood_test").to_numpy()
        spread[name] = E.training_variability(
            ood, feats[fitted["probe"]["layer"]][mask], fitted["probe_resamples"]
        )
    scored.to_parquet(run / "scored.parquet", index=False)
    pd.DataFrame(rows).to_csv(run / "metrics.csv", index=False)
    pd.DataFrame(contrasts).to_csv(run / "contrasts.csv", index=False)
    write_json(run / "gates.json", {"gates": gates, "training_variability": spread})
    note_stage(
        run, "evaluate", {f: sha256_file(run / f) for f in ("scored.parquet", "metrics.csv", "contrasts.csv")}
    )


def run_report(run: Path, out: Path) -> None:
    """Figures and result tables from saved files only: no model, no GPU, no network."""
    info = read_json(run / "run.json")
    note = "  [FIXTURE - NOT A RESULT]" if info["fixture"] else ""
    scored, contrasts = pd.read_parquet(run / "scored.parquet"), pd.read_csv(run / "contrasts.csv")
    frames = {m: d for m, d in scored.groupby("model", sort=False)}
    figures = out / "figures"
    plots.depth(read_json(run / "selection.json"), figures, note)
    plots.differences(contrasts, figures, note)
    plots.reliability_plot(frames, figures, note)
    plots.coverage_plot(frames, figures, note)
    contrasts.to_csv(out / "results.csv", index=False)
    pd.read_csv(run / "metrics.csv").to_csv(out / "metrics.csv", index=False)
    write_json(out / "provenance.json", {"run_id": run.name, "fixture": info["fixture"],
                                         "contrasts_sha256": sha256_file(run / "contrasts.csv")})  # fmt: skip
    note_stage(run, "report", {"out": str(out)})
