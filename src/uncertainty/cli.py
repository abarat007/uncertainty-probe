"""Command line: prepare -> smoke -> freeze -> extract -> fit -> evaluate -> report."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from .config import ROOT, code_digest, config_hash, load_config, read_json, sha256_file, utc_now, write_json

DATA, ARTIFACTS, LOCK = ROOT / "data", ROOT / "artifacts", ROOT / "configs" / "resources.lock.json"
ACTIVE = ARTIFACTS / "ACTIVE_RUN"


def resolve_lock(cfg: dict) -> dict:
    """Pin exact commits of the dataset and both models. Created once, then reused."""
    if LOCK.exists():
        return read_json(LOCK)
    from huggingface_hub import HfApi

    api = HfApi()
    data = api.dataset_info(cfg["dataset"])
    lock = {"created": utc_now(), "dataset": {"repo": cfg["dataset"], "revision": data.sha,
                                              "license": (data.card_data or {}).get("license")}, "models": {}}  # fmt: skip
    for name, repo in cfg["models"].items():
        info = api.model_info(repo)
        lock["models"][name] = {
            "repo": repo,
            "revision": info.sha,
            "license": (info.card_data or {}).get("license"),
        }
    write_json(LOCK, lock)
    return lock


def cmd_prepare(args, cfg):
    from transformers import AutoTokenizer

    from . import prompts as P
    from .data import load_mmlu, near_pairs, normalize
    from .pipeline import prepare_data

    lock = resolve_lock(cfg)
    subjects, ds = cfg["subjects"]["source"] + cfg["subjects"]["heldout"], lock["dataset"]
    raw = load_mmlu(ds["repo"], ds["revision"], subjects, "test")
    toks = [AutoTokenizer.from_pretrained(m["repo"], revision=m["revision"]) for m in lock["models"].values()]

    def longest(question, choices):
        base = P.question_messages(question, choices)
        texts = [P.follow_up(base, " A", f) for f in (P.CONFIDENCE, P.SELF_CHECK)]
        return max(len(P.encode(t, P.render(t, m))) for t in toks for m in texts) + cfg["max_new_tokens"]

    counts = prepare_data(raw, cfg, DATA, longest)
    dev = load_mmlu(ds["repo"], ds["revision"], cfg["subjects"]["source"], "dev")
    dev = dev[dev.row < 4].reset_index(drop=True)
    dev.to_parquet(DATA / "dev_smoke.parquet", index=False)
    n = len(raw)
    overlap = [
        p
        for p in near_pairs([*raw.question.map(normalize), *dev.question.map(normalize)], 0.95)
        if p[0] < n <= p[1]
    ]
    print(f"dev questions nearly identical to a pool question: {len(overlap)}")
    for key in ("pool", "near_pairs", "exclusions", "splits", "per_subject"):
        print(f"{key}: {counts[key]}")


def cmd_smoke(args, cfg):
    import pandas as pd

    from . import smoke

    if args.offline:
        start = time.time()
        run = smoke.offline(load_config(ROOT / "configs/pilot.yaml"), ARTIFACTS)
        print(f"offline smoke passed in {time.time() - start:.0f}s: {run}")
        return
    from .models import load_adapter

    lock, out = resolve_lock(cfg), ARTIFACTS / "smoke"
    out.mkdir(parents=True, exist_ok=True)
    dev = pd.read_parquet(DATA / "dev_smoke.parquet")
    dev = dev.groupby("subject").head(cfg.get("dev_per_subject", 4)).reset_index(drop=True)
    total = len(pd.read_parquet(DATA / "split_manifest.parquet"))
    for name in cfg["models"] if args.models == "both" else [args.models]:
        start = time.time()
        adapter = load_adapter(name, lock, cfg)
        load = time.time() - start
        r = smoke.audit(adapter, dev, out)
        hours = (load + r["seconds_per_question"] * total) / 3600 * 1.3
        print(f"\n== {name} on {r['device']} {r['dtype']}: load {load:.0f}s, {r['seconds_per_question']}s/question, "
              f"estimated full run {hours * 60:.0f} min (+30% margin)")  # fmt: skip
        for key in ("layers", "letter_lead", "hook_max_gap", "normed_final_gap", "accuracy", "parse_rate", "reports", "weighted_values", "min_number_mass", "seconds_per_pass",
                    "letters", "min_candidate_mass", "median_candidate_mass"):  # fmt: skip
            print(f"   {key}: {r[key]!r}")
        del adapter


def cmd_freeze(args, cfg):
    import shutil

    from .pipeline import start_run

    missing = [m for m in cfg["models"] if not (ARTIFACTS / "smoke" / f"smoke_{m}.json").exists()]
    if missing:
        sys.exit(f"run the real smoke test first for: {missing}")
    if ACTIVE.exists() and not args.new_run:
        sys.exit(f"run {ACTIVE.read_text().strip()} is already frozen; pass --new-run to start another")
    run = ARTIFACTS / f"pilot-{utc_now()[:10]}-{config_hash(cfg)[:8]}"
    if run.exists():
        sys.exit(f"{run.name} already exists")
    info = start_run(run, cfg, DATA, resolve_lock(cfg), fixture=False)
    frozen = ROOT / "protocol"
    frozen.mkdir(exist_ok=True)
    for name in ("split_manifest.parquet", "exclusions.csv", "counts.json"):
        shutil.copy(DATA / name, frozen / name)
    keep = ("run_id", "created", "config_hash", "code_digest", "data_hashes", "resources")
    write_json(frozen / "freeze.json", {k: info[k] for k in keep})
    ACTIVE.write_text(run.name + "\n")
    print(f"frozen as {run.name}; commit protocol/ now")


def active(cfg) -> Path:
    """The frozen run, after checking that config, data and code still match it."""
    if not ACTIVE.exists():
        sys.exit("no frozen run; use `uncertainty freeze` first")
    run = ARTIFACTS / ACTIVE.read_text().strip()
    info = read_json(run / "run.json")
    if info["config_hash"] != config_hash(cfg):
        sys.exit("configuration differs from the frozen protocol")
    for name, digest in info["data_hashes"].items():
        if sha256_file(DATA / name) != digest:
            sys.exit(f"{name} differs from the frozen protocol")
    accepted = {info["code_digest"], *(d["code_digest"] for d in info["deviations"])}
    if code_digest() not in accepted:
        sys.exit(
            "code changed since freeze; record why with `uncertainty deviation --reason ... --affects ...`"
        )
    return run


def cmd_deviation(args, cfg):
    run = ARTIFACTS / ACTIVE.read_text().strip()
    info = read_json(run / "run.json")
    entry = {"time": utc_now(), "reason": args.reason, "affects": args.affects, "code_digest": code_digest()}
    info["deviations"].append(entry)
    write_json(run / "run.json", info)
    with open(ROOT / "PROTOCOL.md", "a") as handle:
        handle.write(
            f"- {entry['time']}: {args.reason} (affects: {args.affects}; code {entry['code_digest'][:12]})\n"
        )


def cmd_extract(args, cfg):
    from .models import load_adapter
    from .pipeline import run_extract

    run = active(cfg)
    if (run / "cache" / args.model).exists() and not args.resume:
        sys.exit("a cache already exists; pass --resume to continue it")
    run_extract(run, DATA, load_adapter(args.model, resolve_lock(cfg), cfg), cfg)


def cmd_fit(args, cfg):
    from .pipeline import run_fit

    run_fit(active(cfg), DATA, args.only or list(cfg["models"]), cfg, args.jobs)


def cmd_evaluate(args, cfg):
    from .pipeline import run_evaluate

    run = active(cfg)
    fitted = set(read_json(run / "selection.json"))
    if fitted != set(cfg["models"]) and not args.partial:
        sys.exit(f"only {fitted} fitted; pass --partial to record a partial evaluation")
    run_evaluate(run, DATA, cfg)


def cmd_report(args, cfg):
    from .pipeline import run_report

    run_report(active(cfg), ROOT / "report")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="uncertainty", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    handlers = {"prepare": cmd_prepare, "smoke": cmd_smoke, "freeze": cmd_freeze, "extract": cmd_extract,
                "fit": cmd_fit, "evaluate": cmd_evaluate, "report": cmd_report, "deviation": cmd_deviation}  # fmt: skip
    for name in handlers:
        p = sub.add_parser(name)
        p.add_argument(
            "--config", default=str(ROOT / "configs" / ("smoke.yaml" if name == "smoke" else "pilot.yaml"))
        )
        if name == "smoke":
            p.add_argument("--offline", action="store_true")
            p.add_argument("--models", default="both", choices=["both", "qwen", "smol"])
        elif name == "freeze":
            p.add_argument("--new-run", action="store_true")
        elif name == "extract":
            p.add_argument("--model", required=True, choices=["qwen", "smol"])
            p.add_argument("--resume", action="store_true")
        elif name == "fit":
            p.add_argument("--only", nargs="*")
            p.add_argument("--jobs", type=int, default=4)
        elif name == "evaluate":
            p.add_argument("--partial", action="store_true")
        elif name == "deviation":
            p.add_argument("--reason", required=True)
            p.add_argument("--affects", required=True)
    args = parser.parse_args(argv)
    handlers[args.command](args, load_config(args.config))


if __name__ == "__main__":
    main()
