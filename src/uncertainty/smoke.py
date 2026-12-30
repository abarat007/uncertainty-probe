"""Smoke tests: an offline end-to-end run on fabricated data, and an audit of the real checkpoints."""

from __future__ import annotations

import copy
import hashlib
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from . import pipeline as L
from . import prompts as P
from .config import write_json
from .models import Adapter, tiny_adapter

WORDS = (
    "amber basin cedar delta ember fjord grove heron inlet jetty kelp lagoon marsh north orbit prism".split()
)


def fixture_questions(subjects: list[str], n: int, seed: int = 0) -> pd.DataFrame:
    rng, rows = np.random.default_rng(seed), []
    for s in subjects:
        for i in range(n):
            stem = " ".join(rng.choice(WORDS, 9)) + f" {s} {i}?"
            options = [f"{w} {j}" for j, w in enumerate(rng.choice(WORDS, 4))]
            rows.append({"item_id": f"{s}/fixture/{i}", "subject": s, "row": i, "question": stem,
                         "choices": options, "answer": int(rng.integers(4))})  # fmt: skip
    return pd.DataFrame(rows)


class FixtureAdapter(Adapter):
    """A random network never emits numbers, so its verbal replies are scripted. Fixture runs only."""

    def verbal_confidence(self, question, choices, index):
        h = int(hashlib.sha256((self.name + question).encode()).hexdigest(), 16)
        return ["90", "80%", " 95\n", "70", "100", "85", "60", "I am 90% sure"][h % 8 if h % 5 else 0]


def fixture_adapter(name: str, seed: int, fractions) -> Adapter:
    base = tiny_adapter(name, seed, fractions)
    return FixtureAdapter(name, base.model, base.tokenizer, "cpu", fractions)


def fixture_config(cfg: dict) -> dict:
    cfg = copy.deepcopy(cfg)
    cfg["subjects"] = {"source": ["src_a", "src_b", "src_c"], "heldout": ["new_a", "new_b", "new_c", "new_d"]}
    cfg["caps"] = {"source": 40, "heldout": 20}
    cfg["extract"]["shard_size"] = 25
    cfg["fit"] |= {"c_grid": [0.001, 0.1], "folds": 3, "repeats": 1, "permutations": 3, "train_resamples": 5}
    cfg["evaluate"]["bootstrap_draws"] = 200
    return cfg


def offline(cfg: dict, root: Path, log=print) -> Path:
    cfg, base = fixture_config(cfg), root / "offline-smoke"
    shutil.rmtree(base, ignore_errors=True)  # this folder is only ever created here
    data, run = base / "data", base / "fixture-run"
    raw = fixture_questions(cfg["subjects"]["source"] + cfg["subjects"]["heldout"], 44)
    L.prepare_data(raw, cfg, data, lambda q, c: len(q))
    L.start_run(run, cfg, data, {"models": {}}, fixture=True)
    for seed, name in enumerate(("qwen", "smol")):
        adapter = fixture_adapter(name, seed, cfg["layer_fractions"])
        L.run_extract(run, data, adapter, cfg, log=lambda *_: None)
        shard = run / "cache" / name / "shard_0001"
        for suffix in (".json", ".parquet", ".safetensors"):  # simulate an interrupted run, then resume
            shard.with_suffix(suffix).unlink()
        L.run_extract(run, data, adapter, cfg, log=log)
    L.run_fit(run, data, ["qwen", "smol"], cfg, jobs=1)
    L.run_evaluate(run, data, cfg)
    L.run_report(run, run / "report")
    return run


@torch.inference_mode()
def audit(adapter: Adapter, dev: pd.DataFrame, out: Path) -> dict:
    """Check hooks against the library's own hidden states, time each pass, and record what the model says."""
    first = dev.iloc[0]
    a = adapter.decide(first.question, first.choices)
    ids = torch.tensor([P.encode(adapter.tokenizer, a["prompt"])], device=adapter.device)
    full = adapter.model(input_ids=ids, output_hidden_states=True, use_cache=False)
    gaps = {}
    for i in adapter.layers:
        native = full.hidden_states[i + 1][0, -1].float().cpu().numpy()
        gaps[i] = float(np.abs(native - a["features"][i]).max())
    last = adapter.layers[-1]
    normed = adapter.model.model.norm(
        torch.tensor(a["features"][last], device=adapter.device, dtype=adapter.model.dtype)
    )
    normed_gap = float((normed - full.hidden_states[-1][0, -1]).abs().max())
    assert max(gaps[i] for i in adapter.layers[:-1]) < 1e-2, f"hook mismatch: {gaps}"
    assert normed_gap < 1e-2, "final hook plus final norm should equal the last returned hidden state"
    hooks_left = sum(len(b._forward_hooks) for b in adapter.blocks)
    assert hooks_left == 0

    rows, seconds = [], np.zeros(4)
    for item in dev.itertuples():
        t0 = time.perf_counter()
        a = adapter.decide(item.question, item.choices)
        t1 = time.perf_counter()
        raw = adapter.verbal_confidence(item.question, item.choices, a["predicted_index"])
        t2 = time.perf_counter()
        p_false, mass = adapter.self_check(item.question, item.choices, a["predicted_index"])
        t3 = time.perf_counter()
        expected, number_mass = adapter.weighted_confidence(item.question, item.choices, a["predicted_index"])
        seconds += [t1 - t0, t2 - t1, t3 - t2, time.perf_counter() - t3]
        value, status = P.parse_confidence(raw)
        rows.append({"item_id": item.item_id, "tokens": a["token_count"], "choice": P.LETTERS[a["predicted_index"]],
                     "correct": bool(a["predicted_index"] == item.answer), "max_prob": round(float(a["probs"].max()), 4),
                     "candidate_mass": round(a["candidate_mass"], 4), "raw_confidence": raw, "weighted": round(expected, 3), "number_mass": round(number_mass, 4), "status": status,
                     "p_false": round(p_false, 4), "true_false_mass": round(mass, 4)})  # fmt: skip
    table = pd.DataFrame(rows)
    result = {
        "model": adapter.name, "device": adapter.device, "dtype": str(adapter.model.dtype), "layers": adapter.layers,
        "n_blocks": len(adapter.blocks), "letter_lead": adapter.lead, "letter_ids": adapter.letter_ids,
        "true_false_lead": adapter.tf_lead, "true_false_ids": adapter.tf_ids, "hook_max_gap": gaps,
        "normed_final_gap": normed_gap, "seconds_per_pass": (seconds / len(dev)).round(4).tolist(),
        "seconds_per_question": round(float(seconds.sum() / len(dev)), 3),
        "accuracy": float(table.correct.mean()), "weighted_values": table.weighted.tolist(), "min_number_mass": float(table.number_mass.min()), "parse_rate": float((table.status == "ok").mean()),
        "reports": table.raw_confidence.value_counts().to_dict(), "letters": table.choice.value_counts().to_dict(),
        "min_candidate_mass": float(table.candidate_mass.min()), "median_candidate_mass": float(table.candidate_mass.median()),
        "example_prompt": adapter.decide(first.question, first.choices)["prompt"],
    }  # fmt: skip
    table.to_csv(out / f"smoke_{adapter.name}.csv", index=False)
    write_json(out / f"smoke_{adapter.name}.json", result)
    return result
