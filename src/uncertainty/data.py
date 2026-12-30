"""Question pool, eligibility, leakage grouping and splits.

Labels never travel with questions. `build_split` returns a manifest without gold answers, and labels are
written to two files (train, test) so fitting code can run with the test labels absent.
"""

from __future__ import annotations

import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from .config import sha256_text

TEST_SPLITS = ("id_test", "ood_test")


def load_mmlu(repo: str, revision: str, subjects: list[str], split: str) -> pd.DataFrame:
    from huggingface_hub import hf_hub_download

    frames = []
    for subject in subjects:
        path = hf_hub_download(
            repo, f"{subject}/{split}-00000-of-00001.parquet", repo_type="dataset", revision=revision
        )
        frame = pd.read_parquet(path)
        frame["subject"] = subject
        frame["row"] = np.arange(len(frame))
        frames.append(frame)
    raw = pd.concat(frames, ignore_index=True)
    raw["choices"] = raw["choices"].map(lambda c: [str(x) for x in c])
    raw["item_id"] = [f"{s}/{split}/{r}" for s, r in zip(raw.subject, raw.row, strict=True)]
    return raw[["item_id", "subject", "row", "question", "choices", "answer"]]


def normalize(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def schema_problem(question: str, choices: list[str], answer) -> str | None:
    if not question.strip():
        return "empty_stem"
    options = [c.strip() for c in choices]
    if len(options) != 4 or any(not o for o in options):
        return "bad_options"
    if len(set(options)) != 4:
        return "repeated_options"
    if answer not in (0, 1, 2, 3):
        return "bad_gold"
    return None


class _Union:
    def __init__(self, n: int):
        self.parent = list(range(n))

    def find(self, i: int) -> int:
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def join(self, i: int, j: int) -> None:
        a, b = self.find(i), self.find(j)
        if a != b:
            self.parent[max(a, b)] = min(a, b)


def near_pairs(texts: list[str], threshold: float) -> list[tuple[int, int, float]]:
    matrix = TfidfVectorizer(analyzer="char", ngram_range=(5, 5), lowercase=False).fit_transform(texts)
    sims = (matrix @ matrix.T).tocoo()
    keep = (sims.row < sims.col) & (sims.data >= threshold)
    return sorted(
        zip(sims.row[keep].tolist(), sims.col[keep].tolist(), sims.data[keep].tolist(), strict=True)
    )


def leakage_groups(stems: list[str], threshold: float, prefix: int, min_chars: int):
    """Link questions that share a passage (same long opening) or are near copies.

    History questions quote a passage and then ask several questions about it. Linked questions must land on
    the same side of the split, otherwise the probe can memorise the passage.
    """
    union = _Union(len(stems))
    first: dict[str, int] = {}
    for i, stem in enumerate(stems):
        if len(stem) > min_chars:
            union.join(i, first.setdefault(stem[:prefix], i))
    pairs = near_pairs(stems, threshold)
    for i, j, _ in pairs:
        union.join(i, j)
    return [union.find(i) for i in range(len(stems))], pairs


def build_split(raw: pd.DataFrame, cfg: dict, token_length) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Return (manifest, exclusions, counts). `token_length(question, choices)` gives the worst-case length."""
    raw = raw.sort_values("item_id").reset_index(drop=True)  # independent of input order
    source, heldout = cfg["subjects"]["source"], cfg["subjects"]["heldout"]
    assert not set(source) & set(heldout), "a subject cannot be both source and held out"
    raw["stem_norm"] = raw.question.map(normalize)
    raw["stem_hash"] = raw.stem_norm.map(sha256_text)
    reason = pd.Series([None] * len(raw), dtype=object)

    for i, row in raw.iterrows():
        reason[i] = schema_problem(row.question, row.choices, row.answer)
    copies = Counter(raw.stem_hash)
    reason[reason.isna() & raw.stem_hash.map(copies).gt(1)] = "duplicate_stem"
    for i in raw.index[reason.isna()]:
        if token_length(raw.question[i], raw.choices[i]) > cfg["max_tokens"]:
            reason[i] = "too_long"

    kept = raw.index[reason.isna()]
    groups, pairs = leakage_groups(
        raw.stem_norm[kept].tolist(),
        cfg["near_duplicate_cosine"],
        cfg["passage_prefix_chars"],
        cfg["passage_min_chars"],
    )
    raw["group"] = None
    raw.loc[kept, "group"] = [raw.item_id[kept[g]] for g in groups]
    # A group spanning source and held-out subjects would leak across the subject shift: drop it entirely.
    is_heldout = raw.subject.isin(heldout)
    spans = raw.loc[kept].groupby("group").subject.agg(lambda s: s.isin(heldout).nunique() > 1)
    spanning = raw.group.isin(spans.index[spans])
    reason[reason.isna() & spanning] = "near_match_across_partitions"

    raw["order"] = [sha256_text(f"{cfg['seed']}{i}") for i in raw.item_id]
    raw["split"] = None
    assigned: dict[str, str] = {}
    for subject in source + heldout:
        rows = raw[(raw.subject == subject) & reason.isna()].sort_values("order")
        cap = cfg["caps"]["heldout" if subject in heldout else "source"]
        reason[rows.index[cap:]] = "over_cap"
        rows = rows.iloc[:cap]
        if subject in heldout:
            raw.loc[rows.index, "split"] = "ood_test"
            continue
        target, filled = int(np.floor(cfg["train_fraction"] * len(rows))), 0
        order = sorted(rows.group.unique(), key=lambda g: sha256_text(f"{cfg['seed']}group{g}"))
        for group in order:
            members = rows.index[rows.group == group]
            side = assigned.setdefault(group, "train" if filled < target else "id_test")
            raw.loc[members, "split"] = side
            filled += len(members) if side == "train" else 0

    chosen = raw.split.notna()
    manifest = raw.loc[chosen, ["item_id", "subject", "row", "split", "group", "stem_hash"]]
    manifest = manifest.reset_index(drop=True)
    exclusions = raw.loc[~chosen, ["item_id", "subject", "row", "stem_hash"]].assign(reason=reason[~chosen])
    counts = {
        "pool": len(raw),
        "near_pairs": len(pairs),
        "exclusions": exclusions.reason.value_counts().to_dict(),
        "splits": manifest.split.value_counts().to_dict(),
        "per_subject": {
            f"{a}|{b}": int(n) for (a, b), n in manifest.groupby(["subject", "split"]).size().items()
        },
        "heldout_rows_available": int(is_heldout.sum()),
    }
    check_split(manifest, cfg)
    return manifest, exclusions.reset_index(drop=True), counts


def check_split(manifest: pd.DataFrame, cfg: dict) -> None:
    assert manifest.item_id.is_unique
    assert manifest.stem_hash.is_unique
    assert manifest.groupby("group").split.nunique().max() == 1, "a passage group crosses splits"
    heldout = manifest.subject.isin(cfg["subjects"]["heldout"])
    assert (manifest.split[heldout] == "ood_test").all()
    assert not (manifest.split[~heldout] == "ood_test").any()


def write_labels(raw: pd.DataFrame, manifest: pd.DataFrame, out: Path) -> None:
    gold = manifest[["item_id", "split"]].merge(raw[["item_id", "answer"]], on="item_id", validate="1:1")
    gold = gold.rename(columns={"answer": "gold"})
    test = gold.split.isin(TEST_SPLITS)
    gold[~test].to_parquet(out / "labels_train.parquet", index=False)
    gold[test].to_parquet(out / "labels_test.parquet", index=False)
