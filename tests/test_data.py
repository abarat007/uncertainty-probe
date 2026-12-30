import pandas as pd
import pytest

from uncertainty.config import ROOT, load_config
from uncertainty.data import build_split, check_split, normalize, schema_problem, write_labels
from uncertainty.smoke import fixture_config, fixture_questions


@pytest.fixture
def cfg():
    return fixture_config(load_config(ROOT / "configs/pilot.yaml"))


@pytest.fixture
def raw(cfg):
    return fixture_questions(cfg["subjects"]["source"] + cfg["subjects"]["heldout"], 44)


def length(q, c):
    return len(q)


def test_split_sizes_and_isolation(cfg, raw):
    manifest, _, _ = build_split(raw, cfg, length)
    check_split(manifest, cfg)
    sizes = manifest.groupby(["subject", "split"]).size()
    assert sizes["src_a", "train"] == 34 and sizes["src_a", "id_test"] == 6
    assert set(manifest[manifest.subject.str.startswith("new")].split) == {"ood_test"}
    assert "answer" not in manifest and "gold" not in manifest


def test_split_does_not_depend_on_input_order(cfg, raw):
    a, _, _ = build_split(raw, cfg, length)
    b, _, _ = build_split(raw.sample(frac=1, random_state=3), cfg, length)
    pd.testing.assert_frame_equal(a, b)


def test_split_does_not_depend_on_gold(cfg, raw):
    a, _, _ = build_split(raw, cfg, length)
    b, _, _ = build_split(raw.assign(answer=(raw.answer + 1) % 4), cfg, length)
    pd.testing.assert_frame_equal(a, b)


def test_shared_passages_stay_together(cfg, raw):
    passage = "This question refers to the following passage. " + "long quoted text " * 25
    rows = raw.index[raw.subject == "src_a"][:30]
    for k, i in enumerate(rows):  # ten passages, three questions each
        raw.loc[i, "question"] = f"passage {k // 3} {passage} question {raw.question[i]}"
    manifest, _, _ = build_split(raw, cfg, length)
    hit = manifest[manifest.item_id.isin(raw.item_id[rows])]
    assert hit.group.nunique() <= 10
    assert hit.groupby("group").split.nunique().max() == 1


def test_duplicates_long_and_cross_partition_rows_are_dropped(cfg, raw):
    raw.loc[1, "question"] = "  " + raw.question[0].upper()  # same after normalising
    raw.loc[2, "question"] = "x" * 5000
    new = raw.index[raw.subject == "new_a"][0]
    raw.loc[new, "question"] = raw.question[3] + " "
    raw.loc[new, "question"] = "very " * 60 + raw.question[3]
    raw.loc[3, "question"] = "very " * 60 + raw.question[3] + "!"
    _, exclusions, _ = build_split(raw, cfg, length)
    reasons = exclusions.set_index("item_id").reason
    assert reasons[raw.item_id[0]] == reasons[raw.item_id[1]] == "duplicate_stem"
    assert reasons[raw.item_id[2]] == "too_long"
    assert reasons[raw.item_id[3]] == reasons[raw.item_id[new]] == "near_match_across_partitions"


def test_schema_and_normalisation():
    assert schema_problem("q", ["a", "b", "c", "d"], 3) is None
    assert schema_problem(" ", ["a", "b", "c", "d"], 0) == "empty_stem"
    assert schema_problem("q", ["a", "b", "c", "a "], 0) == "repeated_options"
    assert schema_problem("q", ["a", "b", "c"], 0) == "bad_options"
    assert schema_problem("q", ["a", "b", "c", "d"], 4) == "bad_gold"
    assert normalize("  Ａ  B\n") == "a b"


def test_label_files_are_separate(cfg, raw, tmp_path):
    manifest, _, _ = build_split(raw, cfg, length)
    write_labels(raw, manifest, tmp_path)
    train, test = (pd.read_parquet(tmp_path / f"labels_{s}.parquet") for s in ("train", "test"))
    assert set(train.split) == {"train"} and set(test.split) == {"id_test", "ood_test"}
    assert len(train) + len(test) == len(manifest)
