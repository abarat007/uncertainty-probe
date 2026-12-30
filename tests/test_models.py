import numpy as np
import pytest
import torch

from uncertainty import prompts as P
from uncertainty.cache import CacheError, extract, load_cache
from uncertainty.hooks import ResidualCapture, layer_indices
from uncertainty.models import tiny_adapter
from uncertainty.smoke import fixture_adapter, fixture_questions

Q, C = "What {is} this?", ["one", "two", "three", "four"]


@pytest.fixture(scope="module")
def adapter():
    return tiny_adapter("tiny", 0, [0.25, 0.5, 0.75, 1.0])


@pytest.mark.parametrize("raw,expected", [
    ("90", (90, "ok")), (" 90%\n", (90, "ok")), ("0", (0, "ok")), ("100", (100, "ok")),
    ("101", (None, "out_of_range")), ("", (None, "empty")), ("90.5", (None, "not_a_bare_integer")),
    ("80-90", (None, "not_a_bare_integer")), ("90 percent", (None, "not_a_bare_integer")),
    ("I am 90% sure", (None, "not_a_bare_integer")), ("90 80", (None, "not_a_bare_integer")),
    ("-5", (None, "not_a_bare_integer")), ("٩٠", (None, "not_a_bare_integer")),
])  # fmt: skip
def test_confidence_parser(raw, expected):
    assert P.parse_confidence(raw) == expected


def test_layer_indices():
    assert layer_indices(28, [0.25, 0.5, 0.75, 1.0]) == [6, 13, 20, 27]
    assert layer_indices(24, [0.25, 0.5, 0.75, 1.0]) == [5, 11, 17, 23]


def test_prompt_contains_options_in_order_and_ends_before_answer(adapter):
    text = P.render(adapter.tokenizer, P.question_messages(Q, C))
    assert "A. one\nB. two\nC. three\nD. four" in text and "What {is} this?" in text
    assert text.endswith("<|im_start|>assistant\n")


def test_hooks_match_native_states_and_are_removed(adapter):
    a = adapter.decide(Q, C)
    ids = torch.tensor([P.encode(adapter.tokenizer, a["prompt"])])
    with torch.inference_mode():
        native = adapter.model(input_ids=ids, output_hidden_states=True).hidden_states
    for i in adapter.layers[:-1]:
        assert np.allclose(native[i + 1][0, -1], a["features"][i], atol=1e-5)
    final = torch.tensor(a["features"][adapter.layers[-1]])
    assert not np.allclose(native[-1][0, -1], final, atol=1e-3)  # library's last state is already normalised
    assert np.allclose(native[-1][0, -1], adapter.model.model.norm(final).detach(), atol=1e-5)
    assert all(v.shape == (32,) and v.dtype == np.float32 for v in a["features"].values())
    assert not any(b._forward_hooks for b in adapter.blocks)


def test_hooks_removed_after_an_error(adapter):
    with pytest.raises(ZeroDivisionError), ResidualCapture(adapter.blocks, [0, 1]):
        _ = 1 / 0
    assert not any(b._forward_hooks for b in adapter.blocks)


def test_choice_and_probabilities(adapter):
    a = adapter.decide(Q, C)
    assert a["probs"].sum() == pytest.approx(1, abs=1e-6)
    assert a["predicted_index"] == int(np.argmax(a["logits"]))
    assert 0 < a["candidate_mass"] < 1
    assert int(np.argmax(np.array([1.0, 2.0, 2.0, 0.0]))) == 1  # ties break alphabetically


def test_manual_greedy_loop_matches_generate(adapter):
    text = adapter._after_answer(P.question_messages(Q, C), 1, P.CONFIDENCE)
    ids = torch.tensor([P.encode(adapter.tokenizer, text)])
    out = adapter.model.generate(ids, attention_mask=torch.ones_like(ids), do_sample=False, max_new_tokens=12,
                                 pad_token_id=0)  # fmt: skip
    expected = adapter.tokenizer.decode(out[0, ids.shape[1] :], skip_special_tokens=True)
    assert adapter.verbal_confidence(Q, C, 1) == expected


def test_weighted_confidence_matches_scoring_each_reply_separately(adapter):
    prompt = P.encode(adapter.tokenizer, adapter._after_answer(P.question_messages(Q, C), 1, P.CONFIDENCE))
    p = []
    with torch.inference_mode():
        for value in range(101):
            reply = P.encode(adapter.tokenizer, str(value))
            logp = torch.log_softmax(adapter.model(torch.tensor([prompt + reply])).logits[0].double(), -1)
            steps = sum(logp[len(prompt) - 1 + k, t] for k, t in enumerate(reply))
            p.append(float(torch.exp(steps) * torch.exp(logp[-1, sorted(adapter.stop_ids)]).sum()))
    p = np.array(p)
    expected, mass = adapter.weighted_confidence(Q, C, 1)
    assert expected == pytest.approx((p * np.arange(101)).sum() / p.sum(), abs=1e-3)
    assert mass == pytest.approx(p.sum(), rel=1e-4)


def test_label_tokens_must_be_single(adapter):
    with pytest.raises(ValueError):
        P.single_token_labels(adapter.tokenizer, "x", ("AB", "CD"))


def items(n=12):
    return fixture_questions(["s"], n).drop(columns="answer").assign(split="train")


def test_cache_resume_and_corruption(tmp_path):
    a, frame = fixture_adapter("t", 0, [0.5, 1.0]), items()
    extract(a, frame, tmp_path, "r", "k", 5, log=lambda *_: None)
    before, feats = load_cache(tmp_path, frame.item_id.tolist())
    (tmp_path / "shard_0001.json").unlink()  # crash before the shard was marked complete
    stats = extract(a, frame, tmp_path, "r", "k", 5, log=lambda *_: None)
    assert stats["new_rows"] == 5
    after, feats2 = load_cache(tmp_path, frame.item_id.tolist())
    assert before.equals(after) and all(np.array_equal(feats[i], feats2[i]) for i in feats)
    backwards = frame.item_id.tolist()[::-1]
    flipped, feats3 = load_cache(tmp_path, backwards)
    assert flipped.item_id.tolist() == backwards and np.array_equal(feats3[1], feats[1][::-1])

    with pytest.raises(CacheError, match="different settings"):
        extract(a, frame, tmp_path, "r", "other", 5)
    with pytest.raises(CacheError, match="incomplete"):
        load_cache(tmp_path, [*frame.item_id, "missing"])
    with open(tmp_path / "shard_0000.safetensors", "ab") as handle:
        handle.write(b"x")
    with pytest.raises(CacheError, match="checksum"):
        load_cache(tmp_path, frame.item_id.tolist())


def test_duplicate_ids_rejected(tmp_path):
    frame = items(4)
    with pytest.raises(CacheError, match="duplicate"):
        extract(None, frame.iloc[[0, 0, 1]], tmp_path, "r", "k")
