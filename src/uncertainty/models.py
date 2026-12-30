"""Frozen-model adapter: one question in, one decision plus confidence measurements out.

Everything runs one unpadded question at a time, so there are no padding or batch effects to rule out.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from . import prompts as P
from .hooks import ResidualCapture, layer_indices


@dataclass
class Adapter:
    name: str
    model: torch.nn.Module
    tokenizer: object
    device: str
    fractions: list[float]
    max_new_tokens: int = 12

    def __post_init__(self):
        self.model.eval()
        self.blocks = self.model.model.layers
        self.layers = layer_indices(len(self.blocks), self.fractions)
        probe = P.render(self.tokenizer, P.question_messages("x", ["1", "2", "3", "4"]))
        self.lead, self.letter_ids = P.single_token_labels(self.tokenizer, probe, P.LETTERS)
        check = self._after_answer(P.question_messages("x", ["1", "2", "3", "4"]), 0, P.SELF_CHECK)
        self.tf_lead, self.tf_ids = P.single_token_labels(self.tokenizer, check, ("True", "False"))
        ends = {self.tokenizer.eos_token_id, self.tokenizer.convert_tokens_to_ids("<|im_end|>")}
        configured = self.model.generation_config.eos_token_id
        ends |= set(configured) if isinstance(configured, list) else {configured}
        self.stop_ids = {e for e in ends if e is not None}

        self.digit_lead, self.digit_ids = P.single_token_labels(
            self.tokenizer, check, [str(d) for d in range(10)]
        )
        spelled = P.encode(self.tokenizer, check + self.digit_lead + "100")[-3:]
        assert spelled == [self.digit_ids[1], self.digit_ids[0], self.digit_ids[0]], (
            "numbers must be digit by digit"
        )

    @property
    def layer_paths(self) -> list[str]:
        return [f"model.layers.{i}" for i in self.layers]

    def _ids(self, text: str) -> torch.Tensor:
        return torch.tensor([P.encode(self.tokenizer, text)], device=self.device)

    def _after_answer(self, messages, index: int, follow: str) -> str:
        """Render the conversation with the chosen letter as the assistant turn, checking the shared prefix."""
        answer = self.lead + P.LETTERS[index]
        text = P.render(self.tokenizer, P.follow_up(messages, answer, follow))
        assert text.startswith(P.render(self.tokenizer, messages) + answer), "template rewrote the first turn"
        return text

    @torch.inference_mode()
    def decide(self, question: str, choices: list[str]) -> dict:
        """Pass A: read the four letter logits and the residual stream before any answer token exists."""
        text = P.render(self.tokenizer, P.question_messages(question, choices))
        ids = self._ids(text)
        with ResidualCapture(self.blocks, self.layers) as capture:
            logits = self.model(input_ids=ids, use_cache=False, logits_to_keep=1).logits[0, -1]
        logits = logits.to("cpu", torch.float32)
        four = logits[self.letter_ids].numpy()
        probs = torch.softmax(logits[self.letter_ids], 0).numpy()
        features = {i: capture.vectors[i].numpy() for i in self.layers}
        if not np.isfinite(four).all() or not all(np.isfinite(v).all() for v in features.values()):
            raise FloatingPointError("non-finite logits or activations")
        return {
            "prompt": text,
            "token_count": ids.shape[1],
            "predicted_index": int(np.argmax(four)),  # first maximum, so exact ties break alphabetically
            "logits": four,
            "probs": probs,
            "candidate_mass": float(torch.softmax(logits, 0)[self.letter_ids].sum()),
            "features": features,
        }

    @torch.inference_mode()
    def verbal_confidence(self, question: str, choices: list[str], index: int) -> str:
        """Pass B. Plain greedy loop: `generate` would silently apply Qwen's default repetition penalty."""
        text = self._after_answer(P.question_messages(question, choices), index, P.CONFIDENCE)
        ids, cache, new = self._ids(text), None, []
        for _ in range(self.max_new_tokens):
            out = self.model(input_ids=ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
            token = int(out.logits[0, -1].argmax())
            if token in self.stop_ids:
                break
            new.append(token)
            ids, cache = torch.tensor([[token]], device=self.device), out.past_key_values
        return self.tokenizer.decode(new, skip_special_tokens=True)

    @torch.inference_mode()
    def weighted_confidence(self, question: str, choices: list[str], index: int) -> tuple[float, float]:
        """Mean of 0-100 weighted by the probability of the model replying with each integer and then stopping.

        Same prompt as the literal report. All 101 replies share prefixes, so they are scored exactly in one pass
        as a tree: every appended digit attends to the prompt, its own earlier digits and itself, nothing else.
        Returns (expected percent, total probability of those 101 replies before renormalising).
        """
        text = (
            self._after_answer(P.question_messages(question, choices), index, P.CONFIDENCE) + self.digit_lead
        )
        prompt = P.encode(self.tokenizer, text)
        n, names = len(prompt), [str(v) for v in range(101)]
        where = {
            name: n + i for i, name in enumerate(names)
        }  # node "87" holds the digit 7 whose parent is "8"
        ids = torch.tensor([prompt + [self.digit_ids[int(name[-1])] for name in names]], device=self.device)
        allowed = torch.ones(n + 101, n + 101, dtype=torch.bool).tril()
        allowed[n:, n:] = False
        for name in names:
            for k in range(1, len(name) + 1):
                allowed[where[name], where[name[:k]]] = True
        dtype = self.model.dtype
        mask = torch.zeros(allowed.shape, dtype=dtype).masked_fill(~allowed, torch.finfo(dtype).min)
        position = torch.tensor([[*range(n), *(n + len(name) - 1 for name in names)]], device=self.device)
        logits = self.model(input_ids=ids, attention_mask=mask[None, None].to(self.device), position_ids=position,
                            use_cache=False, logits_to_keep=102).logits[0]  # fmt: skip
        logp = torch.log_softmax(logits.to("cpu", torch.float32), -1).double()  # row 0 follows the prompt
        row = {"": 0} | {name: i + 1 for i, name in enumerate(names)}
        stop = torch.logsumexp(logp[:, sorted(self.stop_ids)], -1)
        total = [
            sum(logp[row[v[:k]], self.digit_ids[int(v[k])]] for k in range(len(v))) + stop[row[v]]
            for v in names
        ]
        p = torch.exp(torch.stack(total))
        if not torch.isfinite(p).all() or p.sum() <= 0:
            raise FloatingPointError("weighted confidence is undefined")
        return float((p * torch.arange(101)).sum() / p.sum()), float(p.sum())

    @torch.inference_mode()
    def self_check(self, question: str, choices: list[str], index: int) -> tuple[float, float]:
        """Pass C: P(False) renormalised over True/False, plus the probability mass on those two tokens."""
        text = self._after_answer(P.question_messages(question, choices), index, P.SELF_CHECK)
        logits = self.model(input_ids=self._ids(text), use_cache=False, logits_to_keep=1).logits[0, -1]
        logits = logits.to("cpu", torch.float32)
        pair = torch.softmax(logits[self.tf_ids], 0)
        return float(pair[1]), float(torch.softmax(logits, 0)[self.tf_ids].sum())


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def load_adapter(name: str, lock: dict, cfg: dict, device: str | None = None) -> Adapter:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    spec, device = lock["models"][name], device or pick_device()
    dtype = getattr(torch, cfg["extract"]["dtype"])
    tokenizer = AutoTokenizer.from_pretrained(spec["repo"], revision=spec["revision"])
    model = AutoModelForCausalLM.from_pretrained(spec["repo"], revision=spec["revision"], dtype=dtype)
    return Adapter(name, model.to(device), tokenizer, device, cfg["layer_fractions"], cfg["max_new_tokens"])


def tiny_adapter(name: str, seed: int, fractions) -> Adapter:
    """Random, locally built transformer for offline tests. Its numbers mean nothing."""
    from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

    chars = [chr(i) for i in range(32, 127)] + ["\n"]
    vocab = {c: i for i, c in enumerate(chars)} | {"<unk>": len(chars)}
    core = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    core.pre_tokenizer = pre_tokenizers.Split(Regex(r"[\s\S]"), "isolated")
    core.decoder = decoders.Fuse()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=core, unk_token="<unk>", eos_token="<|im_end|>")
    tokenizer.add_special_tokens({"additional_special_tokens": ["<|im_start|>"]})
    tokenizer.add_tokens(["True", "False"])
    tokenizer.chat_template = (
        "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}"
        "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
    )
    torch.manual_seed(seed)
    config = LlamaConfig(
        vocab_size=len(tokenizer), hidden_size=32, intermediate_size=64, num_hidden_layers=4,
        num_attention_heads=4, num_key_value_heads=4, max_position_embeddings=2048,
        eos_token_id=tokenizer.eos_token_id, bos_token_id=None,
    )  # fmt: skip
    return Adapter(name, LlamaForCausalLM(config), tokenizer, "cpu", fractions)
