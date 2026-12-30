# Do language models know when they are wrong?

A small, reproducible interpretability study. Just before a language model answers a multiple-choice question, can a
linear probe on its internal state predict that the answer will be wrong? Does it do so better than the model's own
stated confidence, on subjects the probe never saw? And does it add anything beyond the answer probabilities?

**Status:** see [STATUS.md](STATUS.md). No results are reported until the protocol is frozen and the full run is done.

## Design in brief

- Models: Qwen2.5-1.5B-Instruct (primary) and SmolLM2-1.7B-Instruct (replication), both frozen.
- Data: custom splits of MMLU test questions. Six source subjects train the probe; ten others test it. These are not
  standard MMLU benchmark scores.
- Each question gets three separate passes: the A-D choice with activations, a 0-100 confidence report, and a
  True/False self-check.
- [PROTOCOL.md](PROTOCOL.md) lists the endpoints, quality gates and every change from the original plan.

A probe that works shows that error-related information is linearly decodable. It does not show awareness or that
the model uses that information.

## Quickstart

```bash
uv sync --frozen
uv run ruff check .
uv run pytest -q -n 4 -m "not integration"
uv run uncertainty smoke --offline        # full pipeline on fabricated data, no downloads
```

## Full run

```bash
uv run uncertainty prepare                # pinned data, splits, leakage checks
uv run python scripts/download_models.py  # about 7 GB
uv run uncertainty smoke --models both    # audit on 24 dev questions
uv run uncertainty freeze
uv run uncertainty extract --model qwen --resume
uv run uncertainty extract --model smol --resume
uv run uncertainty fit
uv run uncertainty evaluate
uv run uncertainty report                 # needs only saved files
uv run python scripts/verify_artifacts.py
```

Runs on Apple Silicon (MPS), CUDA or CPU. Question text, activations and logs stay in `data/` and `artifacts/`,
which Git ignores.
