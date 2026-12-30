# Do language models know when they are wrong?

A small, reproducible interpretability study. Just before a language model answers a multiple-choice question, can a
linear probe on its internal state predict that the answer will be wrong? Does it do so better than the model's own
stated confidence, on subjects the probe never saw? And does it add anything beyond the answer probabilities?

## Results

Macro AUROC on 1,446 questions from ten held-out subjects (0.5 is chance; higher is better at ranking errors):

| Method | Qwen2.5-1.5B | SmolLM2-1.7B |
|---|---|---|
| Literal stated confidence | 0.500 | 0.492 |
| Weighted stated confidence | 0.528 | 0.499 |
| Max answer probability (no training) | 0.698 | 0.643 |
| Output-only model | 0.697 | 0.650 |
| **Activation probe** | **0.687** | **0.625** |
| Combined (output + probe) | 0.701 | 0.652 |

- **The probe beats both kinds of stated confidence** in both models. Against weighted confidence: +0.159 [0.124, 0.195]
  for Qwen and +0.126 [0.085, 0.166] for SmolLM2. The literal reply had collapsed (100% identical for Qwen, 96.7% for SmolLM2), so that
  comparison is close to probe versus chance.
- **The probe did not beat the answer probabilities.** Adding it to the output features changed macro AUROC by +0.003
  [-0.004, 0.010] and +0.002 [-0.010, 0.013].

So the error signal survives subject shift, but these linear probes show no clear gain over what the output scores
already reveal. Intervals are 95% paired bootstrap intervals, conditional on the fitted models and these subjects.

Progress and next steps: [STATUS.md](STATUS.md).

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

Runs on Apple Silicon (MPS), CUDA or CPU. Question text, activations and logs stay in `data/` and `artifacts/`.

## Demo site

A static page in `site/` for exploring the saved held-out results. It runs no model.

```bash
uv run python scripts/build_site.py       # writes site/data.json from the finished run (ignored by Git)
node site/test.mjs                        # checks the page's numbers against the published ones
python3 -m http.server 4173 --directory site
```

Then open http://localhost:4173.
