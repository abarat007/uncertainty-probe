# What Do Uncertainty Probes Actually Learn?

A linear probe on a language model's hidden states can often predict that the model is about to answer wrongly. Is it detecting something
specific to that model, or features of questions that are hard for any model? This project tests that with two small models and 1,446
questions from subjects the probe never saw. The answer matters for monitoring: a probe can look good on average while relying on cues
nobody intended.

**[Interactive demo](https://uncertainty-probe.vercel.app)** ·
**[Full results](RESULTS.md)** · **[Protocol](EXTENSION_PROTOCOL.md)** · **[Reproduce](#reproduction)**

## Main finding

Qwen's probe gave numeric questions far more risk than their error rate suggested. **Excluding mathematics from probe training reduced this
numeric risk gap by about 44%, while overall AUROC remained nearly unchanged.** Excluding any other subject did not reduce it.

![Without mathematics, the numeric risk gap falls from 40.7 to 22.6 percentile points while macro AUROC goes from 0.687 to 0.689](figures/fig6_training_ablation.png)

Two probes with nearly the same average score can treat a recognisable group of questions very differently.

**The error rate was mainly responsible, not the numbers.** Qwen got 67% of the mathematics training questions wrong. Keeping 81 of them but matching their
error rate to the other subjects shrank the gap to 3.8 points. The same number of questions at the usual error rate left it at 38.5. Overall AUROC was
0.688 both times. The probe had learned that questions like these are usually answered wrongly.

Both tests are post hoc and cover one model.

## Key results

1. **Probes predict errors, with no clear gain over the output.** The probability of the chosen answer, which needs no training, ranks errors
   about as well.
2. **Only Qwen's probe shows clear model-specific signal.** Where exactly one model is wrong, Qwen's probe finds Qwen's errors with AUROC 0.642
   [0.591, 0.693]. SmolLM2's is near chance at 0.512 [0.458, 0.564]. The difference between them depends partly on three small subjects.
3. **Digit characters are probably not the main cause of the numeric pattern.** Writing 24 as "twenty-four" in 100 fresh questions did not lower
   Qwen's risk score.
4. **The pattern comes from the probe's training labels.** See the main finding above.
5. **No clear benefit for limited review.** Checking the riskiest 20% of answers, the probe finds 168 of Qwen's 623 errors and answer
   probability finds 182. They choose quite different answers: only 136 of 289 are shared.

| Macro AUROC [95% interval] | Qwen2.5-1.5B | SmolLM2-1.7B |
|---|---|---|
| Literal stated confidence | 0.500 [0.500, 0.500] | 0.492 [0.482, 0.501] |
| Weighted stated confidence | 0.528 [0.495, 0.560] | 0.499 [0.467, 0.529] |
| Max answer probability | 0.698 [0.671, 0.726] | 0.643 [0.614, 0.671] |
| Output-only classifier | 0.697 [0.669, 0.725] | 0.650 [0.620, 0.679] |
| **Activation probe** | 0.687 [0.659, 0.714] | 0.625 [0.594, 0.653] |
| Combined classifier | 0.701 [0.673, 0.728] | 0.652 [0.622, 0.680] |

AUROC is the chance that a wrong answer is ranked as riskier than a right one. 0.5 is chance.

## Experimental design

- **Models:** Qwen2.5-1.5B-Instruct and SmolLM2-1.7B-Instruct, frozen.
- **Data:** custom splits of MMLU test questions. Six subjects train the probe and ten others test it.
- **Probe:** logistic regression on one hidden state, read just before the answer, predicting whether that answer is wrong.
- **Baselines:** stated confidence, answer probability, and a classifier on the answer scores.
- **Statistics:** AUROC within each subject, then averaged. Paired bootstrap intervals over questions, 2,000 draws.

| Part | Question | Type of evidence |
|---|---|---|
| Pilot | Do probes beat stated confidence and output scores? | Protocol frozen before testing |
| Digits to words | Do digit characters raise the risk score? | Fresh questions, plan fixed first |
| Cross-model errors | Does the probe track its own model's errors? | Post hoc |
| Review budgets | Does the probe help when few answers can be checked? | Post hoc simulation |
| Training ablation | Does mathematics training cause the numeric pattern? | Post hoc, reading rule fixed first |
| Matched error rate | Is it the content of mathematics or its error rate? | Post hoc, reading rule fixed first |
| Paired model comparison, review overlap | Do the probes differ? Do methods pick the same answers? | Supplementary, exploratory |

## Limitations

- Two small models, one benchmark, multiple-choice questions, one kind of probe.
- Most follow-up analyses reuse the pilot's test questions and need confirmation on new data.
- The cross-model test reduces shared difficulty but does not eliminate it.
- Decoding errors from activations does not show that a model uses that information or is aware of its uncertainty.
- Intervals treat the trained probes and the ten subjects as fixed.

## Reproduction

Tested with Python 3.11 and [uv](https://docs.astral.sh/uv/) on an Apple M4 Max. `uv.lock` pins all dependencies.

### Option A: recompute the analyses from saved predictions

No model, GPU or dataset download. It takes about two minutes, after installing the dependencies.

```bash
uv sync --frozen
uv run pytest -q
uv run python -m extension.reproduce_analysis
```

This rebuilds 16 tables from [`results/pilot_predictions.csv.gz`](results/README.md) and compares each with `results/`: the pilot AUROCs and
their differences, cross-model, numeric and review analyses, and both supplementary checks. Add `--out DIR` to keep the tables. It cannot
rebuild the digits-to-words experiment (needs the models) or the two training tests (need saved activations).

### Option B: run everything from scratch

About 7 GB of model downloads, 76 minutes for extraction on an M4 Max, and no paid services. A CUDA GPU or a CPU should also
work, but has not been tested.

```bash
uv run uncertainty prepare                  # data/
uv run python scripts/download_models.py
uv run uncertainty smoke --models both
uv run uncertainty freeze                   # artifacts/pilot-<date>-<hash>/
uv run uncertainty extract --model qwen --resume
uv run uncertainty extract --model smol --resume
uv run uncertainty fit
uv run uncertainty evaluate
uv run uncertainty report                   # report/
uv run python scripts/verify_artifacts.py
```

Then the extensions. They read the run named in `artifacts/ACTIVE_RUN`, or the one in `UNCERTAINTY_RUN`, and stop with an explanation if it is
incomplete or uses other settings. `results/` is reserved for the published run, so give yours its own folder:

```bash
export UNCERTAINTY_RESULTS=artifacts/my-results
uv run python -m extension.pilot_summary
uv run python -m extension.exp1_cross_model
uv run python -m extension.exp2a_numeric_existing
uv run python -m extension.exp2b_items
uv run python -m extension.exp2b_run qwen
uv run python -m extension.exp2b_run smol
uv run python -m extension.exp2b_analyse
uv run python -m extension.exp3_review_budget
uv run python -m extension.exp4_leave_subject_out
uv run python -m extension.exp5_supplementary
uv run python -m extension.exp6_matched_error_rate
```

`extension.figures` and `extension.check_numbers` then redraw the figures and check the documents' numbers.

## Repository structure

| Path | Contents |
|---|---|
| `src/uncertainty/` | Frozen pilot: data, prompts, activation capture, probes, metrics |
| `extension/` | Every analysis after the pilot, one file each |
| `results/`, `figures/` | Published tables, per-question predictions and figures |
| `configs/`, `protocol/` | Settings, pinned revisions, frozen splits and hashes |
| `tests/`, `scripts/` | Tests, artifact checks, report and site builders |
| `site/` | Interactive demo ([how it is built and deployed](site/README.md)) |

Question text, activations and model weights are not in the repository.

## Author and citation

Abhinav Barat, MS Computer Science student at Cornell University. This is an independent project, not an official Cornell project.

```bibtex
@misc{barat2026probes,
  author = {Abhinav Barat},
  title  = {What Do Uncertainty Probes Actually Learn?},
  year   = {2026},
  url    = {https://github.com/abarat007/uncertainty-probe}
}
```

Questions come from [MMLU](https://huggingface.co/datasets/cais/mmlu) (Hendrycks et al., 2021), released under the MIT licence.
