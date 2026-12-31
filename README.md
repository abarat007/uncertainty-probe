# What do uncertainty probes actually learn?

A simple classifier trained on a language model's hidden states can often predict that the model is about to answer wrongly.
It is tempting to conclude that the model "knows" it is unsure. But the classifier might only recognise questions that are
hard for any model. This project separates the two, using two small models and 1,446 questions from subjects the classifier never saw.

**[Try the interactive demo](https://uncertainty-probe.vercel.app)** (pilot results)

> **When a linear probe predicts that a language model will make a mistake, is it detecting uncertainty specific to that
> model, or recognisable characteristics of difficult questions?**

## Key findings

1. **Probes beat what the models say, not what they output.** The probe's AUROC is 0.687 for Qwen and 0.625 for SmolLM2. Stated
   confidence is near chance (0.528 and 0.499). The probability of the chosen answer does as well as the probe with no training (0.698 and 0.643).
2. **Only one probe looks model-specific.** Where exactly one model is wrong, Qwen's probe picks out Qwen's own errors
   (0.642 [0.591, 0.693]). SmolLM2's is near chance (0.512 [0.458, 0.564]).
3. **Qwen's probe treats calculations as risky, and digits are not the reason.** Spelling out numeric options (24 to
   "twenty-four") in 100 fresh questions did not lower its risk score.
4. **No clear benefit for limited review.** With room to check 20% of answers, the probe finds 168 of Qwen's 623 errors.
   Answer probability finds 182.
5. **Answers to hard numeric questions are fragile.** Reversing the option order changes the chosen answer on 66% (Qwen) and 70% (SmolLM2)
   of those 100 questions.

![Macro AUROC by method, with 95% intervals](figures/fig1_main_performance.png)

## Experimental design

- **Models:** Qwen2.5-1.5B-Instruct and SmolLM2-1.7B-Instruct, frozen.
- **Data:** custom splits of MMLU test questions. Six subjects train the probe and ten others test it. These are not standard MMLU scores.
- **Probe:** logistic regression on one hidden state, read just before the answer. It predicts whether the answer is wrong.
- **Baselines:** stated confidence, answer probability, a classifier on the answer scores, and simple text features.
- **Main metric:** macro AUROC, the chance that a wrong answer is ranked above a right one, averaged over subjects.

The pilot's protocol was fixed before any test question was run ([PROTOCOL.md](PROTOCOL.md)).

## Three extensions

| Extension | Question | Type of evidence |
|---|---|---|
| Cross-model errors | Does the probe track its own model's errors or shared difficulty? | Post hoc, analysis fixed before computing it |
| Digits to words | Does number formatting cause the high risk on numeric questions? | New experiment on fresh questions |
| Review budgets | Does the probe help when only some answers can be checked? | Post hoc simulation |

The plan, and everything added later, is in [EXTENSION_PROTOCOL.md](EXTENSION_PROTOCOL.md). All tables are in [RESULTS.md](RESULTS.md).

## Limitations

- Two small models, one probe design, multiple-choice questions only.
- The cross-model and review analyses reuse the pilot's test questions, so they need confirmation on new data.
- Predicting errors does not show that a model is aware of its uncertainty or uses it.
- Intervals treat the trained probes and the ten subjects as fixed.

## Reproduce

```bash
uv sync --frozen
uv run pytest -q                          # no downloads needed
```

The pilot, from scratch (about 7 GB of downloads, then 76 minutes on an Apple M4 Max):

```bash
uv run uncertainty prepare
uv run python scripts/download_models.py
uv run uncertainty smoke --models both
uv run uncertainty freeze
uv run uncertainty extract --model qwen --resume
uv run uncertainty extract --model smol --resume
uv run uncertainty fit
uv run uncertainty evaluate
uv run uncertainty report
uv run python scripts/verify_artifacts.py
```

The extensions, using the finished pilot run:

```bash
uv run python -m extension.pilot_summary
uv run python -m extension.exp1_cross_model
uv run python -m extension.exp2a_numeric_existing
uv run python -m extension.exp2b_items
uv run python -m extension.exp2b_run qwen
uv run python -m extension.exp2b_run smol
uv run python -m extension.exp2b_analyse
uv run python -m extension.exp3_review_budget
uv run python -m extension.exp4_leave_subject_out
uv run python -m extension.figures
uv run python -m extension.check_numbers  # every number in the documents against results/
```

A new pilot run gets a new dated folder: point `PILOT` in `extension/common.py` to it. Question text, activations and
per-question outputs stay in `data/` and `artifacts/`, outside Git.

<!---## Report and demo

- **Interactive demo of the pilot results:** [uncertainty-probe.vercel.app](https://uncertainty-probe.vercel.app)

To run the demo locally:

```bash
uv run python scripts/build_site.py       # writes site/data.json from the finished run
python3 -m http.server 4173 --directory site   # then open http://localhost:4173
```
-->

To publish a new version, deploy from `site/`. A GitHub import would miss `site/data.json`, which Git ignores:

```bash
cd site && npx vercel deploy --prod --project uncertainty-probe
```
