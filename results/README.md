# Result tables

Every number in the documents comes from these files. `y = 1` means the model was wrong, and higher scores mean more risk.

## Per-question predictions: `pilot_predictions.csv.gz`

One row per model and held-out question: 2 × 1,446 = 2,892 rows. It is enough to recompute the pilot AUROCs, the cross-model,
numeric and review analyses, and the supplementary checks:

```bash
uv run python -m extension.reproduce_analysis
```

| Column | Meaning |
|---|---|
| `question_id` | Neutral ID, `q0001` to `q1446`, the same for both models |
| `subject` | MMLU subject of the question. All ten were unseen by the probe |
| `model` | `qwen` = Qwen2.5-1.5B-Instruct, `smol` = SmolLM2-1.7B-Instruct |
| `chosen_index` | Option the model chose, 0 to 3 for A to D |
| `wrong` | 1 if the chosen option was wrong |
| `numeric_choices` | 1 if at least three of the four options begin with a number |
| `probe_risk` | Activation probe |
| `max_prob_risk` | 1 minus the probability of the chosen option |
| `weighted_confidence_risk` | 1 minus the average stated confidence, weighted by the model's own reply probabilities |
| `literal_confidence_risk` | 1 minus the confidence the model replied with |
| `p_false` | Probability of "False" when asked whether its answer was correct |
| `surface_risk` | Classifier on question length and answer letter |
| `output_only_risk` | Classifier on the answer scores |
| `output_stack_risk`, `combined_risk` | Matched pair: output-only classifier alone, and with the probe added |

- **Direction.** All scores lie between 0 and 1, and higher means more likely to be wrong. Not all of them are calibrated.
- **Missing values.** None. Every stated confidence was a valid number.
- **Precision.** Full double precision, so ties and rankings are kept.
- **Order.** IDs follow the sorted original MMLU IDs, so ties are broken as in the original analysis. They are neutral, not
  secret: `protocol/split_manifest.parquet` lists the original IDs.
- **Provenance.** Pilot run `pilot-2026-12-30-2e24e062`, written by `extension/publish_predictions.py`. Model and dataset
  revisions are in `configs/resources.lock.json`.
- **Licence.** Questions come from [MMLU](https://huggingface.co/datasets/cais/mmlu), whose card gives an MIT licence. This file
  contains no question text, options or answer key. Both models are released under Apache 2.0.
- **Version 1, SHA-256:** `3527bf3d32783cec5cd59ce80bfab4f3673d211ba9fb56601011fe0816fccc5b`

## Other files

| Files | Contents |
|---|---|
| `pilot_*` | Frozen pilot: AUROCs, differences, calibration, probe settings, training error rates, reply quality |
| `exp1_*` | Cross-model errors |
| `exp2a_*`, `exp2b_*` | Numeric questions in the pilot, and the digits-to-words experiment |
| `exp3_*` | Review budgets |
| `exp4_leave_subject_out.csv` | Qwen's probe refitted without one training subject at a time |
| `exp6_*` | Qwen's probe with 81 mathematics questions at a matched or usual error rate |
| `exp5_*` | Supplementary checks: comparison between the two probes, and overlap of review choices |
| `walkthrough.json` | Saved values for one question, used as a worked example |
