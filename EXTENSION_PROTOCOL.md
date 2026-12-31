# Extension protocol

Written after the pilot was finished and before any result below was computed. The pilot protocol
([PROTOCOL.md](PROTOCOL.md)), its code, fitted probes, cached activations and predictions are not changed. New code is
in `extension/`, per-question outputs in `artifacts/extension/` (local only), and aggregates in `results/` and `figures/`.

**Question.** When a linear probe predicts that a language model will make a mistake, is it detecting uncertainty
specific to that model, or recognisable characteristics of difficult questions?

## What kind of evidence each part is

| Part | Status |
|---|---|
| Pilot (RQ1) | **Original frozen experiment.** Protocol fixed before any test question was run |
| Experiment 1, cross-model | **Post hoc.** Analysis fixed here before it was computed, but on test data already used in the pilot |
| Experiment 2A, numeric subgroups | **Post hoc and exploratory.** The pattern was found in these same questions |
| Experiment 2B, digits to words | **New experiment.** Fresh questions, analysis fixed here before any model saw them |
| Experiment 3, review budgets | **Post hoc.** The 20% budget had already been seen in the error audit and the demo |

Nothing here is preregistered: the plan sits in this repository's own history, not with an outside registry.

## Conventions

- y = 1 means the model was wrong. Higher scores mean more risk. Probe scores of the two models are never compared directly.
- Macro AUROC averages per-subject AUROCs, as in the pilot. A subject counts only if it has both classes.
- Intervals are 95% percentile bootstrap intervals with 2,000 draws and the pilot's seed. They treat the fitted probes and
  the ten subjects as fixed. There is no correction for multiple comparisons.
- Any group with fewer than 10 errors or 10 correct answers is labelled small.

## Experiment 1: is the probe specific to its own model? (RQ2)

Both models answered the same 1,446 questions. Match by question ID and check that text, options, gold answer and split agree.

1. **Four groups:** both right, only Qwen wrong, only SmolLM2 wrong, both wrong.
2. **Own versus other:** each probe's macro AUROC for its own model's errors, for the other model's errors, and the
   difference. Bootstrap resamples questions within subject and group.
3. **Main analysis, disagreement questions only:** does each probe give higher risk where its own model is the one that
   is wrong? Macro AUROC, bootstrap within subject and group. Pooled AUROC is a check, because groups are small.
4. Repeat all of it for maximum answer probability, and report probe minus maximum probability.

**Reading it.** On disagreement questions the two models' error labels are exact opposites. A score that only tracked
difficulty shared by both models would sit near 0.5. Above 0.5 is evidence of model-specific information. It is not proof:
question type can still favour one model, and it says nothing about self-awareness.

## Experiment 2A: numeric questions in the pilot data (RQ2)

Numeric means at least three of four options start with a number (`scripts/audit_patterns_rules.py`). For numeric and
other questions, per model: count, error rate, mean risk percentile within subject, and pooled and macro AUROC for the probe
and maximum probability. Macro AUROC uses subjects with at least 10 errors and 10 correct answers in the group. The
within-subject differences follow the earlier audit. Percentile differences are about ranking, not calibration.

## Experiment 2B: does writing 24 as "twenty-four" change the probe? (RQ2)

**Questions.** MMLU test questions never run in this project, from subjects the probe was not trained on.
- Include: all four options are bare whole numbers from 0 to 999.
- Exclude by rule: probe-training subjects, pilot questions and near copies, and stems where the written form or a date may
  matter (digits, rounding, place value, bases, decimals, years, program output).
- Exclude by hand, before any model run: numbers used as labels or code values. Listed with reasons in
  `extension/exp2b_manual_exclusions.json`.
- From what remains, take 100 in a seeded hash order. IDs: `results/exp2b_item_ids.csv`.

**Three versions of each question,** through the frozen models and frozen probes with the pilot's prompt:
digits (original); words (each option spelled out, same order); reversed (digits, options in reverse order, answer key
remapped). Question stems never change. Reversal is a yardstick for how much a change that should not matter moves the scores.

**Primary comparison, per model:** mean paired change in probe risk, words minus digits. Bootstrap over questions.
The formatting explanation predicts a negative change: fewer digits, less risk.

**Secondary:** the same change in log-odds; change in maximum answer probability; share of questions where the chosen option
changes, by content; share where correctness changes; the primary comparison only where the answer stays the same; all of
these for reversal; mean absolute change for words against reversal.

**Size.** The change is compared with the pilot gap: the within-subject difference in probe risk between numeric and other
questions. Reading rule, fixed now:

| Result | Reading |
|---|---|
| Interval below 0, change at least half the gap | Digit formatting of options explains much of the pattern |
| Interval below 0, change under half the gap | Formatting contributes, but most of the pattern is something else |
| Interval includes 0 | No clear effect of option formatting |
| Interval above 0 | Opposite of the formatting explanation |

**Known limits.** Words also change token count and sequence length. Stems keep their digits, so only option formatting is
tested. Most questions are mathematics.

## Experiment 3: errors found under a limited review budget (RQ3)

Budgets of 5, 10, 20, 30 and 50%. Methods: random (expected value), weighted confidence, maximum probability, probe,
output-only classifier, combined classifier. Main version reviews the same share of each subject (rounded per subject, ties by
question ID); the supplementary version ranks all questions together. Report reviewed, errors found, recall, precision, and
error rate among unreviewed answers. Paired bootstrap within subject and class for probe minus maximum probability and
combined minus output-only recall.

Reviewers are assumed to catch every error they see. This is an idealised allocation exercise, not a measurement of human
reviewers.

## Follow-up: retraining Qwen's probe without mathematics (RQ2)

Written after Experiments 1 to 3 and before any probe below was trained. Post hoc: it reuses the pilot's held-out questions,
and the idea came from Experiment 2.

- **Question.** Does Qwen's probe rank numeric questions as risky because mathematics was its worst training subject?
- **Training.** Refit on the training rows of five subjects (850 of 1,020 questions). Block, penalty and all other settings
  stay as frozen in the pilot. First, refit on all six subjects and confirm that the saved probe's scores are reproduced.
- **Controls.** Five more refits, each leaving out one other subject, which removes the same number of questions.
- **Main measure.** Numeric minus other gap in risk percentile, within subject, on the 1,446 held-out questions, computed as
  in Experiment 2A (pilot value +0.407). Percentiles are used because leaving out mathematics lowers the training error rate.
- **Interval.** Paired bootstrap within subject for the change from the original gap, with the fitted probes held fixed.
- **Secondary.** The gap in probe risk (pilot value +0.144) and macro AUROC on all held-out questions.

| Result | Reading |
|---|---|
| Gap at most half its original size, and smaller than in all five controls | Supports the mathematics explanation |
| Smaller than the original and all five controls, but more than half remains | Mathematics explains part of it |
| Anything else | Explanation not supported |

Leaving out mathematics removes both its high error rate and its numeric content, so this cannot say which one matters.

## Second follow-up: mathematics with a matched error rate (RQ2)

Written after every result above was known and before any probe below was trained. Post hoc: it reuses the same held-out questions. Only
training labels were counted beforehand.

- **Question.** Leaving out mathematics shrank Qwen's numeric gap. Was that because mathematics answers are often wrong (114 of 170), or
  because of what the questions contain?
- **Training sets.** All 850 questions from the other five subjects (259 wrong, 30.5%), plus 81 mathematics questions:
  - *Matched:* all 56 right answers and 25 random wrong ones, so 30.9% are wrong.
  - *Usual:* 27 random right and 54 random wrong answers, so 66.7% are wrong, as in the full subject (67.1%).
  Both sets have the same size and the same amount of mathematics. They differ in the error rate.
- **Repeats.** 100 random draws of each set, pilot seed. Block, penalty and all other settings stay frozen. The refits on all subjects and
  without mathematics must first reproduce the earlier results.
- **Main measure.** The numeric gap in risk percentile, as in the first follow-up. Percentiles are averaged over the 100 draws. D is the usual
  gap minus the matched gap. T is the usual gap minus the gap without mathematics. Share = D / T.
- **Interval.** Paired bootstrap of held-out questions within subject, with the refits held fixed. The spread over draws is reported separately.
- **Secondary.** Macro AUROC on all held-out questions.

| Result | Reading |
|---|---|
| Interval for T includes zero | Inconclusive: 81 questions are too few to recreate the effect |
| Interval for D excludes zero, D is positive and the share is at least two thirds | The error rate is mainly responsible |
| Interval for D includes zero, D is negative, or the share is at most one third | The error rate is not the main reason, which points to content |
| Anything else | Both contribute |

"Content" here means everything about the mathematics questions other than their error rate, not only their numbers. Matching also changes which
questions remain: those Qwen gets right may be easier or look different.

## Supplementary checks (exploratory)

Written after every result above was known, and before the code below was run. Rough values from an outside calculation had
been seen for both, so neither is a prediction. No model is run and nothing is trained.

**A. Do the two probes differ in how well they find their own model's errors?** Separate intervals for two models do not test
their difference. On the 533 disagreement questions, take macro AUROC of Qwen's probe for Qwen's errors minus macro AUROC of
SmolLM2's probe for SmolLM2's errors. Each bootstrap draw uses the same resampled questions for both models, resampled within
subject and disagreement group (2,000 draws, pilot seed). Subjects count only if both groups are present. Repeat without the
subjects that have fewer than 10 questions in a group, and for maximum answer probability as context.

**B. Do the probe and maximum probability pick the same answers to review?** At the 20% within-subject budget, using the
ranking, rounding and tie rules of Experiment 3, count answers chosen by both and by only one, and the errors in each part.
With P and M the two selections, overlap coefficient = |P and M| / min(|P|, |M|) and Jaccard similarity = |P and M| / |P or M|.
For reference, also report the overlap expected if the two selections were unrelated within each subject.

## Deviations

Added after the results above had been seen. None replaces a planned analysis.

- **Experiment 1, question type check.** Qwen's probe ranked its own errors above chance on disagreement questions. Numeric
  questions are harder for Qwen only, so question type could have caused that. The analysis was repeated without numeric
  questions, on numeric questions alone, and for the pilot's surface control. Output: `results/exp1_question_type_check.csv`.
- **Experiment 2B, letter kept.** Reversing the options changed far more answers than expected, so the share of questions
  where the model kept the same letter was added.
- **Experiment 2B, examples.** Chosen by rule: largest fall, median and largest rise in probe risk after spelling out.
- **Pilot table.** Intervals for each method's own AUROC were added for the report. The AUROCs match the pilot exactly.
- **Training error rates.** `results/pilot_training_errors.csv` was added to interpret Experiment 2. It uses training labels only.
- **Presentation and reproduction.** Figures were redrawn with new colours, a figure of the training ablation was added, and per-question
  predictions, calibration and probe selection were published in `results/`. No existing result changed.
- **Finding the pilot run.** The analyses used a fixed folder name. They now read it from a setting and check the run before using it.
