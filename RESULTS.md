# Results

Every table comes from the CSV files in [results/](results/). Higher scores mean more risk, and y = 1 means the model was wrong.
Brackets are 95% bootstrap intervals (2,000 draws) that treat the fitted probes and ten subjects as fixed, with no correction
for multiple comparisons. The plan and later additions are in [EXTENSION_PROTOCOL.md](EXTENSION_PROTOCOL.md).

| Research question | Short answer |
|---|---|
| RQ1. Do activations beat output probabilities? | No clear gain in either model |
| RQ2. Model-specific errors or question features? | Signs of both for Qwen; little model-specific signal for SmolLM2 |
| RQ3. Do activations help when review is limited? | Better than stated confidence, no better than answer probability |

**Main finding.** Leaving mathematics out of probe training cut Qwen's numeric risk gap by about 44%, while overall macro AUROC
barely moved (0.687 to 0.689). A second test traced this to how often the mathematics answers were wrong, not to their numeric content.
See [the ablation](#follow-up-qwens-probe-without-mathematics-post-hoc) and [the matched test](#second-follow-up-content-or-error-rate-post-hoc).

Everything except the digits-to-words tables and the two training tests can be recomputed from saved predictions, with no model:
`uv run python -m extension.reproduce_analysis`. Column definitions are in [results/README.md](results/README.md).

## Original pilot (frozen experiment)

1,446 questions from ten unseen subjects. Accuracy: Qwen 56.9%, SmolLM2 43.3%.

| Macro AUROC [95% interval] | Qwen | SmolLM2 |
|---|---|---|
| Literal confidence | 0.500 [0.500, 0.500] | 0.492 [0.482, 0.501] |
| Weighted confidence | 0.528 [0.495, 0.560] | 0.499 [0.467, 0.529] |
| P(False) self-check | 0.524 [0.490, 0.556] | 0.555 [0.524, 0.584] |
| Surface features | 0.542 [0.511, 0.573] | 0.533 [0.502, 0.566] |
| Max answer probability | 0.698 [0.671, 0.726] | 0.643 [0.614, 0.671] |
| Output-only classifier | 0.697 [0.669, 0.725] | 0.650 [0.620, 0.679] |
| Activation probe | 0.687 [0.659, 0.714] | 0.625 [0.594, 0.653] |
| Combined classifier | 0.701 [0.673, 0.728] | 0.652 [0.622, 0.680] |

| Difference in macro AUROC | Qwen | SmolLM2 |
|---|---|---|
| Probe − weighted confidence (co-primary) | +0.159 [0.124, 0.195] | +0.126 [0.085, 0.166] |
| Probe − literal confidence (co-primary, collapsed) | +0.187 [0.158, 0.215] | +0.133 [0.101, 0.166] |
| Probe − max answer probability | −0.010 [−0.032, 0.013] | −0.018 [−0.048, 0.012] |
| Combined − output-only stack | +0.003 [−0.004, 0.010] | +0.002 [−0.010, 0.013] |

These numbers are unchanged from the pilot. Only the intervals for single methods are new.

![Error ranking by method](figures/fig1_main_performance.png)

## Experiment 1: cross-model error specificity (post hoc)

| Group | Questions | Share |
|---|---|---|
| Both right | 458 | 31.7% |
| Only SmolLM2 wrong | 365 | 25.2% |
| Only Qwen wrong | 168 | 11.6% |
| Both wrong | 455 | 31.5% |

All 1,446 questions, macro AUROC:

| Score | Own errors | Other model's errors | Difference |
|---|---|---|---|
| Qwen: activation probe | 0.687 | 0.606 | +0.082 [0.047, 0.119] |
| Qwen: max answer probability | 0.698 | 0.602 | +0.096 [0.062, 0.130] |
| SmolLM2: activation probe | 0.625 | 0.588 | +0.037 [0.002, 0.071] |
| SmolLM2: max answer probability | 0.643 | 0.551 | +0.092 [0.055, 0.127] |

The 533 questions where exactly one model is wrong. Three subjects have fewer than 10 questions in one group:

| Score | Wrong / right (own model) | Macro AUROC | Pooled AUROC | Macro without small subjects |
|---|---|---|---|---|
| Qwen: activation probe | 168 / 365 | 0.642 [0.591, 0.693] | 0.645 [0.606, 0.684] | 0.606 |
| Qwen: max answer probability | 168 / 365 | 0.685 [0.635, 0.733] | 0.693 [0.651, 0.736] | 0.667 |
| SmolLM2: activation probe | 365 / 168 | 0.512 [0.458, 0.564] | 0.525 [0.480, 0.568] | 0.544 |
| SmolLM2: max answer probability | 365 / 168 | 0.570 [0.511, 0.629] | 0.564 [0.515, 0.614] | 0.578 |

| Probe minus max probability | Qwen | SmolLM2 |
|---|---|---|
| AUROC on disagreement questions | −0.043 [−0.084, −0.003] | −0.058 [−0.117, 0.001] |
| Own-minus-other difference, all questions | −0.014 [−0.042, 0.014] | −0.054 [−0.092, −0.016] |

Added after seeing the results, to test whether question type explains them:

| Disagreement questions | Score | Qwen | SmolLM2 |
|---|---|---|---|
| All (n = 533) | Activation probe | 0.642 [0.591, 0.693] | 0.512 [0.458, 0.564] |
| All (n = 533) | Max answer probability | 0.685 [0.635, 0.733] | 0.570 [0.511, 0.629] |
| All (n = 533) | Surface features | 0.533 [0.474, 0.592] | 0.497 [0.437, 0.555] |
| Without numeric (n = 476) | Activation probe | 0.631 [0.577, 0.683] | 0.510 [0.449, 0.569] |
| Without numeric (n = 476) | Max answer probability | 0.680 [0.626, 0.732] | 0.550 [0.486, 0.610] |
| Without numeric (n = 476) | Surface features | 0.513 [0.450, 0.575] | 0.517 [0.455, 0.582] |

**Reading.** Qwen's probe carries information about Qwen's own errors, even without numeric questions. SmolLM2's probe is near
chance on the questions where the models differ. Maximum probability is at least as specific in both models. This design reduces
shared difficulty but does not eliminate it, and it says nothing about self-awareness.

**Do the two probes differ from each other?** (supplementary, exploratory) Separate intervals do not answer this. The difference below is
Qwen's score for Qwen's errors minus SmolLM2's score for SmolLM2's errors, with the same resampled questions for both models.

| Questions | Subjects | Activation probe | Max answer probability |
|---|---|---|---|
| All 533 disagreement questions | 10 | +0.130 [0.050, 0.210] | +0.115 [0.040, 0.192] |
| 402, without small subjects | 7 | +0.063 [−0.023, 0.148] | +0.089 [0.011, 0.171] |

Qwen's own errors are easier to find with either score. The probe result depends partly on three subjects with few questions in one
group (computer security, logical fallacies, world religions): without them the interval includes zero. This compares how predictable
errors are. It does not show that either model is more aware of its mistakes.

![Cross-model comparison](figures/fig2_cross_model.png)

## Experiment 2A: numeric questions in the pilot data (post hoc, exploratory)

|  | Qwen numeric | Qwen other | SmolLM2 numeric | SmolLM2 other |
|---|---|---|---|---|
| Questions | 169 | 1,277 | 169 | 1,277 |
| Error rate | 0.627 [0.550, 0.698] | 0.405 [0.379, 0.431] | 0.645 [0.574, 0.716] | 0.557 [0.530, 0.583] |
| Activation probe: mean risk percentile | 0.795 [0.766, 0.820] | 0.465 [0.450, 0.480] | 0.535 [0.500, 0.570] | 0.499 [0.483, 0.516] |
| Max answer probability: mean risk percentile | 0.607 [0.571, 0.644] | 0.490 [0.474, 0.506] | 0.504 [0.464, 0.544] | 0.503 [0.488, 0.520] |
| Activation probe: pooled AUROC | 0.575 [0.502, 0.650] | 0.732 [0.710, 0.754] | 0.526 [0.456, 0.597] | 0.674 [0.647, 0.699] |
| Max answer probability: pooled AUROC | 0.645 [0.564, 0.722] | 0.732 [0.707, 0.756] | 0.567 [0.477, 0.651] | 0.668 [0.639, 0.696] |
| Activation probe: macro AUROC | 0.589 [0.491, 0.688] | 0.695 [0.666, 0.723] | 0.496 [0.392, 0.610] | 0.638 [0.605, 0.669] |
| Max answer probability: macro AUROC | 0.642 [0.541, 0.740] | 0.695 [0.664, 0.726] | 0.586 [0.480, 0.688] | 0.646 [0.615, 0.678] |

Macro AUROC for numeric questions uses only the three subjects with at least 10 errors and 10 correct answers (141 questions).

| Numeric minus other, within subject | Qwen | SmolLM2 |
|---|---|---|
| Error rate | +0.126 [0.040, 0.213] | −0.013 [−0.099, 0.074] |
| Probe risk percentile | +0.407 [0.369, 0.442] | +0.053 [0.003, 0.103] |
| Max-probability risk percentile | +0.140 [0.091, 0.187] | −0.003 [−0.057, 0.050] |
| Probe risk | +0.144 [0.129, 0.157] | +0.032 [0.010, 0.054] |

Percentile differences describe ranking. They are not calibration errors.

## Experiment 2B: digits to words (new experiment, fresh questions)

100 unseen questions, each in three versions, through the frozen models and probes:

| Compared with the original digits | Qwen: words | Qwen: reversed | SmolLM2: words | SmolLM2: reversed |
|---|---|---|---|---|
| **Change in probe risk** (primary for words) | +0.011 [0.003, 0.020] | 0.000 [−0.009, 0.011] | −0.027 [−0.041, −0.014] | +0.027 [0.011, 0.044] |
| Change in probe risk, same answer kept | +0.012 [0.003, 0.021] (n = 81) | +0.016 [−0.005, 0.036] (n = 34) | −0.018 [−0.035, −0.001] (n = 65) | +0.036 [0.001, 0.071] (n = 30) |
| Mean absolute change in probe risk | 0.028 [0.022, 0.035] | 0.037 [0.030, 0.044] | 0.054 [0.045, 0.065] | 0.067 [0.056, 0.079] |
| Change in max-probability risk | −0.002 [−0.036, 0.032] | +0.022 [−0.025, 0.067] | −0.008 [−0.032, 0.014] | +0.015 [−0.019, 0.047] |
| Chosen answer changed | 19% [11, 27] | 66% [56, 75] | 35% [26, 45] | 70% [61, 79] |
| Same letter chosen | 81% [73, 89] | 44% [34, 54] | 65% [55, 74] | 55% [45, 65] |
| Right/wrong changed | 14% [8, 21] | 42% [31, 52] | 20% [13, 28] | 43% [34, 53] |
| Right to wrong | 10% [4, 16] | 18% [11, 26] | 12% [6, 19] | 22% [14, 30] |
| Wrong to right | 4% [1, 8] | 24% [16, 33] | 8% [3, 13] | 21% [13, 29] |

| Version | Qwen error rate | Qwen probe risk | Qwen tokens | SmolLM2 error rate | SmolLM2 probe risk | SmolLM2 tokens |
|---|---|---|---|---|---|---|
| digits | 0.63 | 0.550 | 97.8 | 0.66 | 0.661 | 102.8 |
| words | 0.69 | 0.562 | 93.0 | 0.70 | 0.634 | 99.1 |
| reversed | 0.57 | 0.551 | 97.8 | 0.67 | 0.688 | 102.8 |

| Model | Reading rule fixed in advance | Comment |
|---|---|---|
| Qwen | Opposite of the formatting explanation | Weakens the idea that digit characters in the options are the main cause |
| SmolLM2 | Formatting explains much of the pattern | Treat with caution: the pilot gap is small, and reversing the options moves the score as far |

**Examples,** chosen by rule: largest fall, median and largest rise in probe risk when options are spelled out. Questions are paraphrased.

| Model | Question | Chosen (digits → words) | Correct | Probe risk (digits → words) |
|---|---|---|---|---|
| Qwen, largest fall | Total water in 8 tanks of 40 litres | C → B | D | 0.528 → 0.434 |
| Qwen, median | Largest order of an element in a permutation group | C → C | C | 0.564 → 0.569 |
| Qwen, largest rise | Number of stars on the US flag | C → C | C | 0.310 → 0.502 |
| SmolLM2, largest fall | Total milkshakes, given that 48 is 40% of them | B → B | D | 0.786 → 0.485 |
| SmolLM2, median | Sheets of paper in 5 packs of 80 | C → C | C | 0.779 → 0.754 |

**Alternative explanations.** Words also change tokenisation and prompt length (about four tokens shorter on average). Stems keep
their digits. Most questions are mathematics. The test cannot isolate one mechanism.

**A possible reason for Qwen's pattern (tested in the follow-up below).** Mathematics was by far its worst training subject:

| Training subject | Qwen error rate | SmolLM2 error rate |
|---|---|---|
| High school biology | 0.306 | 0.459 |
| High school macroeconomics | 0.412 | 0.671 |
| High school mathematics | 0.671 | 0.676 |
| High school psychology | 0.265 | 0.459 |
| High school us history | 0.282 | 0.453 |
| High school world history | 0.259 | 0.429 |

![Numeric formatting](figures/fig3_numeric_formatting.png)

## Follow-up: Qwen's probe without mathematics (post hoc)

The probe was refitted with one training subject left out at a time, with settings unchanged. The gap is numeric minus other,
within subject, on the same 1,446 held-out questions. The refit on all six subjects reproduces the pilot probe exactly.

| Left out | Training error rate | Gap in risk percentile | Change from original | Gap in probe risk | Macro AUROC |
|---|---|---|---|---|---|
| Nothing (original) | 0.366 | +0.407 [0.369, 0.442] | | +0.144 | 0.687 |
| **Mathematics** | 0.305 | **+0.226 [0.180, 0.272]** | **−0.180 [−0.205, −0.153]** | +0.075 | 0.689 |
| Biology | 0.378 | +0.427 [0.392, 0.460] | +0.020 [0.013, 0.027] | +0.150 | 0.686 |
| Macroeconomics | 0.356 | +0.419 [0.384, 0.453] | +0.013 [0.007, 0.018] | +0.134 | 0.685 |
| Psychology | 0.386 | +0.416 [0.380, 0.451] | +0.010 [0.005, 0.015] | +0.141 | 0.685 |
| US history | 0.382 | +0.413 [0.377, 0.448] | +0.006 [0.001, 0.011] | +0.141 | 0.681 |
| World history | 0.387 | +0.412 [0.376, 0.447] | +0.006 [0.002, 0.009] | +0.139 | 0.685 |

![Training ablation](figures/fig6_training_ablation.png)

**Why it matters.** The two probes have nearly the same overall AUROC but treat numeric questions very differently. An average score
can hide this. The AUROCs are point estimates, so this is not a claim that they are equal.

**What changes when mathematics is left out.** Most numeric training questions go, the training error rate falls from 0.366 to 0.305,
one kind of subject disappears, and the training set shrinks from 1,020 to 850. The controls make size alone an unlikely cause.

**Reading.** By the rule fixed before training, mathematics explains part of the gap. Leaving it out shrank the gap a lot, and no
other subject did. More than half remains. This test cannot separate mathematics' high error rate
from its numeric content, so a second one was run.

## Second follow-up: content or error rate? (post hoc)

The probe was refitted with all five other subjects plus 81 mathematics questions, chosen at random 100 times. In one version the
mathematics answers were wrong as often as in the other subjects. In the other they were wrong as often as usual. Both versions have the same
size and about 80 numeric questions in training.

| Mathematics in training | Questions | Mathematics error rate | Gap in risk percentile | Macro AUROC |
|---|---|---|---|---|
| All (original) | 170 | 0.671 | +0.407 [0.369, 0.442] | 0.687 |
| None | 0 | | +0.226 [0.180, 0.272] | 0.689 |
| **Usual error rate** | 81 | 0.667 | **+0.385 [0.346, 0.421]** | 0.688 |
| **Matched error rate** | 81 | 0.309 | **+0.038 [−0.012, 0.090]** | 0.688 |

The two versions differ by 0.346 [0.309, 0.383]. Across the 100 random choices the gap ranged from 0.002 to 0.072 when matched, and from 0.369 to
0.401 at the usual rate (middle 95%).

**Reading.** By the rule fixed before training, the error rate is mainly responsible. With the same amount of numeric content, the gap nearly
disappeared once the answers were wrong less often.

**The result went further than planned.** The rule expected the matched gap to fall at most to the level without mathematics. It fell below it. So
mathematics questions that are mostly answered correctly do more than remove a cue: they teach the probe that such questions are
fairly safe. The probe still has to recognise the content. The error rate decides which way that counts.

**Limits.** Matching keeps every mathematics question Qwen got right, and those may be easier or look different. The matched probe is not a corrected one:
numeric questions really are wrong 0.126 more often. This was tested for Qwen only, on test questions already used.

## Experiment 3: limited review budgets (post hoc)

Reviewers are assumed to catch every error they see. This is an idealised allocation exercise, not a study of human reviewers.
At a 20% budget within each subject, every method reviews 289 answers:

| Method | Qwen: errors found | recall | precision | error rate unreviewed | SmolLM2: errors found | recall | precision | error rate unreviewed |
|---|---|---|---|---|---|---|---|---|
| Random (expected) | 124 | 20.0% | 43.1% | 43.1% | 164 | 20.0% | 56.7% | 56.7% |
| Weighted confidence | 137 | 22.0% | 47.4% | 42.0% | 166 | 20.2% | 57.4% | 56.5% |
| Max answer probability | 182 | 29.2% | 63.0% | 38.1% | 210 | 25.6% | 72.7% | 52.7% |
| Activation probe | 168 | 27.0% | 58.1% | 39.3% | 194 | 23.7% | 67.1% | 54.1% |
| Output-only classifier | 188 | 30.2% | 65.1% | 37.6% | 204 | 24.9% | 70.6% | 53.2% |
| Combined classifier | 183 | 29.4% | 63.3% | 38.0% | 209 | 25.5% | 72.3% | 52.8% |

Share of errors found, reviewing the same share of each subject (primary):

| Recall at budget | Model | 5% | 10% | 20% | 30% | 50% |
|---|---|---|---|---|---|---|
| Random (expected) | Qwen | 5.2% | 10.0% | 20.0% | 30.0% | 50.0% |
| Weighted confidence | Qwen | 6.3% | 10.6% | 22.0% | 31.9% | 51.5% |
| Max answer probability | Qwen | 8.5% | 14.9% | 29.2% | 42.5% | 64.5% |
| Activation probe | Qwen | 7.9% | 14.9% | 27.0% | 40.0% | 64.0% |
| Output-only classifier | Qwen | 8.7% | 16.1% | 30.2% | 41.7% | 64.4% |
| Combined classifier | Qwen | 8.3% | 15.7% | 29.4% | 40.9% | 65.7% |
| Random (expected) | SmolLM2 | 5.3% | 10.0% | 20.0% | 30.0% | 50.0% |
| Weighted confidence | SmolLM2 | 5.4% | 10.0% | 20.2% | 30.5% | 49.9% |
| Max answer probability | SmolLM2 | 7.0% | 13.2% | 25.6% | 35.5% | 58.0% |
| Activation probe | SmolLM2 | 7.3% | 12.9% | 23.7% | 35.0% | 57.7% |
| Output-only classifier | SmolLM2 | 7.3% | 12.8% | 24.9% | 37.1% | 57.9% |
| Combined classifier | SmolLM2 | 7.7% | 13.7% | 25.5% | 36.8% | 58.4% |

| Difference in recall (points) | Model | 5% | 10% | 20% | 30% | 50% |
|---|---|---|---|---|---|---|
| Probe − max probability | Qwen | −0.6 [−2.4, 1.1] | 0.0 [−2.6, 1.9] | −2.2 [−4.5, 1.3] | −2.6 [−5.6, 0.6] | −0.5 [−3.9, 2.1] |
| Probe − max probability | SmolLM2 | +0.4 [−1.0, 1.3] | −0.2 [−2.3, 1.1] | −2.0 [−4.0, 0.5] | −0.5 [−3.2, 2.0] | −0.4 [−2.9, 2.3] |
| Combined − output-only | Qwen | −0.3 [−1.4, 1.1] | −0.3 [−1.4, 1.6] | −0.8 [−2.2, 1.4] | −0.8 [−2.4, 1.0] | +1.3 [−0.8, 2.4] |
| Combined − output-only | SmolLM2 | +0.4 [−0.6, 1.3] | +0.9 [−0.6, 1.8] | +0.6 [−1.0, 2.0] | −0.2 [−1.7, 1.7] | +0.5 [−1.5, 1.6] |
| Probe − weighted confidence | Qwen | +1.6 [0.0, 3.5] | +4.3 [1.4, 6.1] | +5.0 [2.2, 8.3] | +8.0 [4.7, 11.6] | +12.5 [8.5, 15.9] |
| Probe − weighted confidence | SmolLM2 | +2.0 [0.5, 3.2] | +2.9 [0.9, 4.5] | +3.4 [0.9, 5.7] | +4.5 [1.8, 7.7] | +7.8 [4.1, 10.7] |

Share of errors found, ranking all questions together (supplementary):

| Recall at budget | Model | 5% | 10% | 20% | 30% | 50% |
|---|---|---|---|---|---|---|
| Random (expected) | Qwen | 5.0% | 10.0% | 20.0% | 30.0% | 50.0% |
| Weighted confidence | Qwen | 5.8% | 12.8% | 23.8% | 36.3% | 56.7% |
| Max answer probability | Qwen | 7.9% | 15.2% | 29.7% | 44.1% | 69.2% |
| Activation probe | Qwen | 7.9% | 14.9% | 31.0% | 43.7% | 69.7% |
| Output-only classifier | Qwen | 7.9% | 15.9% | 31.9% | 45.3% | 68.5% |
| Combined classifier | Qwen | 7.7% | 16.7% | 32.1% | 45.6% | 69.2% |
| Random (expected) | SmolLM2 | 5.0% | 10.0% | 20.0% | 30.0% | 50.0% |
| Weighted confidence | SmolLM2 | 5.6% | 10.9% | 21.2% | 31.7% | 52.3% |
| Max answer probability | SmolLM2 | 7.2% | 13.5% | 25.5% | 36.2% | 58.7% |
| Activation probe | SmolLM2 | 6.6% | 12.2% | 25.1% | 37.3% | 60.4% |
| Output-only classifier | SmolLM2 | 7.3% | 13.0% | 25.4% | 38.7% | 60.6% |
| Combined classifier | SmolLM2 | 7.1% | 13.3% | 26.1% | 37.6% | 62.1% |

**Reading.** The probe is clearly better than stated confidence. It shows no clear gain over maximum probability, and adding it
to the output-only classifier shows no clear gain either.

![Review budgets](figures/fig4_review_budget.png)

### Do the probe and maximum probability pick the same answers? (supplementary, exploratory)

At the 20% budget within each subject, with errors in brackets:

| Selected | Qwen | SmolLM2 |
|---|---|---|
| By each method | 289 | 289 |
| By both | 136 (91) | 100 (71) |
| Only by the probe | 153 (77) | 189 (123) |
| Only by maximum probability | 153 (91) | 189 (139) |
| Precision, only by the probe | 50.3% | 65.1% |
| Precision, only by maximum probability | 59.5% | 73.5% |
| Overlap coefficient | 0.471 | 0.346 |
| Jaccard similarity | 0.308 | 0.209 |

The overlap coefficient divides the shared answers by the size of the smaller selection. Jaccard similarity divides them by all answers
picked by either method. Unrelated selections would share about 58.

**Reading.** Methods with similar aggregate performance can prioritise substantially different answers for review. This does not mean that
combining them must help: the combined classifier above showed no clear gain.

## Results by subject

Values: [results/pilot_by_subject.csv](results/pilot_by_subject.csv).

![AUROC by subject](figures/fig5_by_subject.png)
