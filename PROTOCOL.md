# Protocol (draft until `uncertainty freeze`)

Primary question: can a linear classifier on hidden states just before the answer rank errors better than the
model's own 0-100 confidence report, on subjects it never saw? Harder question: does it add anything beyond the
four answer scores?

Exact settings live in `configs/pilot.yaml`. The freeze records hashes of the config, code, data and models in
`protocol/`.

## Endpoints

- **Primary:** held-out-subject macro AUROC(probe) - macro AUROC(verbal risk), on questions with a valid report.
  y = 1 means the model was wrong. Paired 95% bootstrap interval, 2,000 draws, resampling within subject and class.
- **Key secondary:** probe vs max probability; combined stack vs matched output-only stack.
- All other contrasts are exploratory, controls or sensitivity checks.
- **Quality gate for a firm primary claim:** at least 90% valid reports overall, at least 80% in every held-out
  subject, and at least 10 errors and 10 correct answers in every held-out subject. Otherwise: inconclusive.

## Changes from the original specification (made before any model was run)

| Change | Reason |
|---|---|
| 10 held-out subjects instead of 4; the original 4 are kept as a sensitivity subset | Simulated detectable difference falls from about 0.06-0.08 to 0.04-0.05 |
| Questions sharing a passage are kept on one side of the split | 201/204 US history and 235/237 world history questions share a passage |
| Train and validation merged (85%); layer and C chosen by grouped 5-fold CV, 3 repeats | 180 validation rows are too few: simulated AUROC error is about 0.047 |
| Output-only baseline also gets centred logits and the logit margin | Saturated probabilities alone make the baseline artificially weak |
| Added P(False) self-check as an unsupervised baseline | A fairer "ask the model" comparison than a number that may collapse |
| Added invalid-report sensitivity analysis and 50 training resamples | The paired interval ignores both |
| One unpadded question at a time, float32 | Removes padding and precision effects; small enough to run locally |
| Greedy decoding uses a hand-written loop | Qwen's default generation config applies a repetition penalty |

Selection CV scores compare only pairs scored by the same fold's model. Near-ties (0.0001) go to smaller C, then
the earlier layer. The six added subjects were chosen for topic variety and size (at least 150 questions).

## Deviations after freeze

