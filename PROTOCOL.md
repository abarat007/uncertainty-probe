# Protocol

Frozen before any test question was run through a model. Hashes and time: `protocol/freeze.json`.

Primary question: can a linear classifier on hidden states just before the answer rank errors better than the
model's own 0-100 confidence report, on subjects it never saw? Harder question: does it add anything beyond the
four answer scores?

Exact settings live in `configs/pilot.yaml`. The freeze records hashes of the config, code, data and models in
`protocol/`.

## Endpoints

- **Two co-primary comparisons, always reported side by side:** held-out-subject macro AUROC(probe) minus macro AUROC of
  1. **weighted confidence:** the mean of 0-100 weighted by the model's probability of giving each number (all questions);
  2. **literal confidence:** the number the model actually replies with (questions with a valid reply).

  Here y = 1 means the model was wrong. Paired 95% bootstrap interval, 2,000 draws, resampling within subject and class.
- Each co-primary interval is a separate 95% interval with no multiplicity correction. Neither result may be dropped or
  presented alone. A claim about "stated confidence" in general needs both to agree.
- **Collapse rule:** if one number makes up at least 90% of valid held-out replies, the literal comparison is labelled a
  comparison with a collapsed report, meaning roughly probe versus chance.
- **Key secondary:** probe vs max probability; combined stack vs matched output-only stack.
- All other contrasts are exploratory, controls or sensitivity checks.
- **Quality gate for the literal comparison:** at least 90% valid reports overall, at least 80% in every held-out
  subject, and at least 10 errors and 10 correct answers in every held-out subject. Otherwise: inconclusive.
  The weighted comparison needs only the class minimum.

## Changes from the original specification (all made before any test question was run)

| Change | Reason |
|---|---|
| 10 held-out subjects instead of 4; the original 4 are kept as a sensitivity subset | Simulated detectable difference falls from about 0.06-0.08 to 0.04-0.05 |
| Questions sharing a passage are kept on one side of the split | 201/204 US history and 235/237 world history questions share a passage |
| Train and validation merged (85%); layer and C chosen by grouped 5-fold CV, 3 repeats | 180 validation rows are too few: simulated AUROC error is about 0.047 |
| Output-only baseline also gets centred logits and the logit margin | Saturated probabilities alone make the baseline artificially weak |
| Weighted confidence added as a co-primary comparator | On 24 dev questions Qwen replied 100 every time and SmolLM2 23 times; found and fixed before freeze, judging prompts by reply variety only |
| Added P(False) self-check as an unsupervised baseline | A fairer "ask the model" comparison than a number that may collapse |
| Added invalid-report sensitivity analysis and 50 training resamples | The paired interval ignores both |
| One unpadded question at a time, float32 | Removes padding and precision effects; small enough to run locally |
| Greedy decoding uses a hand-written loop | Qwen's default generation config applies a repetition penalty |

Selection CV scores compare only pairs scored by the same fold's model. Near-ties (0.0001) go to smaller C, then
the earlier layer. The six added subjects were chosen for topic variety and size (at least 150 questions).

## Deviations after freeze

- 2026-12-30T03:17:31Z: Wrapped a clipped figure legend and tidied a sample-size label (affects: figure appearance only; no numbers; code 750e3cc94b58)
