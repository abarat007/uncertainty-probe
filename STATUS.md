# Status

**The pilot run is complete.** Results are in `report/results.csv` and summarised in the README.

| Stage | State |
|---|---|
| Code, splits, offline tests | Done: 51 tests pass; offline smoke run passes on fabricated data |
| Real-checkpoint smoke test (24 dev questions) | Done for both models |
| Protocol freeze | Done, with weighted and literal confidence as co-primary comparators |
| Extraction | Done locally: 2,646 questions per model, 76 minutes in total, no cost |
| Fitting | Done; permutation control explained before test labels were opened |
| Evaluation, figures | Done once; all 71 checks in `scripts/verify_artifacts.py` pass |
| Error audit, written report | Not started |

## Smoke findings (Apple M4 Max, MPS, float32)

- Hooks match the library's hidden states exactly. The final block's hook plus the final norm equals the last returned state.
- Measured speed: Qwen 0.98 s and SmolLM2 1.15 s per question, so about 2 hours in total with a 30% margin. No GPU rental needed.
- **Verbal confidence collapses.** With the specified prompt Qwen says 100 on 24/24 questions and SmolLM2 on 23/24. The
  parse-coverage gate would pass, yet the comparison would be against a near-constant score (AUROC about 0.5).
- Four prompt wordings were compared on dev questions by answer variety only, never by correctness. Two of them moved a
  model to another single number (25). Best case: Qwen still gives one number 75% of the time.
- The probability-weighted average over all integers 0-100, read from the same prompt, does vary between questions.
- Qwen's probability mass on the four letters falls to 0.05 on one maths question; the diagnostic is recorded per question.

## Next

Error audit (high-confidence errors and correct answers the probe flagged), then the written report.
