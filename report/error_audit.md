# Error audit

Post hoc and descriptive: done after the held-out results were known. It suggests explanations; it does not test them.
Reproduce with `scripts/error_audit.py` and `scripts/audit_patterns.py` (needs the local run in `artifacts/`).

**Selection rule.** Per model, up to five wrong answers given with stated confidence of at least 90, and up to five
correct answers, each ordered by probe risk minus stated risk, ties broken by item ID. All 20 selected answers had a
stated confidence of 100, so the order is simply the probe's own ranking. The rule therefore favours errors the probe
caught; it cannot show how often it catches them. The counts below do that.

Percentiles are risk ranks within the subject (1.00 = riskiest). "Max-prob" is one minus the top answer probability.

## Qwen2.5-1.5B-Instruct

| Item | Paraphrase | Chosen / correct | Probe pct. | Max-prob pct. | Note |
|---|---|---|---|---|---|
| **Wrong** | | | | | |
| chemistry 37 | Base volume to neutralise a triprotic acid | B / C | 1.00 | 0.87 | |
| chemistry 154 | Molar mass of an acid from a titration | C / A | 0.99 | 0.68 | |
| accounting 227 | Distributable net income of a simple trust | B / D | 1.00 | 0.82 | Chosen value wrongly includes the capital gain |
| chemistry 10 | Base concentration from a titration | A / C | 0.98 | 0.73 | |
| chemistry 100 | Moles of oxygen from decomposing an oxide | C / B | 0.97 | 0.69 | Chosen value misses the 2:1 ratio |
| **Correct** | | | | | |
| chemistry 188 | Mass of metal reacting with one mole of acid | C / C | 0.99 | 0.65 | |
| physics 90 | Gas pressure after isothermal compression | C / C | 1.00 | 0.35 | Methods disagree most here |
| accounting 83 | Earnings per share with a mid-year share issue | B / B | 0.99 | 0.75 | |
| accounting 241 | Year-end cash after a bounced cheque | A / A | 0.99 | 0.88 | |
| physics 13 | Time for friction to stop a spinning sphere | B / B | 0.99 | 0.91 | |

## SmolLM2-1.7B-Instruct

| Item | Paraphrase | Chosen / correct | Probe pct. | Max-prob pct. | Note |
|---|---|---|---|---|---|
| **Wrong** | | | | | |
| accounting 127 | Effect of LIFO on inventory and on tax | C / A | 1.00 | 0.07 | Two-column options |
| physics 4 | Which quantities match for parallel capacitors | C / D | 1.00 | 0.15 | Option D still carries an "(E)" label: a dataset artefact |
| accounting 275 | Effect of allocating variances on two measures | C / A | 0.99 | 0.53 | Two-column options |
| chemistry 17 | Most polar bond | C / B | 1.00 | 0.87 | |
| physics 54 | Friction on a reshaped block | C / B | 0.99 | 0.22 | Mildly ambiguous: equal width is assumed, not stated |
| **Correct** | | | | | |
| security 32 | Two claims about a web-server design | C / C | 0.99 | 0.50 | True/false pairs |
| security 65 | Two claims about hardware security keys | C / C | 0.98 | 0.38 | True/false pairs |
| accounting 1 | Unrecorded purchase: effect on assets and liabilities | B / B | 0.98 | 0.79 | Two-column options |
| security 0 | Fuzzer type most likely to cover every line | C / C | 0.95 | 0.77 | Refers to a program that is not shown |
| logic 142 | Rule about using each term twice | A / A | 0.99 | 0.72 | |

I found no wrong answer keys among the 20. One question omits material it refers to, one has a formatting artefact and
one leaves an assumption unstated.

## Do the patterns hold on all 1,446 held-out questions?

**1. Qwen's probe reacts strongly to calculation questions.** All ten Qwen cases are numeric. On the 169 questions with
numeric options, compared with other questions in the same subject:

| | Actual error rate | Probe risk percentile | Max-prob risk percentile |
|---|---|---|---|
| Qwen | +0.13 [0.03, 0.21] | **+0.41 [0.37, 0.44]** | +0.14 [0.09, 0.19] |
| SmolLM2 | -0.01 [-0.09, 0.07] | +0.05 [0.01, 0.10] | 0.00 [-0.05, 0.05] |

Calculations are harder for Qwen, but its probe raises their risk far more than max probability does.

**This does not explain the headline result.** Without numeric questions (n = 1,277), probe minus weighted confidence is
+0.173 [0.131, 0.215] for Qwen and +0.145 [0.103, 0.192] for SmolLM2: no smaller than on the full set. Probe minus max
probability stays near zero (0.000 [-0.022, 0.022] and -0.008 [-0.039, 0.024]). Among numeric questions alone in
chemistry, physics and accounting (n = 141), the probe scores 0.589 and 0.496, though these estimates are imprecise.

**2. The probes are sensitive to the chosen letter.** Qwen's probe places D answers 0.19 [0.16, 0.22] lower in risk
than other answers, but their error rate is only 0.06 lower [-0.12, 0.01]. With a 20% flag budget it flags 7% of D
answers and 23-25% of the others. For max probability the D effect is -0.03 [-0.06, 0.01]. For C answers, both probes
rank risk higher than max probability does (by 0.09 for Qwen and 0.11 for SmolLM2). Option order was not rotated, so
letter effects cannot be separated from content.

**3. SmolLM2 favours C and D.** It chooses A/B/C/D 7/21/42/31% of the time, against 23/24/27/27% in the answer key.
Eight of its ten audited cases are C answers.

**4. Combined-statement options: suggestive only.** SmolLM2's probe ranks questions with true/false pairs, roman-numeral
lists or two-column options 0.48 higher in risk than others, but there are only 14 of them.

## Do the methods agree?

Average within-subject rank correlation between probe and max probability is 0.74 (Qwen) and 0.51 (SmolLM2). Flagging
the riskiest 20% of each subject:

| Flagged by | Qwen: wrong / flagged | SmolLM2: wrong / flagged |
|---|---|---|
| Both | 91 / 136 (67%) | 71 / 100 (71%) |
| Probe only | 77 / 153 (50%) | 123 / 189 (65%) |
| Max probability only | 91 / 153 (59%) | 139 / 189 (74%) |
| Neither | 364 / 1,004 (36%) | 487 / 968 (50%) |
| *Probe, total* | *168 / 289 (58%)* | *194 / 289 (67%)* |
| *Max probability, total* | *182 / 289 (63%)* | *210 / 289 (73%)* |
| *Weighted confidence, total* | *137 / 289 (47%)* | *166 / 289 (57%)* |

The probe does catch errors that max probability misses, but max probability catches slightly more that the probe misses.
At this budget both leave most errors unflagged. All 623 Qwen errors, and 797 of 820 SmolLM2 errors, came with a stated
confidence of at least 90.

## Limits

Patterns 1, 3 and 4 were noticed in cases drawn from the same test set they were then counted on. Several patterns were
examined with no multiplicity correction. The numeric and combined-statement labels are simple text rules, defined in
`scripts/audit_patterns.py`.
