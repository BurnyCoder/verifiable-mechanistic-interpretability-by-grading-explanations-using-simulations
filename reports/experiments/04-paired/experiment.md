# Matched Clock and Pizza descriptions

The [December preregistration](../../paired/preregistration.md) defines a new paired agent experiment with balanced assignments on three fixed checkpoints. The question is whether changing the formula in the prompt changes prediction between the target and reconstructed hidden states. [Matching evidence](../../paired/matching.json) · [Manifest](../../paired/manifest.jsonl) · [Power scenarios](../../paired/power.json) · [Cost and completion](../../runs.md)

<!-- BEGIN december -->
**What survived independent review.** On T0, the trend in hidden-state similarity (HS) across E1–E4 met the registered criterion (one-sided p = 9.47e-05). The decreasing output-divergence trend failed (KL p = 0.931). The group given no explanation (E0) scored higher than the group given the algorithm alone (E1). H1 therefore has mixed results. E2 disclosed both frequencies and target loss. [Decisions and sensitivity](https://github.com/BurnyCoder/verifiable-mechanistic-interpretability-by-grading-explanations-using-simulations/blob/main/reports/reviews/statistics-2026-12-18.md)

The original W-alg text had 2,224 characters versus 3,712 for E3. It mixed two formulas. At least 66 of 96 reported Haiku sessions compared candidate settings, including all primary T0 E2 and E3 sessions. A strict prohibition on tuning would leave those cells empty. These measurements describe reconstruction with task feedback. [Transcript and specification evidence](https://github.com/BurnyCoder/verifiable-mechanistic-interpretability-by-grading-explanations-using-simulations/blob/main/reports/reviews/integrity-2026-12-18.md)

An independent replay of 193 historical comparisons found a maximum absolute HS discrepancy of 1.08e-10. The replay covered all 6,015 H8 comparisons and reproduced the rank correlations. [Regrading from weights](https://github.com/BurnyCoder/verifiable-mechanistic-interpretability-by-grading-explanations-using-simulations/blob/main/reports/reviews/numerics-2026-12-18.md)

Grouping both orders of each operand pair in one alignment fold moved individual T0 HS scores by at most 0.0277 across 27 main and control builds. The grouped HS trend had J = 51 and p = 9.47e-05. E0 still exceeded E1 (0.124 versus 0.023). The smallest adjusted H2 p was 0.2. For E3 and E4 the largest adjusted p against retrains was 0.009091 and the smallest against probability students was 0.2. These post-hoc checks change the alignment folds only. Agents could still use all task labels. [Grouped comparisons](https://github.com/BurnyCoder/verifiable-mechanistic-interpretability-by-grading-explanations-using-simulations/blob/main/results/december/grouped.json)

Using the rounded inputs shown to agents in the E3 and E4 compiler controls changed HS by at most 0.00393 and KL by at most 1.41e-05 nats. [Precision sensitivity](https://github.com/BurnyCoder/verifiable-mechanistic-interpretability-by-grading-explanations-using-simulations/blob/main/reports/reviews/compiler-precision-2026-12-18.md)

The first 100 updates matched all archived weights and curves for 22/22 published and 2/2 local runs. Changing the number of models trained together altered both controlled weight trajectories at a fixed batch of 3,830 examples per model. The stricter attribution rule failed because a same-width control differed in recorded losses. Over 40,000 updates, 2/2 local repeats matched every saved parameter, curve and Adam moment. The published group was replayed only through update 100. [Training reproducibility](https://github.com/BurnyCoder/verifiable-mechanistic-interpretability-by-grading-explanations-using-simulations/blob/main/reports/reviews/training-2026-12-18.md)
<!-- END december -->

<!-- BEGIN paired -->
**Matched comparison.** [Protocol](https://github.com/BurnyCoder/verifiable-mechanistic-interpretability-by-grading-explanations-using-simulations/blob/main/reports/paired/preregistration.md) · [Collection incident](https://github.com/BurnyCoder/verifiable-mechanistic-interpretability-by-grading-explanations-using-simulations/blob/main/reports/paired/incident.md) · [Progress](https://github.com/BurnyCoder/verifiable-mechanistic-interpretability-by-grading-explanations-using-simulations/blob/main/reports/runs.md)

As of 2026-12-18 03:25 UTC, 120 of 240 assignments have a grade. 120 remain. Total recorded charges rounded up per request are USD 1.258165. Outstanding reservations are USD 4.50 against the USD 10 ceiling. Closed sessions account for 2.91 agent-hours. These are list-price estimates. Provider credits and discounts are outside the ledger.

The deterministic references for both descriptions answer every sum correctly. All fall on the Pizza-like side of the distance-irrelevance diagnostic q. This check limits any claim about mechanism discrimination. [Derivations and limitations](https://github.com/BurnyCoder/verifiable-mechanistic-interpretability-by-grading-explanations-using-simulations/blob/main/reports/reviews/algorithm-sources-2026-12-18.md)

| Target | Compiler input | Characters | Tokens | HS | KL (nats) | q |
|---|---|---:|---:|---:|---:|---:|
| T0 | Clock | 1564 | 611 | 0.9337 | 0.0011137 | 0.0356 |
| T0 | Pizza | 1564 | 612 | 0.9206 | 0.039577 | 0.0026 |
| T1 | Clock | 1534 | 591 | 0.9308 | 0.00041053 | 0.0395 |
| T1 | Pizza | 1534 | 592 | 0.9359 | 0.060533 | 0.0001 |
| T2 | Clock | 1579 | 618 | 0.8469 | 7.1475e-05 | 0.2073 |
| T2 | Pizza | 1579 | 619 | 0.9481 | 0.0091813 | 0.0004 |

Lengths refer to the associated agent prompts. Tokens are provider estimates. The compiler uses structured inputs. [Prompt checks](https://github.com/BurnyCoder/verifiable-mechanistic-interpretability-by-grading-explanations-using-simulations/blob/main/reports/paired/matching.json) · [Saved compiler measurements](https://github.com/BurnyCoder/verifiable-mechanistic-interpretability-by-grading-explanations-using-simulations/tree/main/results/paired/compiler)
<!-- END paired -->

The architecture, omitted settings, exposure to task labels, medium effort and tool limits are fixed to retain comparability. Formula-specific calculations can differ in difficulty. The [algorithm review](../../reviews/algorithm-sources-2026-12-18.md) derives the difference in the ideal logit variances even at equal amplitude coefficients. The deterministic constructions use common hidden features and fit different readouts. Successful training and a unique mechanistic classification do not follow from these fits.

The [incident record](../../paired/incident.md) documents a failure affecting the first session on each target. Include actual submitted files under the frozen rule and separately inspect the other blocks. [Implications](learnings.md) · [Reproduction](../../../docs/usage.md)
