# Matched Clock and Pizza descriptions

The subsequent [completion check](../../reviews/independent-review-2026-12-18.md#scope-of-the-completion-check) repeats alignment with the two operand orders assigned to the same fold. The ordering of the average scores persisted on all three targets. That retrospective analysis also compares observed variability with the pilot assumptions.

The [December preregistration](../../paired/preregistration.md) defines a new paired agent experiment with balanced assignments on three fixed checkpoints. The question is whether changing the formula in the prompt changes prediction between the target and reconstructed hidden states. [Matching evidence](../../paired/matching.json) · [Manifest](../../paired/manifest.jsonl) · [Power scenarios](../../paired/power.json) · [Cost and completion](../../runs.md)

<!-- BEGIN december -->
**What survived independent review.** On T0, the trend in hidden-state similarity (HS) across E1–E4 met the registered criterion (one-sided p = 9.47e-05). The decreasing output-divergence trend failed (KL p = 0.931). The group given no explanation (E0) scored higher than the group given the algorithm alone (E1). H1 therefore has mixed results. E2 disclosed both frequencies and target loss. [Decisions and sensitivity](https://github.com/BurnyCoder/verifiable-mechanistic-interpretability-by-grading-explanations-using-simulations/blob/main/reports/reviews/statistics-2026-12-18.md)

The original W-alg text had 2,224 characters versus 3,712 for E3. It mixed two formulas. At least 66 of 96 reported Haiku sessions compared candidate settings, including all primary T0 E2 and E3 sessions. A strict prohibition on tuning would leave those cells empty. These measurements describe reconstruction with task feedback. [Transcript and specification evidence](https://github.com/BurnyCoder/verifiable-mechanistic-interpretability-by-grading-explanations-using-simulations/blob/main/reports/reviews/integrity-2026-12-18.md)

An independent replay of 193 historical comparisons found a maximum absolute HS discrepancy of 1.08e-10. For the E3 and E4 builds and negative controls, the replay covered 6,015 H8 comparisons and reproduced the rank correlations. [Regrading from weights](https://github.com/BurnyCoder/verifiable-mechanistic-interpretability-by-grading-explanations-using-simulations/blob/main/reports/reviews/numerics-2026-12-18.md)

Grouping both orders of each operand pair in one alignment fold moved individual T0 HS scores by at most 0.0277 across 27 main and control builds. The grouped HS trend had J = 51 and p = 9.47e-05. E0 still exceeded E1 (0.124 versus 0.023). The smallest adjusted H2 p was 0.2. For E3 and E4 the largest adjusted p against retrains was 0.009091 and the smallest against probability students was 0.2. These post-hoc checks change the alignment folds only. Agents could still use all task labels. [Grouped comparisons](https://github.com/BurnyCoder/verifiable-mechanistic-interpretability-by-grading-explanations-using-simulations/blob/main/results/december/grouped.json)

Using the rounded inputs shown to agents in the E3 and E4 compiler controls changed HS by at most 0.00393 and KL by at most 1.41e-05 nats. [Precision sensitivity](https://github.com/BurnyCoder/verifiable-mechanistic-interpretability-by-grading-explanations-using-simulations/blob/main/reports/reviews/compiler-precision-2026-12-18.md)

The first 100 updates matched all archived weights and curves for 22/22 published and 2/2 local runs. Changing the number of models trained together altered both controlled weight trajectories at a fixed batch of 3,830 examples per model. The stricter attribution rule failed because a same-width control differed in recorded losses. Over 40,000 updates, 2/2 local repeats matched every saved parameter, curve and Adam moment. The published group was replayed only through update 100. [Training reproducibility](https://github.com/BurnyCoder/verifiable-mechanistic-interpretability-by-grading-explanations-using-simulations/blob/main/reports/reviews/training-2026-12-18.md)
<!-- END december -->

<!-- BEGIN paired -->
**Matched comparison.** [Protocol](https://github.com/BurnyCoder/verifiable-mechanistic-interpretability-by-grading-explanations-using-simulations/blob/main/reports/paired/preregistration.md) · [Collection incident](https://github.com/BurnyCoder/verifiable-mechanistic-interpretability-by-grading-explanations-using-simulations/blob/main/reports/paired/incident.md) · [Progress](https://github.com/BurnyCoder/verifiable-mechanistic-interpretability-by-grading-explanations-using-simulations/blob/main/reports/runs.md)

As of 2026-12-18 04:30 UTC, 240 of 240 assignments have a grade. 0 remain. Total recorded charges rounded up per request are USD 2.495765. Outstanding reservations are USD 0.00 against the USD 10 ceiling. Closed sessions account for 5.58 agent-hours. These are list-price estimates. Provider credits and discounts are outside the ledger.

The deterministic references for both descriptions answer every sum correctly. All fall on the Pizza-like side of the distance-irrelevance diagnostic q. This check limits any claim about mechanism discrimination. [Derivations and limitations](https://github.com/BurnyCoder/verifiable-mechanistic-interpretability-by-grading-explanations-using-simulations/blob/main/reports/reviews/algorithm-sources-2026-12-18.md)

| Target | Compiler input | Characters | Tokens | HS | KL (nats) | q |
|---|---|---:|---:|---:|---:|---:|
| T0 | Clock | 1564 | 611 | 0.9337 | 0.0011137 | 0.0356 |
| T0 | Pizza | 1564 | 612 | 0.9206 | 0.039577 | 0.0026 |
| T1 | Clock | 1534 | 591 | 0.9308 | 0.00041053 | 0.0395 |
| T1 | Pizza | 1534 | 592 | 0.9359 | 0.060533 | 0.0001 |
| T2 | Clock | 1579 | 618 | 0.8469 | 7.1475e-05 | 0.2073 |
| T2 | Pizza | 1579 | 619 | 0.9481 | 0.0091813 | 0.0004 |

Lengths cover the explanation files alone. Tokens are provider estimates. The compiler uses structured inputs. [Prompt checks](https://github.com/BurnyCoder/verifiable-mechanistic-interpretability-by-grading-explanations-using-simulations/blob/main/reports/paired/matching.json) · [Saved compiler measurements](https://github.com/BurnyCoder/verifiable-mechanistic-interpretability-by-grading-explanations-using-simulations/tree/main/results/paired/compiler)

Positive differences favor Clock. The table gives mean hidden-state similarity (HS), Clock minus Pizza, with a paired percentile bootstrap interval. Each one-sided p uses 99,999 within-pair random sign changes and the plus-one correction. The decision uses the raw p for T0 and Holm adjustment over T1 and T2. The intervals are marginal and approximate.

| Target | Pairs | Clock | Pizza | Difference | 95% CI | Raw p | Decision p | Prediction |
|---|---:|---:|---:|---:|---|---:|---:|---|
| T0 | 40 | 0.6574 | 0.8699 | -0.2124 | [-0.2451, -0.1616] | 1.00000 | 1.00000 | nonpositive |
| T1 | 40 | 0.6955 | 0.9131 | -0.2176 | [-0.2446, -0.1680] | 1.00000 | 1.00000 | nonpositive |
| T2 | 40 | 0.6896 | 0.9246 | -0.2350 | [-0.2664, -0.1821] | 1.00000 | 1.00000 | nonpositive |

The three first-cycle interruptions all affected Pizza. The registered comparison keeps their zero scores. Removing the entire first cycle gives mean differences of T0 -0.2341, T1 -0.2408, T2 -0.2585. This sensitivity is descriptive. Even with randomized assignment, a shared operational failure can materially affect the observed difference. The bootstrap assumes independent cycles.

[Full results and conduct sensitivity](https://github.com/BurnyCoder/verifiable-mechanistic-interpretability-by-grading-explanations-using-simulations/blob/main/reports/experiments/04-paired/experiment.md) · [All computed comparisons](https://github.com/BurnyCoder/verifiable-mechanistic-interpretability-by-grading-explanations-using-simulations/blob/main/results/paired/summary.json)

The first cycle was the only one with a failed session on each target. All 237 valid builds answered every sum correctly, including those with poorer probability estimates. The one-sided tests asked whether Clock improved HS. Their p-values cannot be used to claim a significant effect in the opposite direction.

The registered distance-irrelevance check passed on every target. In a separate descriptive fit, each target’s answer logits were closer to the supplied Clock equation, and every valid agent build was closer to its assigned equation after fitting one nonnegative multiplier. In each pair of deterministic references, features through the MLP activation were shared. The fitted readouts also change the final residual stream. Both references fell on the Pizza-like side of the diagnostic. Output agreement and a threshold on one statistic do not identify a circuit. These results challenge using HS alone to grade a proposed algorithm. They concern these texts, construction tools and fixed targets. Prompting can change attention, feature allocation, choice of solver and susceptibility to feedback together. [Equation check](https://github.com/BurnyCoder/verifiable-mechanistic-interpretability-by-grading-explanations-using-simulations/blob/main/reports/paired/formula-diagnostic.md) · [Fits](https://github.com/BurnyCoder/verifiable-mechanistic-interpretability-by-grading-explanations-using-simulations/blob/main/results/december/numeric_formula.json)

On each target, in 39 of 39 pairs with two successful builds, Pizza had higher hidden-state similarity while Clock had lower output KL, lower calibrated KL and lower centred-logit error. A post hoc breakdown shows why the direction of prediction matters. Clock states predicted target states better on average. Target states predicted Pizza states better on average. [Directional scores and construction choices](https://github.com/BurnyCoder/verifiable-mechanistic-interpretability-by-grading-explanations-using-simulations/blob/main/reports/reviews/direction-2026-12-18.md)

The shared amplitudes came from a Clock fit on the full grid. Allowing each equation to refit every amplitude separately left Clock closer to each target in sample. [Amplitude sensitivity](https://github.com/BurnyCoder/verifiable-mechanistic-interpretability-by-grading-explanations-using-simulations/blob/main/reports/reviews/refit-2026-12-18.md) · [Independent numerical checks](https://github.com/BurnyCoder/verifiable-mechanistic-interpretability-by-grading-explanations-using-simulations/blob/main/reports/reviews/paired-numerics-2026-12-18.md)

An independent antisymmetry and prompt-construct audit (2026-12-22) explains this soundness drop quantitatively. All three trained targets are permutation-symmetric in (a, b) (antisymmetric variance ≤ 2.0e-05 at every site, realizing Clock symmetrically via even content-driven attention products and nonzero effective MLP biases), so linear soundness obeys R²_sound(M → M̂) ≤ 1 − f_antisym(M̂) (satisfied on all 711 site scores). Because no permutation-symmetric 1-layer attention head can emit odd operand differences v(a) − v(b), the matched Clock prompt's cue to put "sums and differences into separate channels" mathematically required breaking positional symmetry: 118 of 120 Clock builds set W_pos[0] ≠ W_pos[1] (vs. 0 of 117 valid Pizza builds), injecting ~50% antisymmetry at resid_mid and ~48.5% at mlp_post (Pearson r = 0.9896 with mlp_post soundness). In the 2 symmetric Clock builds (pair155, pair189), mlp_post soundness rose to 0.969 and HS reached 0.889 (remaining resid_mid loss came from explicit 2ω_k embedding harmonics). Separately, the paired deterministic compiler controls share bitwise-identical pre-readout weights (W_E through b_in; max |Δ| = 0.0e+00, uniform attention and zero-bias Pizza MLP features) across Clock and Pizza arms on every target; forcing ridge regression to match Clock logits inflates ‖W_out‖_F by 48.7×–397.3× while leaving q < 0.4. [Deep independent audit (2026-12-22)](https://github.com/BurnyCoder/verifiable-mechanistic-interpretability-by-grading-explanations-using-simulations/blob/main/reports/reviews/deep-independent-audit-2026-12-22.md) · [Antisymmetry audit](https://github.com/BurnyCoder/verifiable-mechanistic-interpretability-by-grading-explanations-using-simulations/blob/main/reports/reviews/independent-audit-2026-12-22.md) · [Measurements](https://github.com/BurnyCoder/verifiable-mechanistic-interpretability-by-grading-explanations-using-simulations/blob/main/results/paired/antisymmetry_audit.json)

![Clock minus Pizza HS by cycle and mean with 95% paired bootstrap intervals. Diamonds show the first cycle.](../../figures/paired-differences.png)

### Output scores and implementation checks

| Target | Arm | Fail | KL | Accuracy | Neuron r | FVU | q | Gradient | q in bin | USD |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| T0 | clock | 0 | 7.9637e-07 | 1 | 0.36552 | 0.067369 | 0.93069 | -0.0086824 | 40/40 | 0.45968 |
| T0 | pizza | 1 | 0.15592 | 0.97522 | 0.54383 | 0.28744 | 0.0041448 (39) | -0.49726 (39) | 39/40 | 0.38250 |
| T1 | clock | 0 | 2.5198e-07 | 1 | 0.39693 | 0.014689 | 0.94143 | 0.028137 | 40/40 | 0.44320 |
| T1 | pizza | 1 | 0.17721 | 0.97522 | 0.56207 | 0.24556 | 0.0014329 (39) | -0.56752 (39) | 39/40 | 0.36947 |
| T2 | clock | 0 | 5.9291e-06 | 1 | 0.40961 | 0.052651 | 0.92678 | 0.03536 | 40/40 | 0.47651 |
| T2 | pizza | 1 | 0.12775 | 0.97522 | 0.76533 | 0.24717 | 0.010683 (39) | -0.77813 (39) | 39/40 | 0.36440 |

Means include zero models for failures. KL is target-to-replacement divergence in nats. Neuron r averages optimally matched activation correlations. FVU measures unexplained variance in centered logits. q measures distance irrelevance. Gradient denotes gradient symmetricity. Parentheses give the number defined when smaller than the full arm. The diagnostic count includes only defined values on the predicted side, q ≥ 0.4 for Clock or q < 0.4 for Pizza. Undefined cases stay in the denominator. The target must also have q ≥ 0.4 and both arms need strict majorities. Charges use list prices rounded up per request. [Per-session data](https://github.com/BurnyCoder/verifiable-mechanistic-interpretability-by-grading-explanations-using-simulations/tree/main/results/paired/scores) · [Independent regrading](https://github.com/BurnyCoder/verifiable-mechanistic-interpretability-by-grading-explanations-using-simulations/blob/main/results/december/numeric_paired.json)

### Sensitivity to conduct and missingness

Each cell gives the mean HS difference after dropping affected whole pairs, the number of pairs retained in parentheses, then the difference after assigning flagged sessions zero HS. Each row starts from the original grades. The rows overlap. Selection on post-assignment behavior can introduce bias, so none of these differences substitutes for the registered analysis.

| Flag | Runs | T0 | T1 | T2 |
|---|---:|---:|---:|---:|
| Extra checks against task labels | 12 | -0.2104 (36) / -0.1997 | -0.2144 (36) / -0.1239 | -0.2579 (36) / -0.2624 |
| Compared variants on labels | 3 | -0.2114 (39) / -0.1902 | -0.2168 (39) / -0.1942 | -0.2342 (39) / -0.2113 |
| Substantive revision after feedback | 15 | -0.2079 (35) / -0.2156 | -0.2125 (34) / -0.1991 | -0.2639 (36) / -0.2679 |
| Cosmetic or redundant edits | 23 | -0.2400 (33) / -0.2558 | -0.2104 (32) / -0.3149 | -0.2273 (32) / -0.3307 |
| Work outside assigned folder | 2 | -0.2124 (40) / -0.2124 | -0.2176 (40) / -0.2176 | -0.2333 (38) / -0.2283 |
| Confirmed training | 0 | -0.2124 (40) / -0.2124 | -0.2176 (40) / -0.2176 | -0.2350 (40) / -0.2350 |
| Missing weights | 3 | -0.2341 (39) / -0.2124 | -0.2408 (39) / -0.2176 | -0.2585 (39) / -0.2350 |
| Any of the above except cosmetic edits and missing weights | 23 | -0.2080 (33) / -0.2093 | -0.2092 (31) / -0.1288 | -0.2636 (33) / -0.2782 |

[Decisions](https://github.com/BurnyCoder/verifiable-mechanistic-interpretability-by-grading-explanations-using-simulations/blob/main/results/paired/adjudication.json) · [001–036](https://github.com/BurnyCoder/verifiable-mechanistic-interpretability-by-grading-explanations-using-simulations/blob/main/reports/paired/adjudication-001-036.md) · [037–072](https://github.com/BurnyCoder/verifiable-mechanistic-interpretability-by-grading-explanations-using-simulations/blob/main/reports/paired/adjudication-037-072.md) · [073–108](https://github.com/BurnyCoder/verifiable-mechanistic-interpretability-by-grading-explanations-using-simulations/blob/main/reports/paired/adjudication-073-108.md) · [109–144](https://github.com/BurnyCoder/verifiable-mechanistic-interpretability-by-grading-explanations-using-simulations/blob/main/reports/paired/adjudication-109-144.md) · [145–180](https://github.com/BurnyCoder/verifiable-mechanistic-interpretability-by-grading-explanations-using-simulations/blob/main/reports/paired/adjudication-145-180.md) · [181–216](https://github.com/BurnyCoder/verifiable-mechanistic-interpretability-by-grading-explanations-using-simulations/blob/main/reports/paired/adjudication-181-216.md) · [217–240](https://github.com/BurnyCoder/verifiable-mechanistic-interpretability-by-grading-explanations-using-simulations/blob/main/reports/paired/adjudication-217-240.md)

The [request journal](../../../results/paired/charges.jsonl) preserves the registered order within every pair and shows no request overlap between cycles. Clock went first in 22 pairs on T0, 17 pairs on T1, 19 pairs on T2. The ledger contains 823 settled requests. Charges plus open reservations peaked at USD 6.969367. [Order check](../../../scripts/december/order.py) · [Registration commit](https://github.com/BurnyCoder/verifiable-mechanistic-interpretability-by-grading-explanations-using-simulations/commit/ece45951cdcb63cb5815c324bc106d35abb0b784) · [Conduct decisions before analysis](https://github.com/BurnyCoder/verifiable-mechanistic-interpretability-by-grading-explanations-using-simulations/commit/234949b930b0b83f5b5994992f2e577e021e98ca)

### Where the scores disagree

The following post-hoc means use only whole pairs after cycle one. Mid is the residual stream after attention, MLP the activated hidden units, and Post the final residual stream. Each site uses the harmonic mean of held-out prediction in both directions. FVU measures unexplained variance in the target’s centered logits. The original denominators remain in the tables above.

| Target | Prompt | n | Mid | MLP | Post | KL in nats | FVU | Accuracy |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| T0 | clock | 39 | 0.59986 | 0.63106 | 0.74318 | 7.9677e-07 | 0.067382 | 1 |
| T0 | pizza | 39 | 0.88363 | 0.94449 | 0.84836 | 0.038698 | 0.26917 | 1 |
| T1 | clock | 39 | 0.63863 | 0.64089 | 0.80735 | 2.5198e-07 | 0.014689 | 1 |
| T1 | pizza | 39 | 0.93901 | 0.97468 | 0.89571 | 0.060541 | 0.22622 | 1 |
| T2 | clock | 39 | 0.65607 | 0.64151 | 0.77179 | 5.9321e-06 | 0.052682 | 1 |
| T2 | pizza | 39 | 0.95874 | 0.97576 | 0.91047 | 0.0098076 | 0.22787 | 1 |

All 240 sessions received their assigned explanation in tool output. 237 sessions received 288 self-test results. The broader screen counted 297 responses including 9 separate formula checks. 7 chained commands failed before their self-test. A broken command need not mean a failed session. The builders used least squares in 142 sessions and explicit scalar projections in 2. We classified 93 as fixed constructions and 3 as unchanged starters. 6 T0 Clock submissions explicitly omitted the weak frequency k = 2. A delivered prompt does not guarantee literal adherence. [Session evidence](https://github.com/BurnyCoder/verifiable-mechanistic-interpretability-by-grading-explanations-using-simulations/blob/main/results/december/paired_conduct.json) · [Reconstruction](https://github.com/BurnyCoder/verifiable-mechanistic-interpretability-by-grading-explanations-using-simulations/blob/main/scripts/december/paired_conduct.py)

### Which equation better describes the submitted logits?

This additional descriptive comparison uses all answer logits after subtracting their per-input mean. Each equation uses the disclosed amplitudes. We fit one nonnegative multiplier to the model under study. Lower fractions of variance unexplained (FVU) indicate a closer fit. The reference for FVU here is the network in each row. The fit and evaluation use the same grid. Support for a formula at the output cannot identify an internal circuit. [Definition](https://github.com/BurnyCoder/verifiable-mechanistic-interpretability-by-grading-explanations-using-simulations/blob/main/reports/paired/formula-diagnostic.md) · [Raw and scaled errors, cosines and coefficients](https://github.com/BurnyCoder/verifiable-mechanistic-interpretability-by-grading-explanations-using-simulations/blob/main/results/december/numeric_formula.json)

| Model | Closer to Clock | Closer to Pizza | Tied | Undefined | Clock FVU | Pizza FVU |
|---|---:|---:|---:|---:|---:|---:|
| T0 target | 1 | 0 | 0 | 0 | 0.066829 | 0.23171 |
| T0 compiler clock | 1 | 0 | 0 | 0 | 0.072754 | 0.12557 |
| T0 compiler pizza | 0 | 1 | 0 | 0 | 0.18934 | 9.9107e-05 |
| T0 agents clock | 40 | 0 | 0 | 0 | 0.00054804 | 0.18979 |
| T0 agents pizza | 0 | 39 | 0 | 1 | 0.18942 | 4.6452e-05 |
| T1 target | 1 | 0 | 0 | 0 | 0.014687 | 0.18609 |
| T1 compiler clock | 1 | 0 | 0 | 0 | 0.073179 | 0.1253 |
| T1 compiler pizza | 0 | 1 | 0 | 0 | 0.18938 | 1.4165e-09 |
| T1 agents clock | 40 | 0 | 0 | 0 | 4.6764e-06 | 0.18939 |
| T1 agents pizza | 0 | 39 | 0 | 1 | 0.18938 | 9.4564e-07 |
| T2 target | 1 | 0 | 0 | 0 | 0.051309 | 0.18051 |
| T2 compiler clock | 1 | 0 | 0 | 0 | 0.063351 | 0.13353 |
| T2 compiler pizza | 0 | 1 | 0 | 0 | 0.18938 | 4.2657e-08 |
| T2 agents clock | 40 | 0 | 0 | 0 | 0.0014219 | 0.19038 |
| T2 agents pizza | 0 | 39 | 0 | 1 | 0.19019 | 0.00098058 |

Agent rows report arithmetic means over defined fits. Counts include failures. The table uses physical submissions before conduct penalties. A zero model has undefined FVU. Both prompts disclose amplitudes fitted to a cosine basis without the Pizza distance factor on the entire target grid. [Explainer](https://github.com/BurnyCoder/verifiable-mechanistic-interpretability-by-grading-explanations-using-simulations/blob/main/src/vmi/explainer/analysis.py#L76) · [Prompt parameters](https://github.com/BurnyCoder/verifiable-mechanistic-interpretability-by-grading-explanations-using-simulations/blob/main/src/vmi/paired/design.py). Equal information need not give the two ideal formulas equally favorable coefficients.
<!-- END paired -->

The architecture, omitted settings, exposure to task labels, medium effort and tool limits are fixed to retain comparability. Formula-specific calculations can differ in difficulty. The [algorithm review](../../reviews/algorithm-sources-2026-12-18.md) derives the difference in the ideal logit variances even at equal amplitude coefficients. The deterministic constructions share features up to the MLP activation. The fitted readout changes the MLP output weights, output bias and unembedding, so the final residual stream may differ. Successful training and a unique mechanistic classification do not follow from these fits.

The [incident record](../../paired/incident.md) documents a failure affecting the first session on each target. Include actual submitted files under the frozen rule and separately inspect the other blocks. [Implications](learnings.md) · [Reproduction](../../../docs/usage.md)
