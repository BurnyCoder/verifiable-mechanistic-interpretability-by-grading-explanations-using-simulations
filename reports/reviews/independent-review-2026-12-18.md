# Independent scientific review · 18 December 2026

**Recommendation — major revision.** The archived measurements support a study of reconstruction under task feedback. I would reject the broader claim that this procedure validates mechanistic correctness. Confidence is high for the reconstructed endpoints and lower for the behavior of future simulators. This review follows the [NeurIPS checklist](https://neurips.cc/public/guides/PaperChecklist).

## Scope and independence

I treated the [original protocol](https://github.com/BurnyCoder/verifiable-mechanistic-interpretability-by-grading-explanations-using-simulations/blob/801edf013db7239f8994e6780c5873e1890f5103/reports/preregistration.md), [frozen study](https://github.com/BurnyCoder/verifiable-mechanistic-interpretability-by-grading-explanations-using-simulations/tree/9400965), [lockfile](../../uv.lock), [model archive](https://huggingface.co/BurnyCoder/grading-explanations-by-simulation/tree/d70c8d32fec377665c28d7a4926aa5b305af1abd) and raw records as evidence. Earlier reviews and their verification routines were excluded from the independent calculations. Earlier commentary, historical summaries and tables from those analyses remain attributed in the publication. They carry no independent evidentiary weight here.

The [file inventory](../../results/december/inventory.json) records every baseline path, blob, byte length and scope of inspection. An inventory entry alone establishes presence. It does not certify every line. No tracked AGENTS.md existed at the baseline. The supplied research instructions are workflow guidance. The [source inventory](../../results/december/references.json) records bibliographic identity, access failures and links checked at the baseline. An HTTP success does not verify a scientific statement. Primary-source checks cover [the modular arithmetic papers](algorithm-sources-2026-12-18.md), [linear similarity and causal abstraction](alignment-sources-2026-12-18.md) and [the simulator-prior comparison](poche-sources-2026-12-18.md). The [methods review](../standardized-methods-review.md) explains the statistical choices.

## Summary and strengths

<!-- BEGIN matched-summary -->
**The matched comparison reversed the prediction.** Across 240 sessions in randomized pairs on three targets, the Pizza prompt produced higher hidden-state similarity (HS) on average. On T0, Clock minus Pizza was -0.212 (95% paired bootstrap interval -0.245 to -0.162). Clock produced closer answer probabilities on average on every target. [Results and design limits](https://github.com/BurnyCoder/verifiable-mechanistic-interpretability-by-grading-explanations-using-simulations/blob/main/reports/experiments/04-paired/experiment.md)
<!-- END matched-summary -->

<!-- BEGIN december -->
**What survived independent review.** On T0, the trend in hidden-state similarity (HS) across E1–E4 met the registered criterion (one-sided p = 9.47e-05). The decreasing output-divergence trend failed (KL p = 0.931). The group given no explanation (E0) scored higher than the group given the algorithm alone (E1). H1 therefore has mixed results. E2 disclosed both frequencies and target loss. [Decisions and sensitivity](https://github.com/BurnyCoder/verifiable-mechanistic-interpretability-by-grading-explanations-using-simulations/blob/main/reports/reviews/statistics-2026-12-18.md)

The original W-alg text had 2,224 characters versus 3,712 for E3. It mixed two formulas. At least 66 of 96 reported Haiku sessions compared candidate settings, including all primary T0 E2 and E3 sessions. A strict prohibition on tuning would leave those cells empty. These measurements describe reconstruction with task feedback. [Transcript and specification evidence](https://github.com/BurnyCoder/verifiable-mechanistic-interpretability-by-grading-explanations-using-simulations/blob/main/reports/reviews/integrity-2026-12-18.md)

An independent replay of 193 historical comparisons found a maximum absolute HS discrepancy of 1.08e-10. For the E3 and E4 builds and negative controls, the replay covered 6,015 H8 comparisons and reproduced the rank correlations. [Regrading from weights](https://github.com/BurnyCoder/verifiable-mechanistic-interpretability-by-grading-explanations-using-simulations/blob/main/reports/reviews/numerics-2026-12-18.md)

Grouping both orders of each operand pair in one alignment fold moved individual T0 HS scores by at most 0.0277 across 27 main and control builds. The grouped HS trend had J = 51 and p = 9.47e-05. E0 still exceeded E1 (0.124 versus 0.023). The smallest adjusted H2 p was 0.2. For E3 and E4 the largest adjusted p against retrains was 0.009091 and the smallest against probability students was 0.2. These post-hoc checks change the alignment folds only. Agents could still use all task labels. [Grouped comparisons](https://github.com/BurnyCoder/verifiable-mechanistic-interpretability-by-grading-explanations-using-simulations/blob/main/results/december/grouped.json)

Using the rounded inputs shown to agents in the E3 and E4 compiler controls changed HS by at most 0.00393 and KL by at most 1.41e-05 nats. [Precision sensitivity](https://github.com/BurnyCoder/verifiable-mechanistic-interpretability-by-grading-explanations-using-simulations/blob/main/reports/reviews/compiler-precision-2026-12-18.md)

The first 100 updates matched all archived weights and curves for 22/22 published and 2/2 local runs. Changing the number of models trained together altered both controlled weight trajectories at a fixed batch of 3,830 examples per model. The stricter attribution rule failed because a same-width control differed in recorded losses. Over 40,000 updates, 2/2 local repeats matched every saved parameter, curve and Adam moment. The published group was replayed only through update 100. [Training reproducibility](https://github.com/BurnyCoder/verifiable-mechanistic-interpretability-by-grading-explanations-using-simulations/blob/main/reports/reviews/training-2026-12-18.md)
<!-- END december -->

The experiment makes unusual evidence available for inspection. Small networks permit exhaustive evaluation on the task domain. Archive access permits checking the actual submitted weights independently of a builder's narrative. Negative controls separate behavior from representational predictability. The [control records](../../results/controls/) also expose failures of the scoring scheme itself. Novelty is in applying reconstruction to this setting and testing it with explicit negative cases. Claims of priority over every possible approach would exceed the [literature search](../literature-review.md).

## Decisions and uncertainty

<!-- BEGIN independent-statistics -->
The manifests contain 108 cells. The first round contributed 37 graded runs and the cumulative record has 101. The local stop left 7 cells ungraded. There were 15 separate development runs, 1 retried infrastructure failure and 0 graded failures.

| T0 endpoint | Reconstructed evidence | Reading |
|---|---|---|
| H1 increasing HS | J = 51, p = 35/369600, ρ = 0.907, interval 0.787 to 0.987 | supported |
| H1 decreasing KL | J = 17, p = 0.9309, ρ = -0.324, interval -0.871 to 0.197 | not supported |
| H1 E0 below E1 | Mean HS 0.130 versus 0.046 | Direction absent |
| H2 E3>W-freq | ΔHS = +0.8587, interval +0.8346 to +0.8798, rank-biserial r = 1.000, Holm p = 0.20 | not supported |
| H2 E3>W-alg | ΔHS = +0.0200, interval -0.0081 to +0.0449, rank-biserial r = 0.333, Holm p = 0.70 | not supported |
| H2 E3>W-role | ΔHS = +0.7251, interval +0.6615 to +0.7682, rank-biserial r = 1.000, Holm p = 0.20 | not supported |
| H2 E4>W-scramble | ΔHS = +0.0068, interval -0.0250 to +0.0370, rank-biserial r = 0.111, Holm p = 0.70 | not supported |
| H3 W-freq | 2 disagreements in 38,307 build–input pairs, mean KL 0.00293, mean HS 0.070 | Meets both readings |
| H4 E3 and E4 | Holm p = 0.00909 each against retrains, 0.20 each against probability students | Passes against retrains only |
| H4b | Initial HS 0.999999966590, subsequent KL 0.37062 → 0.040109 → 0.00042517 | Fails the joint criterion |
| H5 and H6 | 5 completed local cells | Incomplete simulator grid |
| H7 | 6 positive margins against the maximum of 12 comparators, median 0.689, p = 0.015625 | Passes the registered pooled test |
| H8 | 6 builds across 401 checkpoints, ρ from 0.751 to 0.839 | Positive, descriptive |

### Replications on available levels

| Target | H1 levels | Increasing HS p | Decreasing KL p | H2 E3 − W-freq HS, raw p | H3 interval / upper |
|---|---|---|---|---|---|
| T0 | E1, E2, E3, E4 | 9.4697e-05 | 0.93094 | +0.859, 0.05 | pass / pass |
| T1 | E2, E3, E4 | 0.5 | 0.99524 | +0.885, 0.05 | fail / fail |
| T2 | E2, E3, E4 | 0.5 | 1 | +0.864, 0.05 | pass / pass |
| T-new | E3, E4 | 0.05 | 0.05 | +0.816, 0.05 | fail / fail (partial) |
| T-paper | E1, E3, E4 | 0.06131 | 0.66607 | +0.823, 0.05 | fail / pass (partial) |

### Post-hoc sensitivity to the testing family

| Holm family | Tests | H1 HS | H4 E3 | H4 E4 | H7 |
|---|---|---|---|---|---|
| T0 second look | 9 | 0.00085227 | 0.036364 | 0.036364 | 0.09375 |
| T0 both looks | 11 | 0.0010417 | 0.045455 | 0.045455 | 0.125 |
| Both looks plus secondary student comparisons | 13 | 0.0012311 | 0.054545 | 0.054545 | 0.15625 |

Permuting explanation labels within replicate blocks gave H1 HS p = 0.0005787. Omitting one build at a time gave trend p from 1.0823e-05 to 0.00036797. The E4 minus W-scramble mean difference ranged from -0.0043 to +0.0227. There were 0 changes in H3 interval readings across single-build omissions on all observed panels. H7 tested separately within E3 and E4 gave p = 0.125 each.

The original selected-build H8 correlations were 0.842 and 0.856. In each round the selected build had the highest final HS. Across the full trajectory, 1 of 9 negative controls also had a positive correlation.
<!-- END independent-statistics -->

The [statistical review](statistics-2026-12-18.md) explains the decision rules, first look, discrete p-values, rank calculations, blocked sensitivity and exact bootstrap alternatives. [Machine-readable reconstruction](../../results/december/statistics.json) · [Manifest and malformed-panel tests](../../tests/test_december_statistics.py). H2's large wrong-frequency and wrong-role gaps are descriptive. A three-against-three exact one-sided test cannot reach the strict threshold even before Holm. A failed test provides no evidence of equivalence. The registered E0 prediction is directional. No retrospective test is needed to show the direction is reversed. H3 concerns the reported interval and accuracy thresholds. It does not require exactly zero mistakes.

H4 compares marginal distributions of builds, with different seed and split choices in the retrains. The apparent advantage depends on which control and testing family one requires. H4b fails the literal identity rule because of finite regularization and also fails the substantive KL trajectory prediction. Further label training need not increase disagreement with the original function at each snapshot. Even allowing tolerance at identity would not change the joint verdict. H5 and H6 lack the full simulator grid. Results-dependent stopping on weak simulators makes extrapolation to a capability curve particularly hazardous. H7 supports preference over this fixed alternative set only. The original targets with other frequencies are weak tests of discrimination between mechanisms with **matched** frequencies. H8 describes the ordering along one autocorrelated training trajectory. Its positive correlations survive using every registered build. The experiment cannot disentangle shared changes with training time from the emergence of a particular circuit.

## Major issues and disposition

| Severity | Finding and consequence | Disposition and evidence |
|---|---|---|
| Critical for mechanism identification | Agents could reconstruct the task through feedback on the same labels used for grading. Systems with very different internal computations can agree on this task. | Restrict claims to the fixed grid and simulator. Disclose feedback and prior familiarity. [Task](../../sandbox_template/TASK.md) · [self-test](../../sandbox_template/selftest.py) · [agent records](integrity-2026-12-18.md) |
| Critical for the original causal comparison | W-alg changed multiple cues. The proposed midpoint, single ReLU and retained unmodulated fit conflict. E2 also introduces target loss. Formatting variants omit fields. | Retain original measurements as comparisons of complete prompts. The new comparison has its own estimand and assignments. [Prompt reconciliation](integrity-2026-12-18.md) |
| Major for compliance | A final-script check misses temporary searches. Task-label comparisons can select hyperparameters without an explicit optimizer. The T-new E3 iterative case is the clearest concern. | Retain submitted grades and report both exclusion and zero sensitivities under alternative readings. [Witnesses and results](../../results/december/integrity.json) |
| Major for the score's meaning | Neither ridge regression nor stitching is invariant to arbitrary invertible changes of coordinates. The task text overstates invariance and automatic penalties for alternate algorithms. Random networks establish a nonzero reference. | Preserve task text as delivered. Explain the regularizer and contrast directions, basis changes and simpler measures. [Algebra](alignment-sources-2026-12-18.md) · [grader](../../src/vmi/grader/metrics.py) |
| Major for generalization | Ordered splits can place both orders of the same operands on opposite sides. The alignment train set differs from a network training split. | Refit with both orders grouped. This still tests prediction within the known finite task. [Independent implementation](../../scripts/december/numeric_metrics.py) |
| Major for uncertainty | Small cells, repeated looks, fixed scheduling, terminated local runs and selected historical checkpoint trajectories. | Report all looks, attainable levels, alternative families, missingness and sensitivity to individual draws. [Reconstruction](statistics-2026-12-18.md) |
| Moderate for implementation fidelity | Paper attention signs, Fourier normalization, residual norm versus squared norm, cluster remainders and compiler input precision have different meanings. The compiler constructs its own readout over all inputs. | Preserve transcription and disclose differences. Avoid treating the compiler as a bound or a text-only comparator. [Algorithm sources](algorithm-sources-2026-12-18.md) · [compiler](../../src/vmi/reference/compile.py) |
| Moderate for reproducibility | Precision could change during iteration. Same-seed training did not reproduce the archived frequency set exactly. | Cast before measuring any checkpoint. Treat archived weights as the estimand for replication of grading. [Training check](../../results/training/reproduction_check.json) · [checkpoint code](../../src/vmi/nonagent.py) |
| Reporting | Rounded near-perfect values, finite-sample Pearson normalization, hidden changes in information across variants, logit calibration at the boundary and rounded whitening ties could mislead. | Report additional precision and use the cosine of centered neuron vectors. Allow scale zero in the calibrated squared-error comparison. Preserve separate images, interactive views and historical results. [Figures](../../src/vmi/analysis/figures.py) · [logit formula](../../src/vmi/analysis/logit_fit.py) |

### What can be inferred about reward hacking?

There is direct evidence of adaptive reconstruction and at least one questionable weight update. The archive cannot exclude undeclared outside information, prior training exposure, missing private computation or deliberation not exposed by the API. I found no direct evidence of access to the hidden target files, score feedback from the external grader or fabrication of the registered primary grades. The available evidence cannot establish intent or rule out selective reporting before archival. Task-label feedback was deliberately available. The [optimization sensitivity](integrity-2026-12-18.md) shows why the interpretation depends on the scope of the prohibition. Model selection on task feedback and validity of a measured score are separate questions.

### What would strengthen the study?

Use a set of independently trained, privately held circuits with the same frequencies and comparable output margins. Randomize error type independently of length, register exact information available to both agents and compilers, and test circuit-specific interventions with withheld labels. Include alternative algorithms, agents without feedback and a frequency-only reference. Cross simulator families with training seeds, report variance at each level, and size future studies using variation across independent targets. Treat evidence of causal computation as a separate outcome.

## Separate prospective comparison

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

![Clock minus Pizza HS by cycle and mean with 95% paired bootstrap intervals. Diamonds show the first cycle.](../figures/paired-differences.png)
<!-- END paired -->

The [protocol](../paired/preregistration.md) precedes this comparison. It does not retroactively repair the historical control. The first cycle's [interruption](../paired/incident.md) introduced asymmetric exposure. Dropping the whole affected cycle on each target preserves the reversal. It holds in both order strata. See the [complete comparison](direction-2026-12-18.md). Changes in prompts or filters after observing outcomes cannot count as confirmation.

## Scope of the completion check

| Requirement | Evidence checked | Limit |
|---|---|---|
| Freeze and sources | [Git inventory](../../results/december/inventory.json), [model hashes](../../results/december/numeric_sources.json), [sources](../../results/december/references.json) and the paper-specific reviews linked above | File coverage and bibliographic identity do not certify every line or interpretation. |
| Archive, treatment and conduct | [Run and prompt reconciliation](integrity-2026-12-18.md), [training replay](training-2026-12-18.md), [compiler precision](compiler-precision-2026-12-18.md) | Missing development files remain missing. Full-length retraining covered the local pair. The published cohort has a prefix check only. |
| Decisions, controls and robustness | [Both looks and all targets](../../results/december/statistics.json), [numerical review](numerics-2026-12-18.md), [grouped T0 folds](../../results/december/grouped.json) and the supplement below | The original experiments stopped early. Sensitivity analyses do not count as new confirmatory tests. |
| Prospective replication | [Preregistration merge](https://github.com/BurnyCoder/verifiable-mechanistic-interpretability-by-grading-explanations-using-simulations/pull/39), [assignments](../paired/manifest.jsonl), [conduct](../../results/paired/adjudication.json), [journal](../../results/paired/charges.jsonl), [independent regrade](paired-numerics-2026-12-18.md) | One shared interruption affected three sessions. The cost estimate uses provider list prices. |
| Publication and reproducibility | [Build and restore instructions](../../docs/usage.md), [release checks](../../scripts/december/check_release.py), [explorer](https://burnycoder.github.io/verifiable-mechanistic-interpretability-by-grading-explanations-using-simulations/#paired) and [Hub](https://huggingface.co/BurnyCoder/grading-explanations-by-simulation) | The saved evidence is reproducible. Future hosted API sampling is uncertain. |

The [historical study](../paper/paper.md) did not run the three-seed W-freq and W-scramble redraws, the T-paper retrain controls or the postponed final round. The missing local cells leave H5 and H6 unresolved. The matched experiment addresses the algorithm prompt comparison only. Its sessions cannot fill those gaps.

The supplemental [replay](../../scripts/december/completion_replay.py) checks four additional exploratory trajectories from weights and repeats the paired alignment with both operand orders in one fold. Differences are Clock minus Pizza. Intact pairs have two valid submissions. The registered comparison continues to use ordered pairs and includes the failures. See the [planning assumptions](../paired/power.json) and [ordered results](../../results/paired/summary.json).

<!-- BEGIN supplementary-replay -->
The four additional H8 references gave full-trajectory Spearman correlations of final +0.5850, fourier +0.9855, compiler +0.8810, retrain -0.5301. The early segment ends at step 14,900. The split uses the entire loss curve and these correlations are descriptive. The retrain is wd1_s0 and the compiler uses T0 E3. [Checkpoint scores and paired scores](../../results/december/numeric_completion.json)

The pilot standard deviation for the within-pair difference was 0.0296. The last two columns compare observed standard deviations for the registered ordered folds. The first cycle included one interrupted session per target. These are retrospective checks of variability. They do not measure achieved power.

| Target | Grouped HS difference | Grouped difference in intact pairs | Intact pairs favoring Pizza | Ordered SD | Ordered SD excluding first cycle |
|---|---:|---:|---:|---:|---:|
| T0 | -0.2006 | -0.2223 | 39/39 | 0.1457 | 0.0493 |
| T1 | -0.2053 | -0.2286 | 39/39 | 0.1483 | 0.0179 |
| T2 | -0.2222 | -0.2457 | 39/39 | 0.1531 | 0.0370 |
<!-- END supplementary-replay -->

The additional reference curves reproduce the rounded correlations in the paper. Grouping by unordered operands preserved the higher Pizza HS on every intact pair. This grouping limits leakage between folds in the alignment model. The simulator still had access to the full task through its self-test. The observed variability with the interrupted cycle included exceeded even the highest planning scenario on each target, so the pilot underestimated uncertainty for this realized mix of sessions.

### Source follow-up

The [frozen URL check](../../results/december/references.json) retains the original HTTP responses. The following cross-checks address the unconfirmed pages and title warnings. They verify the cited works' identities, without assuming that each original URL is always accessible.

- The CWI catalogue lists Terpstra's article under both [Indagationes Mathematicae, volume 14](https://ir.cwi.nl/pub/18471) and [KNAW Proceedings, volume 55](https://ir.cwi.nl/pub/18470/). The [JSTOR issue](https://www.jstor.org/stable/i412579) lists Holm's paper. The publishers identify [Jonckheere's ordered test](https://academic.oup.com/biomet/article-abstract/41/1-2/133/456667) and [Kerby's rank correlation formula](https://journals.sagepub.com/doi/full/10.2466/11.IT.3.1).
- The relevant commentaries are [Chan et al. on causal scrubbing](https://www.alignmentforum.org/posts/JvZhhzycHu2Yd57RN/causal-scrubbing), the [appendix](https://www.alignmentforum.org/posts/kcZZAsEjwrbczxN2i/causal-scrubbing-appendix), [Nanda's research process](https://www.alignmentforum.org/s/5GT3yoYM9gRmMEKqL) and [Gao's critique](https://www.lesswrong.com/posts/Dkh7pXKjoNWkkxQDz/neural-networks-are-not-already-clean).

## Reproducibility

A clean checkout with the frozen dependency lock rebuilt the historical results without calling an agent. The [release check](../../scripts/december/check_release.py) compares baseline paths, embedded images, report links, deployed data and the public weight and transcript archive. The [paired reconstruction](paired-numerics-2026-12-18.md) found small discrepancies in derivatives where roundoff changes the side of a ReLU boundary. The discrepancy does not change HS, KL or the registered diagnostic classification. The full tests include [near-degenerate alignment cases](../../tests/test_grader.py), [corrupted results](../../tests/test_paired_crosscheck.py) and [receipt validation](../../tests/test_paired_decision.py). CUDA used its fallback singular-value solver on one test. Another test warns about reducing a gradient-tracked tensor to a scalar in the evaluation-only KL calculation. These tests passed. No derivative of that reported scalar enters training.

The [paired study](../paired/preregistration.md) supplies a randomized contrast of two explanation texts. Its results weigh against using the composite HS as a test of the proposed algorithm. They do not prove that the simulator found the original mechanism or that a Pizza circuit caused the targets’ behavior. The [data-generating code](../../src/vmi/paired/design.py) gives both arms coefficients obtained by fitting one of the proposed equations. The separate [coefficient refit](refit-2026-12-18.md) addresses that asymmetry for ideal logits only. Agent-produced networks still differ in how they process the operands and construct their hidden features. Changing just the unembedding would preserve HS by construction. The deterministic compiler also changes the MLP output, which can affect the final residual stream.

I would retain the full numerical release and the negative result. Before treating this score as a reward for factual explanations, test it on withheld mechanisms with known interventions. Split the prediction directions, measure the effect of removing label feedback, manipulate one error at a time and freeze a broader target sample before inspection. Repeated API sessions on three selected networks do not supply a population sample of learned circuits.

[Offline regeneration instructions](../../docs/usage.md) · [archived inputs](../../results/december/) · [statistical code](../../scripts/december/statistics_replay.py) · [numerical code](../../scripts/december/numeric_regrade.py) · [adversarial tests](../../tests/). No claim of identical future hosted-model responses is warranted. An API model name does not freeze provider weights or sampling. The original paid ledger and the separate spending journal estimate usage at listed prices. They do not authenticate invoices.
