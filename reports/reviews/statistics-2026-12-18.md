# Independent statistical review · 18 December 2026

**Recommendation — major revision to interpretation.** The primary T0 hidden-state trend survives the checks below. The KL trend fails, and the no-explanation condition scores higher than the algorithm-only condition. Counting all of H1 as a success would conceal these results. The data support a narrow claim about prediction between representations of modular-addition networks under this simulator. They provide no general validation of a mechanism-identification test.

## Evidence and reconstruction

I traced the [first registration](https://github.com/BurnyCoder/verifiable-mechanistic-interpretability-by-grading-explanations-using-simulations/blob/08dcc51/reports/preregistration.md), [frozen protocol with amendments](https://github.com/BurnyCoder/verifiable-mechanistic-interpretability-by-grading-explanations-using-simulations/blob/801edf013db7239f8994e6780c5873e1890f5103/reports/preregistration.md) and [subsequent deviations](../preregistration.md) to the [manifests](../../results/manifests), [grades](../../results/runs), [infrastructure retry](../../results/runs_infra_failed), [baselines](../../results/baselines/T0.json), [compiler grades](../../results/compiler/T0) and [controls](../../results/controls). The main simulator changed after development. The local stop followed observed performance. The postponed final round remains unobserved. Neither missing cells nor development runs count as graded zeroes.

The [independent calculation](../../scripts/december/statistics_replay.py) reads those observations directly. Its [machine-readable record](../../results/december/statistics.json) includes the first and cumulative rounds, membership, complete and restricted hypothesis panels, effect sizes, intervals and sensitivity analyses. Run `uv run --frozen python scripts/december/statistics_replay.py` to refresh it and these tables. [Regression tests](../../tests/test_december_statistics.py) compare the independent results with the reporting implementation and inject invalid panels in memory. This calculation starts from stored grades. It cannot authenticate the original activations or establish that a black-box API would reproduce a build.

## Reconstructed decisions

The main table uses the cumulative T0 cohort. ΔHS is the true-prompt mean minus the comparison mean. Percentile intervals are nominal and unadjusted. H3 uses means and H8 uses correlation signs. Neither is a significance test.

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

## Interpretation and limitations

- **Unit of analysis.** The independent unit assumed by the tests is a simulator build or a separately trained baseline. Input pairs, folds, checkpoints and the wrong-target comparisons are repeated measurements. The target is shared. The build indices label repeated calls to the same API. The observed order was fixed within each T0 block. The blocked permutation sensitivity assumes exchangeability within blocks and cannot rule out within-block drift. [NIST on order and drift](https://itl.nist.gov/div898/handbook/pmd/section4/pmd443.htm) · [run sequence](../../results/december/statistics.json).
- **H1–H3.** The increasing trend does not prove that every incremental detail helps. [E2](../../results/explanations/T0/E2/EXPLANATION.md) adds frequencies, a statement about their use and mean cross-entropy to [E1](../../results/explanations/T0/E1/EXPLANATION.md). [W-alg](../../results/explanations/T0/W-alg/EXPLANATION.md) is shorter than [E3](../../results/explanations/T0/E3/EXPLANATION.md). The H2 rank tests cannot clear the registered threshold even with complete separation. Wide uncertainty leaves equality unestablished. W-freq illustrates H3 on T0 and T2. Missing E2 prevents applying the full comparison on T-new and T-paper. T-paper also permits prior exposure. Every secondary target lacks at least one H1 level and all but one H2 contrast.
- **H4 and H4b.** The comparison with independent retrains is conditional on the [chosen models](../../results/targets_selection.json). It does not isolate a causal effect of explanation quality or establish superiority to the probability students. The [same-seed training check](../../results/training/reproduction_check.json) is a different comparator and was excluded from the independent seeds. [Planted calibration](../../results/controls/planted_calibration_T0.json) fails exact identity and monotonic KL. Regularization can shrink even an identity fit. Continued training need not increase output divergence at every snapshot. This failed prediction alone cannot establish that the grader is unreliable.
- **H5–H8.** The stopped simulator comparison cannot determine a capability trend or ranking agreement. The [H7 panel](../../results/controls/wrong_targets_T0.json) tests a finite set with different frequency sets. Its pooled signed-rank p-value assumes independent, symmetric differences under the null. E3 and E4 are different interventions. Pooling increases test resolution and does not provide replication over independent targets. The [full H8 series](../../results/controls/trajectory_T0.json) avoids selecting the best build as in the [first](../../results/controls/trajectory_T0_round1_historical.json) and [second](../../results/controls/trajectory_T0_superseded.json) historical displays. A positive correlation on one autocorrelated training trajectory cannot distinguish shared temporal change from mechanism-specific tracking.
- **Multiplicity.** The registered H2 and retrain H4 families remain separate. The additional Holm families are post hoc. They combine the eligible primary T0 p-values at the last look, also include the first look's H1 tests, then add the secondary student tests. The last two families reuse observations across looks. Holm permits dependent valid p-values. These scenarios do not correct for every exploratory question, target selection or stopping decision. H7 is sensitive to family choice, as is H4 when secondary tests enter the family.

## Statistical references and safeguards

The replay counts upper tails of the [Jonckheere–Terpstra statistic](https://support.sas.com/documentation/cdl/en/procstat/66703/HTML/default/procstat_freq_details69.htm) by adding the largest rank to each possible group in turn. Its two-group specialization gives the [Mann–Whitney statistic](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.mannwhitneyu.html). It rejects tied endpoint observations in these archived comparisons. The [signed-rank test](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.wilcoxon.html) enumerates all independent sign flips of the recomputed differences. Rank correlation uses [midranks](https://docs.python.org/3.12/library/statistics.html#statistics.correlation). Family adjustments follow [Holm's step-down rule](https://stat.ethz.ch/R-manual/R-devel/library/stats/html/p.adjust.html).

For the [registered bootstrap](../preregistration.md#5-hypotheses-tests-and-falsification-criteria), each replicate resamples builds independently within each level. The replay also enumerates the empirical bootstrap distribution by weighting unordered draws by their multiplicities. This removes simulation noise from the sensitivity interval. It cannot repair the poor population coverage of [percentile bootstrap intervals in small samples](https://arxiv.org/pdf/1411.5279#page=59). Single-build cells have no interval. The first look follows the registered single-build decisions even where a mathematical rank statistic exists. Historical descriptive scores and post-hoc diagnostics remain distinct from these decisions.
