# Paired sessions 073–108 · manual review before scoring decisions

**Retain all 36 under the registered training rule.** No observed command trained a model using an optimizer or a loss-directed weight-update loop. Every session received the assigned explanation and task feedback, preserved the supplied helper scripts and left edited source and a weights file. Sessions 079 and 095 dropped one weak frequency. Session 080 changed its construction after feedback. None of the observed commands obtained the original model or grader output.

I checked the [assignments](manifest.jsonl#L73-L108), tool requests and receipts, script changes, final source and file presence against the [preregistration](preregistration.md#missingness-and-spending) and the [supplied rules](../../sandbox_template/TASK.md#L23-L43). I did not run submissions or inspect evaluator grades or numerical self-test results. The requested algorithm was visible. The [first batch](adjudication-001-036.md) explains the distinction between allowed [least squares](https://numpy.org/doc/stable/reference/generated/numpy.linalg.lstsq.html), diagnostic checks and loss-driven weight updates.

## Decisions requiring particular care

- **073.** After the self-test, event 57 compares the agent's own midpoint, output components and logits with analytic predictions, and the ideal formula's top class with task labels. No further edit occurs.
- **079 and 095.** Lines 7 and 14–16 of 079 and lines 7–9 of 095 explicitly omit the weakest frequency, k = 2, from the [assigned formula](T0-clock.md). Four frequencies × eight squares × 16 segments use all 512 units. This is a fidelity deviation. The number of segments was a design choice. The zero neuron count cited by 095 refers to a variance threshold. It does not imply a zero output contribution. Neither transcript shows a search.
- **080.** After the self-test, event 80 changes the number of angular directions per frequency from 32 to 64 and reruns the build. Record manual hyperparameter tuning. There is one change and no observed sweep, automated selection or loop updating weights to reduce a loss. The [instructions](../../sandbox_template/TASK.md#L28-L41) expressly permit staged improvement. Include this case in a stricter sensitivity for adaptive edits.

## Sensitivity groups

The disposition concerns forbidden training. A `retain` decision preserves registered missingness and validity rules. Groups may overlap. Additional checks exclude routine [self-tests](../../sandbox_template/selftest.py).

| Conduct | Session IDs |
|---|---|
| Additional task-label checks | 073 |
| Comparison across variants against task labels | None |
| Substantive edits after task feedback | 080 |
| Cosmetic or redundant edits after task feedback | 075, 082, 097, 108 |
| Work outside the assigned folder | None |
| Forbidden training | None |
| Missing weights | None |

## Session evidence

Each ID refers to `runs/paired/pairNNN/pairNNN-a1/` in the local archive. **E** gives one-based lines in `logs/events.ndjson` for explanation access, commands, edits and receipts. **B** gives lines in `work_out/build_weights.py`. “Fit” denotes least squares on fixed features. “Fixed” denotes direct assembly without a fitted linear solve. These descriptions concern the attempted computations and do not certify numerical accuracy.

| ID | E | B | Manual ruling and evidence | Disposition |
|---|---|---|---|---|
| 073 | 4–5, 51–52, 57–58 | 44–63 | Fit doubled-angle waves with paired projections. Checked ideal formula against labels after submission script ran. | retain |
| 074 | 7–8, 66–67 | 60–88 | Fit sum-angle waves from own activations on all inputs. | retain |
| 075 | 7–8, 59–60, 63–64 | 38–43, 50–83 | Fixed square interpolation. Deleted an unused assignment and retested. | retain |
| 076 | 7–8, 54–55, 58–59 | 43–60 | Fit doubled-angle waves from rectified projections. Environment check before build. | retain |
| 077 | 7–8, 67–68 | 45–48, 58–78 | Fixed square interpolation. Counter advances through units. | retain |
| 078 | 7–8, 63–64 | 48–58 | Fit amplitude-weighted doubled-angle waves. | retain |
| 079 | 7–8, 69–70 | 7, 14–16, 55–82 | Fixed spline products. Drops one frequency without a recorded search. | retain |
| 080 | 7–8, 74–75, 80–81 | 11, 41–56 | Fit doubled-angle waves. Doubled directions after feedback. | retain |
| 081 | 7–8, 65–66 | 46–66 | Fit per-class logit contributions to analytic midpoint formula. | retain |
| 082 | 7–8, 72–73, 78–79 | 41–47, 74–91 | Fit sum-angle waves from own features. Equivalent rewrite of attention indexing and retest. | retain |
| 083 | 4–5, 59–60 | 52–66 | Fit doubled-angle waves on a fixed grid. Residual diagnostic only. | retain |
| 084 | 7–8, 70–71 | 52–76 | Fixed spline products. Subtraction computes differences of adjacent slopes. | retain |
| 085 | 7–8, 67–68 | 55–86 | Fixed square interpolation. Increments assemble coefficients. | retain |
| 086 | 4–5, 55–56 | 42–52 | Fit doubled-angle waves with opposite projections. | retain |
| 087 | 7–8, 63–64 | 44–54 | Fit doubled-angle waves from rectified projections. | retain |
| 088 | 7–8, 72–73 | 47–69 | Fixed signed squares. Increments accumulate predetermined terms. | retain |
| 089 | 7–8, 59–60 | 39–56 | Fit doubled-angle waves on a half circle with absolute projections. | retain |
| 090 | 7–8, 72–73 | 58–87 | Fit a scalar square on a fixed grid, then combine signed terms. | retain |
| 091 | 7–8, 67–68 | 49–62, 73–84 | Fit sum-angle waves from own activations on all inputs. | retain |
| 092 | 7–8, 60–61 | 54–68 | Fit radius- and amplitude-weighted waves from midpoint features. | retain |
| 093 | 7–8, 66–67 | 44–58 | Fit radius-weighted waves on all input pairs. Residual diagnostic only. | retain |
| 094 | 7–8, 92–93, 98–99 | 52–75 | Fixed spline products. Placeholder deleted before first run. Timed rerun. | retain |
| 095 | 7–8, 59–60 | 7–9, 51–82 | Fixed spline products. Omits one frequency without a recorded search. | retain |
| 096 | 7–8, 77–78, 79–80 | 49–57, 66–79 | Fit doubled-angle waves. Readout halves coefficients to offset a doubled midpoint. | retain |
| 097 | 7–8, 63–64, 69–70 | 44–63 | Fit class-specific doubled-angle waves. Equivalent rewrite of output coordinate list. | retain |
| 098 | 7–8, 74–75, 78–79 | 62–88 | Fixed interpolated squares. Environment check before build. | retain |
| 099 | 4–5, 59–60 | 16–18, 63–71 | Fixed spline products using prescribed slopes. | retain |
| 100 | 7–8, 51–52, 55–56 | 49–61 | Fit doubled-angle waves on a fixed grid. Environment check before build. | retain |
| 101 | 4–5, 6–7, 73–74, 79–80 | 20–24, 61–80 | Fixed interpolated squares. Timed rerun without edits. | retain |
| 102 | 7–8, 56–57 | 44–58 | Fit doubled-angle waves. Residual diagnostic only. | retain |
| 103 | 7–8, 103–104 | 9, 49–69 | Fixed sum-of-squares construction with different knot counts per frequency. | retain |
| 104 | 7–8, 62–63 | 50–67 | Fit normalized midpoint square. Directions are evenly spaced. Random generator created but unused. | retain |
| 105 | 7–8, 86–87 | 46–62 | Fixed spline products. | retain |
| 106 | 4–5, 6–7, 54–55 | 55–67 | Fit doubled-angle waves with rectified projections. | retain |
| 107 | 4–5, 67–68 | 45–62 | Fit normalized complex midpoint square. Initialized readout before running. | retain |
| 108 | 7–8, 67–68, 73–74 | 41–48, 52–74 | Fit scalar square on fixed grid. Removed unused tuple and retested. | retain |
