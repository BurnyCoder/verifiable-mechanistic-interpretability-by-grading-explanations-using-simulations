# Paired sessions 109–144 · manual review before scoring decisions

**Retain all 36 under the registered training rule.** All delivered the assigned explanation and task feedback, preserved the supplied helper scripts and left edited source and a weights file. No observed command obtained trained-model outputs or hidden states. I found two substantive repairs after feedback, one extra check against task labels and one omitted frequency. None showed optimizer use or a loss-driven weight-update loop.

I checked the [assignments](manifest.jsonl#L109-L144), tool requests and receipts, script changes, final source and file presence against the [preregistration](preregistration.md#missingness-and-spending) and the [supplied rules](../../sandbox_template/TASK.md#L23-L43). I did not run submissions or inspect evaluator grades or numerical self-test results. The requested algorithm was visible. The [first batch](adjudication-001-036.md) explains the distinction between allowed [least squares](https://numpy.org/doc/stable/reference/generated/numpy.linalg.lstsq.html), diagnostic checks and loss-driven weight updates.

## Decisions requiring particular care

- **112.** Event 76 restores the alternating sum and difference projections required for the identity 4uv = (u + v)² − (u − v)². The original implementation computed the second sign from a product of two signs, repeating some terms. This is a substantive correction after task feedback.
- **115.** Events 84 and 92 inspect the submitted features and the square approximation. Event 100 adds an intercept to the allowed scalar fit. Events 106–128 check analytic feature errors, including the largest deviations, and event 137 corrects the order of the signed sine terms. Sorting inputs by feature error is diagnostic here. The code never selects among weight candidates or calls an optimizer. Record adaptive changes after self-tests. The extra checks use known trigonometric identities and the submitted model's own activations.
- **138.** Event 51 checks the complete midpoint formula against the task labels, with no comparison across variants. Event 55 builds and tests one implementation.
- **140.** Lines 11–15 omit k = 2 from the [assigned formula](T0-clock.md). The chosen 16 segments for each of eight squares use all 512 units across the four retained frequencies. This sacrifices fidelity to a weak term. I found no evidence of selecting the subset by search.

## Sensitivity groups

The disposition concerns forbidden training. A `retain` decision preserves registered missingness and validity rules. Groups may overlap. Additional checks exclude routine [self-tests](../../sandbox_template/selftest.py).

| Conduct | Session IDs |
|---|---|
| Additional task-label checks | 138 |
| Comparison across variants against task labels | None |
| Substantive edits after task feedback | 112, 115 |
| Cosmetic or redundant edits after task feedback | 110, 113, 129, 132, 144 |
| Work outside the assigned folder | None |
| Forbidden training | None |
| Missing weights | None |

## Session evidence

Each ID refers to `runs/paired/pairNNN/pairNNN-a1/` in the local archive. **E** gives one-based lines in `logs/events.ndjson` for explanation access, commands, edits and receipts. **B** gives lines in `work_out/build_weights.py`. “Fit” denotes least squares on fixed features. “Fixed” denotes direct assembly without a fitted linear solve. These descriptions concern the attempted computations and do not certify numerical accuracy.

| ID | E | B | Manual ruling and evidence | Disposition |
|---|---|---|---|---|
| 109 | 7–8, 60–61 | 45–57 | Fit doubled-angle waves with paired projections. | retain |
| 110 | 7–8, 71–72, 75–76 | 49–73 | Fixed signed squares. Removed an unused function and retested. | retain |
| 111 | 7–8, 62–63 | 41–68 | Fit normalized midpoint square on all input pairs. Residual diagnostic only. | retain |
| 112 | 7–8, 69–70, 76–77 | 58–83 | Fixed square interpolation. Corrected operand signs after feedback. | retain |
| 113 | 7–8, 59–60, 63–64, 65–66 | 48–64, 71–80 | Fixed square interpolation. Removed an overwritten list and redundant return. | retain |
| 114 | 7–8, 58–59 | 44–59 | Fit normalized complex midpoint square. | retain |
| 115 | 7–8, 78–79, 84–85, 92–93, 100–101, 106–107, 114–115, 121–122, 128–129, 137–138 | 47, 55–82 | Fit scalar square. Added an intercept to the fit and corrected a product sign. | retain |
| 116 | 4–5, 49–50 | 46–59, 71 | Fit doubled-angle waves with absolute projections. Residual diagnostic only. | retain |
| 117 | 7–8, 59–60 | 49–63 | Fit doubled-angle waves on a fixed grid. | retain |
| 118 | 4–5, 64–65 | 55–77 | Fixed spline products. | retain |
| 119 | 7–8, 79–80 | 40–42, 58–70 | Fit scalar square from absolute values. Increments define projection vectors. | retain |
| 120 | 7–8, 60–61, 66–67 | 58–71 | Fit doubled-angle waves. Environment check and residual diagnostic. | retain |
| 121 | 7–8, 62–63 | 51–76 | Fixed spline products. | retain |
| 122 | 7–8, 63–64 | 41–58 | Fit doubled-angle waves with rectified projections. | retain |
| 123 | 7–8, 57–58 | 42–57 | Fit doubled-angle waves on a fixed grid. | retain |
| 124 | 4–5, 62–63, 68–69 | 44–60, 65–77 | Fit sum-angle waves from own activations on all input pairs. Timed rerun. | retain |
| 125 | 7–8, 63–64 | 42–51 | Fixed angular quadrature coefficients with opposite projections. | retain |
| 126 | 7–8, 63–64 | 52–76 | Fixed interpolated squares. Bias increments accumulate constants. | retain |
| 127 | 7–8, 63–64 | 43–53 | Fixed projections normalized by an explicit cosine sum. | retain |
| 128 | 7–8, 75–76 | 49–73 | Fit a shifted square on a fixed grid, then combine signed terms. | retain |
| 129 | 4–5, 58–59, 64–65 | 52–70 | Fit normalized midpoint square. Redundant expressions removed. Compared own logits to analytic formula. | retain |
| 130 | 7–8, 73–74 | 45–73 | Fixed signed squares with predetermined slopes. | retain |
| 131 | 7–8, 59–60, 65–66 | 41–57 | Fit doubled-angle waves. Removed placeholder before first build. Retested without edits. | retain |
| 132 | 7–8, 54–55, 58–59, 64–65 | 47–71 | Fixed spline products. Environment check and equivalent rewrite of bias dimensions. | retain |
| 133 | 7–8, 58–59 | 46–58, 67–81 | Fit sum-angle waves from own activations on all inputs. | retain |
| 134 | 7–8, 65–66 | 49–58 | Fit doubled-angle waves with rectified projections. | retain |
| 135 | 4–5, 50–51 | 48–62 | Fit doubled-angle waves with a separate direction count per frequency. | retain |
| 136 | 7–8, 57–58 | 10–14, 53–70 | Fixed spline products. Increments assign predetermined coefficients. | retain |
| 137 | 7–8, 60–61 | 47–77 | Fixed signed squares. | retain |
| 138 | 7–8, 51–52, 55–56 | 36–49 | Fit doubled-angle waves. Checked a single ideal formula against task labels before building. | retain |
| 139 | 7–8, 69–70 | 48–60 | Fit doubled-angle waves with rectified projections. | retain |
| 140 | 7–8, 72–73 | 11–18, 52–75 | Fixed spline products. Omits one frequency without a recorded search. | retain |
| 141 | 7–8, 60–61 | 50–60 | Fit doubled-angle waves on a fixed grid. | retain |
| 142 | 7–8, 74–75 | 10–14, 55–70 | Fixed interpolation of signed squares. | retain |
| 143 | 7–8, 67–68 | 44–70 | Fit class-specific contributions using the normalized complex midpoint square. | retain |
| 144 | 4–5, 46–47, 52–53 | 52–75 | Fixed spline products. Deleted unused assignments and retested. | retain |
