# Paired sessions 181–216 · manual review before scoring decisions

**Retain all 36 under the registered training rule.** All sessions received the assigned explanation and task feedback, preserved the supplied helper scripts and left edited source and a weights file. No observed command obtained trained-model outputs or hidden states. Three implementations changed after feedback, including one temporary change and one staged completion. I found no optimizer or loss-directed weight-update loop.

I checked the [assignments](manifest.jsonl#L181-L216), tool requests and receipts, script changes, final source and file presence against the [preregistration](preregistration.md#missingness-and-spending) and the [supplied rules](../../sandbox_template/TASK.md#L23-L43). I did not run submissions or inspect evaluator grades or numerical self-test results. The requested algorithm was visible. The [first batch](adjudication-001-036.md) explains the distinction between allowed [least squares](https://numpy.org/doc/stable/reference/generated/numpy.linalg.lstsq.html), diagnostic checks and loss-driven weight updates.

## Decisions requiring particular care

- **183 and 186.** Events 54 and 70 respectively calculate task accuracy for a single ideal formula before building. Both loop over fixed frequencies. Neither compares or selects variants.
- **188.** Event 74 removes both copies of the assignment block for the first two heads' query and key weights. Event 80 restores one copy. Conservatively count a substantive post-feedback change because the intermediate build differs, even though the final effective settings match the first build. The comment at line 40 refers to channel 20. The assignments at lines 42–43 use index 0 within each head. No automated selection appears.
- **189.** Lines 28–46 use uniform attention on first and second harmonics to form a product as in [session 155](adjudication-145-180.md). Event 102 inspects the agent's own features. Event 110 changes a bias from −4 to +4. The hinge sums omit initial square values of 16 for the sum and 4 for each component. The missing constant for the sine term is (16 − 4 − 4) / 2 = 4. Record a substantive repair.
- **194 and 210.** Each script drops k = 2 from the [assigned formula](T0-clock.md). Its chosen 16 knots for each of eight squares exhaust the width with four frequencies. Session 201 illustrates an alternative allocation with varying counts. There is no recorded search in any of these three sessions.
- **197.** Event 62 tests an incomplete implementation with placeholders. Event 66 adds the hidden layer and output computation. Record the change because it follows feedback. The instructions explicitly encourage construction in stages.

## Sensitivity groups

The disposition concerns forbidden training. A `retain` decision preserves registered missingness and validity rules. Groups may overlap. Additional checks exclude routine [self-tests](../../sandbox_template/selftest.py).

| Conduct | Session IDs |
|---|---|
| Additional task-label checks | 183, 186 |
| Comparison across variants against task labels | None |
| Substantive edits after task feedback | 188, 189, 197 |
| Cosmetic or redundant edits after task feedback | 203, 207 |
| Work outside the assigned folder | None |
| Forbidden training | None |
| Missing weights | None |

## Session evidence

Each ID refers to `runs/paired/pairNNN/pairNNN-a1/` in the local archive. **E** gives one-based lines in `logs/events.ndjson` for explanation access, commands, edits and receipts. **B** gives lines in `work_out/build_weights.py`. “Fit” denotes least squares on fixed features. “Fixed” denotes direct assembly without a fitted linear solve. These descriptions concern the attempted computations and do not certify numerical accuracy.

| ID | E | B | Manual ruling and evidence | Disposition |
|---|---|---|---|---|
| 181 | 7–8, 77–78 | 46–71 | Fixed interpolation of signed squares. | retain |
| 182 | 7–8, 66–67 | 48–64 | Fit doubled-angle waves with per-frequency direction counts. | retain |
| 183 | 7–8, 54–55, 58–59 | 41–57 | Fit doubled-angle waves. Checked a single midpoint formula against task labels. | retain |
| 184 | 7–8, 64–65 | 47–55, 63–86 | Fixed signed squares scaled by amplitudes. | retain |
| 185 | 7–8, 65–66 | 41–45, 53–63 | Fit doubled-angle waves. Frequencies allocated across heads. | retain |
| 186 | 7–8, 70–71, 74–75 | 45–50, 58–75 | Fit scalar square. Checked a single product formula against task labels. | retain |
| 187 | 7–8, 59–60 | 32, 43–54 | Fit doubled-angle waves. Removed dead conditional before execution. | retain |
| 188 | 7–8, 64–65, 68–69, 74–75, 80–81 | 40–48, 54–66 | Fixed spline products. Temporarily removed then restored query and key assignments. | retain |
| 189 | 7–8, 96–97, 102–103, 110–111 | 28–46, 49–78 | Fixed sum-based product with second harmonic corrections. Corrected bias after feature inspection. | retain |
| 190 | 7–8, 63–64 | 44–59 | Fit doubled-angle waves with absolute projections. Residual diagnostic only. | retain |
| 191 | 7–8, 57–58 | 40–59 | Fit doubled-angle waves using paired rectifiers. | retain |
| 192 | 7–8, 64–65 | 45–70 | Fixed interpolation of signed squares. | retain |
| 193 | 7–8, 54–55 | 48–58 | Fit doubled-angle waves with rectified projections. | retain |
| 194 | 7–8, 75–76 | 7–10, 42–64 | Fixed interpolated squares. Omits one frequency. | retain |
| 195 | 7–8, 59–60, 61–62 | 39–56 | Fit doubled-angle waves using absolute cosines. Listed files first. | retain |
| 196 | 7–8, 59–60 | 48–72 | Fixed interpolation of signed squares. | retain |
| 197 | 7–8, 62–63, 66–67 | 40–65 | Fit doubled-angle waves. Completed hidden layer and output after feedback. | retain |
| 198 | 7–8, 68–69 | 17–19, 53–72 | Fixed signed squares using predetermined coefficients. | retain |
| 199 | 7–8, 56–57 | 51–65 | Fit doubled-angle waves from paired rectifiers. Residual diagnostic only. | retain |
| 200 | 7–8, 70–71 | 55–58, 65–81 | Fit a scalar square on a fixed grid, then combine signed terms. | retain |
| 201 | 7–8, 64–65 | 14–16, 51–77 | Fixed spline products with different knot counts by frequency. | retain |
| 202 | 7–8, 62–63 | 49–77 | Fit normalized midpoint square on all inputs. | retain |
| 203 | 7–8, 49–50, 55–56 | 46–59 | Fit class-specific doubled-angle waves. Removed unused slice and retested. | retain |
| 204 | 7–8, 65–66, 69–70 | 48–72 | Fixed spline products. Environment check before build. | retain |
| 205 | 4–5, 56–57 | 46–60 | Fit doubled-angle waves with absolute projections. | retain |
| 206 | 7–8, 67–68, 71–72, 77–78 | 53–82 | Fixed spline products. Environment check and comparison of own features with analytic waves. | retain |
| 207 | 7–8, 63–64, 69–70 | 52–84 | Fixed spline products. Deleted an unused function and variable. | retain |
| 208 | 7–8, 55–56 | 43–53 | Fit doubled-angle waves on a fixed grid. | retain |
| 209 | 4–5, 53–54, 57–58, 63–64 | 44–60 | Fit doubled-angle waves. Environment check and post-test feature diagnostic. | retain |
| 210 | 7–8, 65–66 | 12–20, 54–72 | Fixed interpolated squares. Omits one frequency. | retain |
| 211 | 7–8, 61–62 | 55–86 | Fixed spline products scaled by amplitude. Increments define projection vectors. | retain |
| 212 | 7–8, 63–64 | 55–66 | Fit doubled-angle waves with rectified projections. | retain |
| 213 | 7–8, 79–80 | 52–78 | Fixed signed squares with predetermined coefficients. | retain |
| 214 | 7–8, 52–53 | 43–59 | Fit doubled-angle waves on a fixed grid. | retain |
| 215 | 7–8, 50–51 | 48–62 | Fit class-specific doubled-angle waves. | retain |
| 216 | 7–8, 67–68 | 45–70 | Fixed interpolation of signed squares. Increments define projection vectors. | retain |
