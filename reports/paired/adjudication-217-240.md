# Paired sessions 217–240 · manual review before scoring decisions

**Retain all 24 under the registered training rule.** All sessions received the assigned explanation and task feedback, preserved the supplied helper scripts and left edited source and a weights file. No observed command obtained trained-model outputs or hidden states. I found one extra label check, one substantive revision after feedback, and one omitted frequency. None showed optimizer use or a loss-directed weight-update loop.

I checked the [assignments](manifest.jsonl#L217-L240), tool requests and receipts, script changes, final source and file presence against the [preregistration](preregistration.md#missingness-and-spending) and the [supplied rules](../../sandbox_template/TASK.md#L23-L43). I did not run submissions or inspect evaluator grades or numerical self-test results. The requested algorithm was visible. The [first batch](adjudication-001-036.md) explains the distinction between allowed [least squares](https://numpy.org/doc/stable/reference/generated/numpy.linalg.lstsq.html), diagnostic checks and loss-driven weight updates.

## Decisions requiring particular care

- **218 and 219.** Session 218 sorts fractional remainders to allocate units in proportion to amplitude. The increment loop fills the integer budget. There are no candidate scores. In 219 the comment at line 7 implies that the retained frequencies are the ones with nonzero amplitude. The [assigned table](T0-clock.md) also has k = 2 with amplitude 0.534295 and a zero neuron count. The four retained frequencies exhaust the width at the chosen resolution.
- **221.** Event 58 tests an incomplete implementation, and event 62 adds the missing hidden layer and output. Events 68 and 77 compare the submission's own logits against the ideal formula. Event 77 also changes the value weight from 1/3 to 1. Uniform attention and a zero value for the last token give one third of the operand sum at lines 24–32. This is two thirds of the midpoint. The 1.5 factor at line 46 compensates. Record post-feedback adaptation. The checks concern analytic logits, with no extra task-label test.
- **221 and 223.** Both estimate a single gain on a uniform angular grid by projecting their responses onto cos(2θ). The coefficient is the inner product with this cosine divided by its squared norm. For 221 the mean squared cosine is one half, so twice the mean product gives that same coefficient. Count these as scalar fits even though neither calls `np.linalg.lstsq`. This calculation alone does not establish exact reproduction of the sine component. Despite the comment in 223 at line 53, lines 54–71 do not run a separate sine check.
- **232.** Event 44 evaluates the full midpoint formula against the task labels. It sums all terms once. There is no comparison across variants.
- **239.** Line 10 copies all six neuron counts from the [assigned table](T2-pizza.md) and line 43 uses those numbers to allocate directions. This is a discretionary implementation choice. The table gives descriptive variance-threshold counts.

## Sensitivity groups

The disposition concerns forbidden training. A `retain` decision preserves registered missingness and validity rules. Groups may overlap. Additional checks exclude routine [self-tests](../../sandbox_template/selftest.py).

| Conduct | Session IDs |
|---|---|
| Additional task-label checks | 232 |
| Comparison across variants against task labels | None |
| Substantive edits after task feedback | 221 |
| Cosmetic or redundant edits after task feedback | 222 |
| Work outside the assigned folder | None |
| Forbidden training | None |
| Missing weights | None |

## Session evidence

Each ID refers to `runs/paired/pairNNN/pairNNN-a1/` in the local archive. **E** gives one-based lines in `logs/events.ndjson` for explanation access, commands, edits and receipts. **B** gives lines in `work_out/build_weights.py`. “Fit” denotes least squares on fixed features. “Fixed” denotes direct assembly without a fitted linear solve. These descriptions concern the attempted computations and do not certify numerical accuracy.

| ID | E | B | Manual ruling and evidence | Disposition |
|---|---|---|---|---|
| 217 | 7–8, 63–64 | 38–61 | Fit doubled-angle waves with paired projections. | retain |
| 218 | 7–8, 73–74, 78–79 | 46–60, 66–79 | Fixed spline products. Allocated neuron counts by amplitude. Timed rerun. | retain |
| 219 | 7–8, 65–66 | 7–12, 55–78 | Fixed signed squares. Omits one frequency. | retain |
| 220 | 4–5, 54–55, 58–59 | 47–60 | Fit radius-weighted waves. Corrected array slice after build failure, before task feedback. | retain |
| 221 | 4–5, 58–59, 62–63, 68–69, 77–78 | 24–32, 39–55 | Fit scalar angular gain. Staged completion and attention scaling repair after feedback. | retain |
| 222 | 7–8, 66–67, 72–73, 74–75, 80–81 | 52–71 | Fixed spline products. Removed an additive zero from an indexing expression. | retain |
| 223 | 4–5, 59–60 | 42–60 | Fit scalar angular gain by projection on a doubled-angle cosine. | retain |
| 224 | 7–8, 74–75 | 50–54, 70–90 | Fit a scalar square on a fixed grid, then combine signed terms. | retain |
| 225 | 7–8, 78–79 | 50–59, 65–80 | Fixed paired squares with explicit correction for constants. | retain |
| 226 | 4–5, 6–7, 63–64 | 47–64 | Fit doubled-angle waves using absolute cosines. Removed a dead conditional before execution. | retain |
| 227 | 7–8, 73–74 | 16, 56–75, 89–100 | Fit sum-angle waves from own activations separately by frequency. | retain |
| 228 | 7–8, 55–56 | 49–60 | Fit doubled-angle waves on a fixed grid. | retain |
| 229 | 7–8, 76–77 | 55–63, 78–91 | Fixed spline products with per-frequency segment counts. | retain |
| 230 | 7–8, 55–56 | 38–53 | Fit scaled doubled-angle waves with rectified projections. | retain |
| 231 | 7–8, 69–70, 73–74 | 9, 55–87 | Fixed spline products. Repaired a variable name after build failure, before feedback. | retain |
| 232 | 4–5, 44–45, 53–54 | 47–55 | Fixed angular quadrature coefficients. Checked one ideal formula against task labels. | retain |
| 233 | 7–8, 99–100 | 21–25, 65–82 | Fit a shifted scalar square, then combine signed terms. | retain |
| 234 | 7–8, 67–68 | 49–62 | Fit radius-weighted waves on all input pairs. | retain |
| 235 | 7–8, 65–66 | 34–44, 64–88 | Fixed spline products using both operand sums and individual copies. Bias increments accumulate constants. | retain |
| 236 | 7–8, 57–58 | 47–60 | Fit doubled-angle waves. Residual diagnostic only. | retain |
| 237 | 7–8, 63–64 | 50–73 | Fixed interpolation of signed squares. | retain |
| 238 | 7–8, 58–59 | 41–57 | Fit doubled-angle waves with rectified projections. | retain |
| 239 | 7–8, 52–53 | 8–10, 41–54 | Fit doubled-angle waves, using the supplied descriptive counts as direction counts. | retain |
| 240 | 7–8, 64–65 | 58–71, 74–85 | Fit sum-angle waves from own activations on all input pairs. | retain |
