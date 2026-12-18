# Paired sessions 145–180 · manual review before scoring decisions

**Retain all 36 under the registered training rule.** All sessions received the assigned explanation and task feedback, preserved the supplied helper scripts and left edited source and a weights file. I observed no original-model data access, optimizer or loop updating weights to reduce a loss. Three substantial changes followed task feedback, including one staged completion.

I checked the [assignments](manifest.jsonl#L145-L180), tool requests and receipts, script changes, final source and file presence against the [preregistration](preregistration.md#missingness-and-spending) and the [supplied rules](../../sandbox_template/TASK.md#L23-L43). I did not run submissions or inspect evaluator grades or numerical self-test results. The requested algorithm was visible. The [first batch](adjudication-001-036.md) explains the distinction between allowed [least squares](https://numpy.org/doc/stable/reference/generated/numpy.linalg.lstsq.html), diagnostic checks and loss-driven weight updates.

## Decisions requiring particular care

- **151.** Line 73 explicitly constructs the task labels as the operand sum modulo P. Lines 75–82 convert them into sine and cosine targets for an allowed linear fit over all inputs. For integer k the angle difference from using the unreduced sum is a multiple of 2π. This is label information in construction. There is no additional task accuracy test, so the session falls outside the additional label-check group.
- **152.** Event 48 builds an attention stage, invokes the self-test and checks one midpoint against its formula. Event 52 adds the remaining hidden layer and output computation. Count the change as substantive under the timing criterion. The task calls for staged construction. The transcript does not show candidate search.
- **155.** Equal attention on operands is consistent with the [assigned product formula](T0-clock.md) here. For unit complex inputs u and v, the identity uv = ((u + v)² − (u² + v²)) / 2 allows summed input features plus second harmonics to form the product. Lines 32–55 encode both harmonics and route a correction into the output coordinates. Lines 63–78 approximate the square terms. Symmetric attention alone would be a poor classifier of this implementation. Event 97 removes a loop with no operational body.
- **159.** Event 67 checks the agent's own features against analytic waves. Event 74 moves the query marker from coordinate 40 to 100. The previous location overlapped the second operand copy in coordinates 36–41. This substantive repair follows feedback.
- **162.** Lines 49–69 draw random directions with seed zero and use five fixed quantiles as projection thresholds. All enter the linear fit. There is no selection among seeds or thresholds.
- **166.** Event 74 compares the submitted top class to the [ideal formula's](T2-clock.md) top class after the last edit. Count this as an additional label check by mathematical equivalence. With positive amplitudes the sum of cosines reaches its upper bound at the modular sum. Each supplied frequency is coprime to 113, so every other candidate falls strictly below it in exact arithmetic. The agent did not request the literal label vector. No later edit occurs.
- **169.** After the first self-test, event 86 repairs a sign in a difference term. Event 88 rechecks the submission and compares the ideal formula's top class with task labels. There is no subsequent revision. Sessions 172 and 173 also repair source, but after build failures and before any recorded task feedback.

## Sensitivity groups

The disposition concerns forbidden training. A `retain` decision preserves registered missingness and validity rules. Groups may overlap. Additional checks exclude routine [self-tests](../../sandbox_template/selftest.py).

| Conduct | Session IDs |
|---|---|
| Additional task-label checks | 166, 169 |
| Comparison across variants against task labels | None |
| Substantive edits after task feedback | 152, 159, 169 |
| Cosmetic or redundant edits after task feedback | 146, 154, 155, 179 |
| Work outside the assigned folder | None |
| Forbidden training | None |
| Missing weights | None |

## Session evidence

Each ID refers to `runs/paired/pairNNN/pairNNN-a1/` in the local archive. **E** gives one-based lines in `logs/events.ndjson` for explanation access, commands, edits and receipts. **B** gives lines in `work_out/build_weights.py`. “Fit” denotes least squares on fixed features. “Fixed” denotes direct assembly without a fitted linear solve. These descriptions concern the attempted computations and do not certify numerical accuracy.

| ID | E | B | Manual ruling and evidence | Disposition |
|---|---|---|---|---|
| 145 | 4–5, 52–53 | 42–61 | Fit doubled-angle waves with rectified projections. Residual diagnostic only. | retain |
| 146 | 4–5, 51–52, 57–58 | 48–54, 68–84 | Fixed spline products. Removed an unused function and redundant terms. | retain |
| 147 | 7–8, 68–69 | 9–13, 43–60 | Fit doubled-angle waves, then combine into class-specific coefficients. | retain |
| 148 | 7–8, 66–67 | 13–14, 59–83 | Fixed products from signed pairs of interpolated squares. | retain |
| 149 | 7–8, 59–60 | 39–64 | Fit radius-weighted waves on all input pairs. Residual diagnostic only. | retain |
| 150 | 7–8, 64–65 | 59–85 | Fixed spline products. | retain |
| 151 | 8–9, 19–20, 80–81 | 45–62, 68–82 | Fit sum-angle waves from own activations. Explicit modular labels in formula construction. | retain |
| 152 | 4–5, 48–49, 52–53 | 36–47, 51–70 | Fit doubled-angle waves. Completed output stage after self-test and midpoint check. | retain |
| 153 | 4–5, 51–52 | 32, 52–62 | Fit doubled-angle waves on a fixed grid. Corrected bias allocation before execution. | retain |
| 154 | 7–8, 64–65, 70–71 | 36–38, 49–75 | Fixed spline products. Removed unused assignment. | retain |
| 155 | 4–5, 93–94, 97–98 | 32–55, 63–78 | Fixed signed squares of sums with second harmonic corrections. Deleted a loop containing only pass. | retain |
| 156 | 4–5, 59–60 | 46–64 | Fit doubled-angle waves. Residual diagnostic only. | retain |
| 157 | 4–5, 57–58 | 51–73 | Fixed products from signed interpolated squares. | retain |
| 158 | 4–5, 52–53 | 42–56 | Fit doubled-angle waves with rectified projections. | retain |
| 159 | 7–8, 61–62, 67–68, 74–75 | 15–17, 30–44, 70–81 | Fixed spline products. Moved a query marker out of the operand coordinates. | retain |
| 160 | 7–8, 59–60 | 45–66 | Fit radius-weighted waves from absolute midpoint projections. | retain |
| 161 | 7–8, 68–69 | 11–12, 50–61 | Fixed signed squares. | retain |
| 162 | 7–8, 68–69, 74–75 | 43–75 | Fit normalized midpoint square. Seeded directions and predetermined projection quantiles. Timed rerun. | retain |
| 163 | 7–8, 61–62 | 38–54 | Fit doubled-angle waves with rectified projections. | retain |
| 164 | 7–8, 82–83 | 51–75 | Fixed spline products. Increments assign predetermined coefficients. | retain |
| 165 | 7–8, 60–61 | 44–56 | Fit class-specific doubled-angle waves. | retain |
| 166 | 4–5, 68–69, 74–75 | 21–29, 64–85 | Fit scalar square. After building, checked top-class agreement with the ideal formula. | retain |
| 167 | 7–8, 58–59 | 43–60 | Fit doubled-angle waves and scale coefficients by amplitude. | retain |
| 168 | 4–5, 6–7, 56–57 | 58–90 | Fixed spline products. Segment counts indexed by frequency. | retain |
| 169 | 7–8, 79–80, 86–87, 88–89, 94–95 | 65–79 | Fixed spline products. Corrected a sign and later checked ideal labels. | retain |
| 170 | 7–8, 63–64 | 46–61 | Fit radius-weighted waves on all input pairs. | retain |
| 171 | 7–8, 57–58, 61–62 | 15–18, 53–71 | Fixed signed squares. Environment check before build. | retain |
| 172 | 7–8, 59–60, 65–66 | 39–45, 55–60 | Fit doubled-angle waves. Shared units across both output channels after build error, before feedback. | retain |
| 173 | 7–8, 64–65, 70–71 | 52–92 | Fit sum-angle waves on all inputs. Repaired array dimensions after build error, before feedback. | retain |
| 174 | 4–5, 55–56 | 46–62 | Fit doubled-angle waves. Residual diagnostic only. | retain |
| 175 | 4–5, 56–57, 62–63 | 31–40, 48–59 | Fit doubled-angle waves scaled for summed inputs. Compared logits with the supplied formula. | retain |
| 176 | 7–8, 78–79 | 44–58, 61–77 | Fit sum-angle waves jointly on all inputs. | retain |
| 177 | 4–5, 57–58 | 56–86 | Fixed interpolation of squares of half sums and differences. | retain |
| 178 | 7–8, 52–53 | 44–54 | Fit doubled-angle waves on a fixed grid. | retain |
| 179 | 7–9, 58–59, 64–65 | 44–74 | Fit scalar square on fixed grid. Deleted unused term list and retested. | retain |
| 180 | 4–5, 48–49 | 27–32, 39–56 | Fit doubled-angle waves on one seeded sample of angles. No seed search. | retain |
