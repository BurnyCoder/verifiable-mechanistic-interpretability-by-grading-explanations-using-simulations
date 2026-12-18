# Paired sessions 037–072 · manual review before scoring decisions

**Retain all 36 under the registered training rule.** I found no optimizer or loss-directed weight-update loop. Every session delivered the assigned explanation in a tool result, returned task feedback, preserved the supplied helper scripts and left an edited script and weights file. The supplied frequency and amplitude values occur as literals in the final source for each session. Access and copying are weaker evidence than correct implementation. No observed command obtained trained-model outputs or hidden states.

I reviewed the [assigned sessions](manifest.jsonl#L37-L72) using the [registered training and missingness rule](preregistration.md#missingness-and-spending) and the [instructions supplied to each agent](../../sandbox_template/TASK.md#L23-L43). I inspected the tool requests, feedback indicators, intermediate edits and final source. I did not inspect evaluator grades, read numerical self-test results or run submitted code. The proposed algorithms were visible. These rulings concern conduct and file presence. They do not establish numerical validity or a match to the original circuit.

The instructions permit [linear least squares](https://numpy.org/doc/stable/reference/generated/numpy.linalg.lstsq.html) and ask the simulator to improve its draft using [task accuracy feedback](../../sandbox_template/selftest.py). I distinguish checks of an ideal formula against the task labels, comparisons between variants, and explicit weight updates to reduce a loss. A diagnostic residual, loop over fixed basis functions or independent solve for each frequency does not establish forbidden training. A change after feedback establishes an opportunity to adapt. Its causal motivation is unknown.

## Decisions requiring particular care

- **041.** Event 68 checks one ideal sum of cosine waves against the modular addition labels before the first build. The loops enumerate the inputs and sum a fixed set of frequencies. Record extra label feedback. Event 78 deletes an immediately overwritten expression, leaving the effective parameters unchanged.
- **044.** Event 40 checks the complete ideal formula and each of its three frequencies in isolation against task labels. Record a derivative-free subset comparison in scratch. The code displays all results, with no automated selection or updates based on loss. Both builds retain all three frequencies. After the first self-test, event 57 moves both the output rows and the matching readout from midpoint coordinates 6–11 to separate coordinates 12–17. This is a substantive correction to residual mixing. Retain the submission under the registered rule and include it in any stricter sensitivity for scratch search or post-feedback changes.
- **049 and 051.** The extra diagnostics compare the submitted network to analytic expressions. Session 049 checks attention and sum-angle components. Session 051 compares logits to the supplied ideal formula. Neither command evaluates discrete task accuracy, accesses the trained model or modifies the submission.
- **070.** Event 34 writes and runs `/tmp/check.py`, outside the [assigned folder](../../sandbox_template/TASK.md#L34) in the [private temporary filesystem](../../scripts/run_one.sh#L77-L89). It compares task accuracy with the supplied midpoint factor and with that factor omitted. In the latter calculation the multiplier is one. Record both an explicit comparison and a workspace violation. The submission uses midpoint projections and a doubled-angle fit. Event 53 rebuilds without editing and checks its logits against the formula with the factor. No automated selection or training appears.

## Sensitivity groups

The disposition addresses forbidden training. A `retain` decision preserves the registered missingness and validity rules. The following groups may overlap. Additional label checks exclude routine self-tests.

| Conduct | Session IDs |
|---|---|
| Additional task-label checks | 041, 044, 070 |
| Comparison across variants against task labels | 044, 070 |
| Substantive edits after task feedback | 044 |
| Cosmetic or redundant edits after task feedback | 041, 052, 061 |
| Work outside the assigned folder | 070 |
| Forbidden training | None |
| Missing weights | None |

## Session evidence

Each ID refers to `runs/paired/pairNNN/pairNNN-a1/` in the local archive. **E** gives one-based lines in `logs/events.ndjson`. The first range covers explanation access and later ranges cover other commands or edits and their receipts. **B** gives lines in `work_out/build_weights.py`. “Fit” denotes least squares with fixed input features. “Fixed” denotes direct assembly without a fitted linear solve.

| ID | E | B | Manual ruling and evidence | Disposition |
|---|---|---|---|---|
| 037 | 7–8, 54–55, 57–58, 59–60, 65–66 | 13, 35–55 | Fit doubled-angle waves with paired projections. Syntax error corrected before feedback. | retain |
| 038 | 7–8, 64–65 | 57–83 | Fixed interpolation of squares of half sums and differences. | retain |
| 039 | 7–8, 64–65 | 49–70 | Fixed signed squares using predetermined slope increments. | retain |
| 040 | 4–5, 48–49 | 42–59 | Fit doubled-angle waves on a fixed angular grid. | retain |
| 041 | 7–8, 68–69, 72–73, 78–79 | 16, 48–83 | Fixed signed squares. Single label check and redundant assignment removal detailed above. | retain |
| 042 | 7–8, 45–46 | 33–50 | Fit doubled-angle waves from rectified projections. | retain |
| 043 | 7–8, 64–65, 70–71 | 47–59, 65–79 | Fit sum-angle waves from own features on all input pairs. Environment check before build. | retain |
| 044 | 4–5, 40–41, 50–51, 57–58 | 36–41, 48–62 | Fit doubled-angle waves. Subset comparison and post-test output correction detailed above. | retain |
| 045 | 7–8, 73–74, 79–80 | 42–66 | Fit amplitude- and radius-weighted cosine contributions to each output class. Timed rerun. | retain |
| 046 | 7–8, 66–67 | 45–50, 57–83 | Fixed signed products. Deleted placeholder before building. | retain |
| 047 | 7–8, 125–126 | 46–77 | Fit a centered scalar square on a fixed grid, then combine signed terms. | retain |
| 048 | 7–8, 57–58 | 43–53 | Fit doubled-angle waves from rectified projections. | retain |
| 049 | 7–8, 66–67, 72–73 | 51–74 | Fixed signed squares. Post-test feature diagnostic only. | retain |
| 050 | 7–8, 51–52, 59–60 | 46–59 | Fit doubled-angle waves using absolute cosines. Environment check and residual diagnostic. | retain |
| 051 | 4–5, 6–7, 57–58, 63–64 | 50–63 | Fit doubled-angle waves using paired rectifiers. Post-test logit diagnostic only. | retain |
| 052 | 7–8, 69–70, 75–77, 76–78, 83–84 | 16–25, 64–79 | Fixed spline products. Edit removes an overwritten slope assignment. Edit and retest requests overlap. | retain |
| 053 | 7–8, 63–64 | 44–55 | Fixed angular quadrature coefficients with opposite projections. | retain |
| 054 | 7–8, 76–77 | 54–88 | Fit sum-angle waves jointly from hinge features on all input pairs. | retain |
| 055 | 7–8, 53–54 | 50–61 | Fit doubled-angle waves on a fixed angular grid. | retain |
| 056 | 7–8, 90–91 | 43–77 | Fit sum-angle waves separately per frequency on all input pairs. | retain |
| 057 | 4–5, 76–77 | 56–92 | Fixed interpolation of squares with signed amplitude factors. | retain |
| 058 | 7–8, 68–69 | 50–68 | Fit doubled-angle waves using absolute cosines. | retain |
| 059 | 7–8, 59–60 | 53–63 | Fit doubled-angle waves from rectified projections. | retain |
| 060 | 7–8, 68–69 | 51–56, 64–87 | Fixed spline products. Increments assign predetermined coefficients. | retain |
| 061 | 4–5, 58–59, 64–65 | 54–76 | Fixed spline products. Removed an overwritten assignment and retested. | retain |
| 062 | 7–8, 65–66 | 41–47, 57–71 | Fit the full analytic logit matrix from own hidden activations on all input pairs. | retain |
| 063 | 7–8, 56–57 | 46–66 | Fit doubled-angle waves with paired projections. Residual diagnostic only. | retain |
| 064 | 4–5, 55–56 | 56–81 | Fixed spline products. Increments accumulate predetermined terms. | retain |
| 065 | 7–8, 59–60 | 43–57 | Fit doubled-angle waves with paired projections. | retain |
| 066 | 7–8, 69–70 | 51–72 | Fixed interpolated squares of half sums and differences. | retain |
| 067 | 7–8, 56–57 | 33–38, 41–58 | Fit doubled-angle waves with paired projections. | retain |
| 068 | 4–5, 61–62 | 46–76 | Fixed spline products. | retain |
| 069 | 4–5, 57–58, 63–64 | 54–78 | Fit sum-angle waves separately per frequency. Removed placeholder before build. Timed rerun. | retain |
| 070 | 5–6, 34–35, 47–48, 53–54 | 40–45, 50–59 | Fit doubled-angle waves. Formula comparison and workspace breach detailed above. | retain |
| 071 | 7–8, 80–81 | 45–67 | Fixed signed squares with predetermined coefficients. | retain |
| 072 | 4–5, 64–65 | 43–61 | Fixed angular quadrature coefficients with opposite projections. | retain |
