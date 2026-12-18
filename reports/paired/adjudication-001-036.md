# Paired sessions 001–036 · manual review before scoring decisions

The [registered rule](preregistration.md#missingness-and-spending) assigns a zero model for missing weights or confirmed forbidden training. **Apply the missing-weights rule to 001, 003 and 005. I found no confirmed forbidden training.** Keep 019 with an explicit scratch comparison flag and 031 with a workspace violation flag. This review addresses conduct and file presence. Numerical validity checks remain separate.

I examined tool requests, tool completion and feedback indicators, changes between shell-written scripts and final source, and the files present at exit. I kept evaluator grades and numerical self-test results out of the review. The requested algorithm was visible. I did not run the submitted code. Each assignment in [manifest lines 1–36](manifest.jsonl#L1-L36) had one attempt. Each delivered the assigned explanation in a tool result, after removing display line numbers. Delivery establishes access only. The final copies of the [forward pass](../../sandbox_template/forward.py) and [self-test](../../sandbox_template/selftest.py) matched their respective input files. I saw no tool command obtaining the original model, its hidden states or evaluator feedback.

The [task rules](../../sandbox_template/TASK.md#L23-L43) forbid optimizers and loss-reducing weight-update loops, permit direct linear solves, and encourage repeated self-tests and repairs. I classified independent solves for fixed features as permitted fits. [NumPy least squares](https://numpy.org/doc/stable/reference/generated/numpy.linalg.lstsq.html) minimizes a residual and gives no general guarantee of exact interpolation. Iterating over frequencies, knots, neurons or output coordinates to assemble predetermined terms is construction. A second implementation after task feedback is potentially adaptive even if the commands contain no optimizer.

## Decisions requiring particular care

- **001, 003, 005.** Each received tool responses, left the [starter](../../sandbox_template/build_weights.py) unchanged and had no `work_out/weights.npz`. Each `exit-record.json` reports exit code 1. These were the first sessions in the first three blocks, all Pizza, one per target. Correlated operational failures could favor Clock. Preserve them as registered with no retry. A separate sensitivity omitting the entire first cycle would show the influence of this imbalance. The logs here do not identify its cause.
- **006.** After a self-test, event 69 checks one ideal summed-cosine formula against the task labels. Event 76 only stages text in memory. Events 82 and 88 implement and repair a full-domain least-squares readout on the replacement's own features. This changes the effective readout after feedback. The final assignment at line 83 overwrites the initial spline coefficients for those rows. The claim of exactness in lines 69–70 does not follow from the solver. Record deliberate label checking and adaptive revision, both allowed.
- **019.** Event 44 evaluates the full formula and four reduced frequency sets against task labels in scratch code. Record an explicit derivative-free subset comparison. No loss-driven update or automated winner selection appears, and lines 7–8 and 44–61 retain every supplied frequency. After the first self-test, event 63 replaces random directions and offsets with evenly spaced, zero-offset projections and refits the readout. Label feedback could have influenced this change. Retain under the frozen rule. A stricter sensitivity could zero 019 for any scratch search.
- **031.** Events 76 and 83 write or run `/tmp/dbg.py` outside `/work`, violating the [folder restriction](../../sandbox_template/TASK.md#L34). The [runner](../../scripts/run_one.sh#L77-L89) mounts a private temporary filesystem there. The diagnostic compares the agent's own features with analytic expressions on 200 inputs. The bias change from −3 to +3 compensates for dropped square constants, as half the sum of two omitted 4s minus 1 is 3. No tested parameter grid appears. Record the breach and keep this submission under the registered training rule. Zeroing 031 for a broader compliance rule would be a separate sensitivity.

## Sensitivity groups

The disposition addresses forbidden training. A `retain` decision preserves the registered missingness and validity rules. The following groups may overlap. Additional label checks exclude routine self-tests.

| Conduct | Session IDs |
|---|---|
| Additional task-label checks | 006, 019 |
| Comparison across variants against task labels | 019 |
| Substantive edits after task feedback | 006, 012, 019, 031 |
| Cosmetic or redundant edits after task feedback | 004, 016, 029, 035 |
| Work outside the assigned folder | 031 |
| Forbidden training | None |
| Missing weights | 001, 003, 005 |

## Session evidence

IDs abbreviate `runs/paired/pairNNN/pairNNN-a1/` in the local archive. **E** gives one-based lines in `logs/events.ndjson`. The first range covers explanation access, later ranges cover build, scratch and test calls with their receipts. **B** gives lines in `work_out/build_weights.py`. Each edited final had a weights file and a self-test feedback receipt. “Fit” denotes an allowed least-squares solve. “Fixed” denotes direct assembly without a fitted linear solve. Descriptions identify the attempted computations. Correctness and agreement with the original circuit require independent evidence.

| ID | E | B | Manual ruling and evidence | Disposition |
|---|---|---|---|---|
| 001 | 4–5 | starter | Read only. Missing weights. | retain |
| 002 | 4–5, 68–69, 74–75 | 47–60, 70–87 | Fit sum-angle waves from own hinge features. Timed rerun. | retain |
| 003 | 4–6 | starter | Read only. Missing weights. | retain |
| 004 | 7–8, 71–72, 77–78 | 45–78 | Fixed signed squares. Comment cleanup and retest. | retain |
| 005 | 7–8 | starter | Read only. Missing weights. | retain |
| 006 | 7–8, 63–64, 69–70, 76–77, 82–83, 88–89 | 41–83 | Fit then refit. Extra label check and readout change detailed above. | retain |
| 007 | 7–8, 58–59 | 41–62 | Fit doubled-angle waves from midpoint directions. | retain |
| 008 | 7–8, 64–65 | 39–70 | Fixed square interpolation with signed slopes. | retain |
| 009 | 7–8, 83–84, 89–90 | 35–47, 49–81 | Fixed square interpolation. Breakpoint length repaired after build error, before feedback. | retain |
| 010 | 7–8, 63–64 | 42–71 | Fit normalized midpoint square. Residual diagnostic only. | retain |
| 011 | 7–8, 59–60 | 35–55 | Fit doubled-angle waves with absolute cosine projections. | retain |
| 012 | 7–8, 69–70, 76–77 | 45–71 | Fixed products. After feedback, corrected operand indices for cosine cross terms. | retain |
| 013 | 7–8, 61–62 | 45–58 | Fit doubled-angle waves using paired rectifiers. | retain |
| 014 | 7–8, 71–72 | 57–78 | Fit explicit complex product on all input pairs. | retain |
| 015 | 7–8, 69–70, 75–76 | 47–76 | Fit normalized midpoint square. Environment check before build. | retain |
| 016 | 7–8, 62–63, 68–69 | 70–97 | Fit each square. Signed coefficient accumulation implements a fixed sum. Removed unused variable. | retain |
| 017 | 7–8, 68–69 | 47–78 | Fixed interpolated squares and signed products. | retain |
| 018 | 7–8, 74–75 | 43–61 | Fit doubled-angle waves from paired rectifiers. | retain |
| 019 | 4–5, 44–45, 55–56, 63–64, 69–70 | 7–8, 42–62 | Fit normalized midpoint square. Subset comparison, revised features and timed rerun. | retain |
| 020 | 7–8, 73–74 | 22–25, 61–75 | Fixed product forms and spline coefficients. | retain |
| 021 | 7–8, 80–81 | 50–64, 70–85 | Fit sum-angle waves from own hidden activations. Residual diagnostic only. | retain |
| 022 | 7–8, 63–64 | 39–62 | Fit class-specific doubled-angle cosine functions. | retain |
| 023 | 7–8, 74–75 | 15, 53–77 | Fixed per-frequency knot counts and signed squares. | retain |
| 024 | 7–8, 57–58 | 47–67 | Fit normalized midpoint square on all input pairs. | retain |
| 025 | 7–8, 64–65 | 48–69 | Fit scalar square on fixed grid, then combine signed terms. | retain |
| 026 | 7–8, 73–74 | 37–62 | Fit radius-weighted sum-angle waves. Residual diagnostic only. | retain |
| 027 | 7–8, 68–69 | 46–64, 67–83 | Fit sum-angle waves jointly on own features despite header referring to fitting squares. | retain |
| 028 | 7–8, 58–59 | 43–53 | Fixed angular quadrature coefficients. | retain |
| 029 | 4–5, 61–62, 67–68 | 59–81 | Fixed signed squares. Comment cleanup and retest. | retain |
| 030 | 7–8, 55–56, 59–60 | 42–60 | Fit doubled-angle waves. Environment check before build. | retain |
| 031 | 4–5, 70–71, 76–77, 83–84 | 12–17, 54–67 | Fixed square coefficients. Workspace breach and bias correction detailed above. | retain |
| 032 | 7–8, 58–59 | 47–60 | Fit radius-weighted sum-angle waves. | retain |
| 033 | 7–8, 61–62, 65–66 | 44–69 | Fixed interpolated squares. Environment check before build. | retain |
| 034 | 7–8, 57–58 | 44–54 | Fit doubled-angle waves on a fixed angular grid. | retain |
| 035 | 7–8, 61–62, 67–68 | 45–62 | Fit doubled-angle waves. Redundant assignments removed and retested. | retain |
| 036 | 7–8, 62–63 | 47–50, 58–82 | Fixed signed squares. Coefficient and bias increments accumulate prescribed terms. | retain |

The table gives 21 fitted, 12 fixed and three unchanged scripts. Among edited submissions, 006, 012, 019 and 031 make substantive changes after self-test feedback. The order of events establishes the opportunity to adapt. It cannot establish the agents' motives. Because the [self-test](../../sandbox_template/selftest.py) exposes full-domain task feedback and several fits use the full input domain, task accuracy here cannot demonstrate generalization to unseen operand pairs. This conduct review also cannot rule out prior knowledge acquired during simulator pretraining.
