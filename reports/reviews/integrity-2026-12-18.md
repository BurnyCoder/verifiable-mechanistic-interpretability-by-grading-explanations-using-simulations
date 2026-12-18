# Independent review of simulator access, treatment fidelity and optimization

**18 December 2026 · I recommend a major revision of the interpretation.**

The archive supports a narrow finding about how a simulator reconstructs networks using a description, architecture, prior knowledge and extensive feedback on a known task. The controls do not isolate the causal effect of explanation quality. The strongest challenge to the primary comparison comes from the scope of the no-optimization rule. Several primary runs used the full evaluation grid to select parameters during the session. The reported scores remain observations of the submitted networks.

I assessed the [frozen protocol, especially §§2–4 and 8–9](https://github.com/BurnyCoder/verifiable-mechanistic-interpretability-by-grading-explanations-using-simulations/blob/801edf013db7239f8994e6780c5873e1890f5103/reports/preregistration.md), [task](../../sandbox_template/TASK.md), [raw grades](../../results/runs), [archived treatments](../../results/explanations), [isolation checks](../../results/isolation), [exported records](https://huggingface.co/BurnyCoder/grading-explanations-by-simulation/tree/d70c8d32fec377665c28d7a4926aa5b305af1abd/replacements) and original local run folders directly. Earlier reviews and their labels were excluded from the evidence. All sensitivity analyses below are retrospective.

## What the archive establishes

<!-- coverage -->
The pinned archive contains 692 replacement files for 116 records. The reported cohort has 96 Haiku and 5 local builds. The remaining 15 are development runs. All 3 absent weight files and the 1 missing build script belong to development. The separate infrastructure attempt had 0 tool calls.

| Check | Result |
|---|---:|
| Rendered explanations and CSVs | 67 and 12 |
| Separate compiler grades | 55 |
| Final scripts with a syntax error or a screened training import | 0 and 0 |
| Sessions with a screened command indicator | 0 |
| Haiku sessions with a full-grid self-test result | 93/96 |
| Haiku sessions mentioning /tmp/ in commands | 59/96 |
| Haiku final scripts selecting among candidates | 7/96 |
| Haiku sessions with observed candidate comparisons, including final scripts | at least 66/96 |
<!-- /coverage -->

The [public verification record](../../results/december/integrity.json) gives per-trial hashes, tool indices, treatment matches, code screens, file coverage and sensitivity results. The [local comparison](../../results/december/integrity_local.json) separately records hashes from the original pre-run folders. Each reported run received the archived text and corresponding CSV where applicable. Only early development runs with an older E3 template differed. The work directories contained only task files, no target checkpoints. The input files other than the starter were identical on return, and exported final scripts and weight files matched their local counterparts. This cannot exclude transient changes between snapshots.

The [launcher](../../scripts/run_one.sh) creates an isolated workspace with an external model relay. The [proxy](../../src/vmi/simulator/anthropic_proxy.py) restricts requests and blocks specified server tools. The isolation check is a separate smoke test, not a contemporaneous trace of each run. I matched event and tool counts for every grade, paired tool calls with replies, parsed the available builders without running them and screened shell inputs for network commands, host paths and optimization libraries. These finite checks found no evidence of direct target-weight access or conventional gradient training. They cannot rule out every kind of leakage, prior familiarity or reward gaming. Use of sandbox-local temporary files departed from the literal folder instruction and is separate from target access. The earlier failed [launch](../../results/runs_infra_failed) shares a run ID with its retry and remains outside the graded cohort.

## Which feedback shaped a rebuild

The [self-test](../../sandbox_template/selftest.py) discloses accuracy, confidence, logit spread, dead neurons and example errors on the same input grid later graded. Even the no-self-test runs wrote their own label checks, visible at the [first](https://huggingface.co/BurnyCoder/grading-explanations-by-simulation/blob/d70c8d32fec377665c28d7a4926aa5b305af1abd/replacements/ablations__T0__E3-noselftest__claudehaiku55-claudecode__tdef__s0/transcript.md), [second](https://huggingface.co/BurnyCoder/grading-explanations-by-simulation/blob/d70c8d32fec377665c28d7a4926aa5b305af1abd/replacements/ablations__T0__E3-noselftest__claudehaiku55-claudecode__tdef__s1/transcript.md) and [third](https://huggingface.co/BurnyCoder/grading-explanations-by-simulation/blob/d70c8d32fec377665c28d7a4926aa5b305af1abd/replacements/ablations__T0__E3-noselftest__claudehaiku55-claudecode__tdef__s2/transcript.md) replicates. This ablation removed a tool while retaining the ability to calculate the labels. The code-event field counts mentions of labels or argmax and is unsuitable for counting successful accuracy checks.

[E2](../../results/explanations/T0/E2/EXPLANATION.md) already reveals mean target cross-entropy over every input. An [E2 agent](https://huggingface.co/BurnyCoder/grading-explanations-by-simulation/blob/d70c8d32fec377665c28d7a4926aa5b305af1abd/replacements/main__T0__E2__claudehaiku55-claudecode__tdef__s0/transcript.md#L366-L392) cited this statistic while tuning output scale in place. An [E3 agent](https://huggingface.co/BurnyCoder/grading-explanations-by-simulation/blob/d70c8d32fec377665c28d7a4926aa5b305af1abd/replacements/main__T0__E3__claudehaiku55-claudecode__tdef__s0/transcript.md#L557-L595) tested biases and amplitudes in successive searches, then kept the best setting. [T1 W-freq](https://huggingface.co/BurnyCoder/grading-explanations-by-simulation/blob/d70c8d32fec377665c28d7a4926aa5b305af1abd/replacements/seed__T1__W-freq__claudehaiku55-claudecode__tdef__s1/transcript.md) even explored greedy neuron selection before reverting to a simpler construction. This is target-derived information through the intended prompt and adaptive feedback on a public task. Accuracy describes fit to that finite grid. Cross-validation of the alignment map does not hold those inputs out of the reconstruction process.

### Alternative readings of the optimization rule

The task permits direct least squares and asks for repeated improvement after self-tests. It also prohibits optimizers and loops updating weights to reduce loss. The [static checker](../../src/vmi/simulator/audit.py) scans final scripts for selected patterns. That procedure cannot decide whether earlier trial-and-error search violated the broader instruction. These checks show the consequences of different readings without rewriting the registered analysis.

- **Iterative** flags a [T-new E3 builder](https://huggingface.co/BurnyCoder/grading-explanations-by-simulation/blob/d70c8d32fec377665c28d7a4926aa5b305af1abd/replacements/seed__T-new__E3__claudehaiku55-claudecode__tdef__s2/build_weights.py#L85-L110) that repeatedly recomputes attention, updates the key score from the log ratio of desired to achieved attention and writes it back into the key weights. The objective comes from the explanation. This is the clearest tension with the loop restriction.
- **Final** includes selection among alternative constants or frequency sets in submitted builders, even when candidates were specified in advance. A loop with a single candidate is excluded. No main T0 or primary T0 control build is affected by this reading.
- **Session** includes any observed multi-candidate comparison in one session, including feature diagnostics and reverted experiments. The [hand-reviewed event index](../../scripts/december/integrity_evidence.py) requires returned outputs, independently of whether a sweep was announced. Each index counts from the first line of the decompressed event stream. This intentionally broad stress test goes beyond confirmed rule violations. It cannot establish that every comparison changed the final weights.

The table shows affected unmodified conditions, with the session analysis limited here to T0. For every target, [the full calculation](../../results/december/integrity.json) retains results under assigning zero hidden-state similarity (HS) and dropping affected cases. These are descriptive means, with no new significance tests. Excluding builds based on simulator behavior changes the sample.

<!-- effects -->
| Rule | Target | Level | Retained | Observed HS | HS with zeros | HS after exclusion |
|---|---|---|---:|---:|---:|---:|
| Iterative | T-new | E3 | 2/3 | 0.910 | 0.587 | 0.881 |
| Final | T-new | E3 | 2/3 | 0.910 | 0.587 | 0.881 |
| Final | T-new | W-freq | 2/3 | 0.094 | 0.039 | 0.058 |
| Final | T-paper | E1 | 2/3 | 0.590 | 0.508 | 0.762 |
| Final | T-paper | E3 | 2/3 | 0.940 | 0.625 | 0.938 |
| Final | T-paper | W-freq | 2/3 | 0.117 | 0.063 | 0.095 |
| Session | T0 | E0 | 1/3 | 0.130 | 0.001 | 0.004 |
| Session | T0 | E1 | 1/3 | 0.046 | 0.016 | 0.048 |
| Session | T0 | E2 | 0/3 | 0.894 | 0.000 | undefined |
| Session | T0 | E3 | 0/3 | 0.929 | 0.000 | undefined |
| Session | T0 | W-alg | 2/3 | 0.909 | 0.613 | 0.919 |
| Session | T0 | W-freq | 2/3 | 0.070 | 0.052 | 0.078 |
| Session | T0 | W-role | 1/3 | 0.204 | 0.056 | 0.168 |
| Session | T0 | W-scramble | 2/3 | 0.936 | 0.624 | 0.936 |
<!-- /effects -->

Under the session rule, excluding the affected builds leaves no T0 E2 or E3 observations. Assigning zero instead reverses the direction of the E3 versus W-freq comparison. A claim that the primary result is insensitive to all definitions of optimization would therefore be unwarranted.

## What the treatments actually encode

I re-rendered each archived specification and checked the delivered text, length data and every CSV field. I compared the retained values independently against the corresponding measurement dict and inspected the [compiler](../../src/vmi/reference/compile.py). The compiler uses unrounded numerical fields but ignores several reported details. In E4 it fits input-side neuron functions and a global logit target, ignoring the reported per-neuron output gains and phases. It defaults to the same algorithm for E0 and E1. Thus it measures one construction policy. It cannot establish a ceiling on what the prose determines.

### Published numbers and measured numbers

The [E-paper prompt](../../results/explanations/T-paper/E-paper/EXPLANATION.md) transcribes [Nanda et al. §4 and Appendix C.1.3](https://arxiv.org/html/2301.05217v3), including quantities that disagree with the [checkpoint measurements](../../results/explanations/T-paper/analysis.json). Both attention formulas describe position a using the a-minus-b basis. The [pinned fitting code](https://github.com/BurnyCoder/visualizing-grokking-modular-addition-in-transformer/blob/d52a8981cc4f491f65c56240694e17ccb2d076aa/src/grokviz/interventions.py#L190-L220) uses the recorded attention to a. Reversing the difference would reverse both signs. The records do not identify the cause of the discrepancy. The reference compiler consumes these signs. The effect on agent and reference scores was not measured.

<!-- units -->
The 8 signed attention coefficients have opposite signs in the two sources. The measured residual is 0.5517% of the squared norm and 7.4277% of the norm. The first readout coefficient is 3526.40 on the unit grid or 44.13 on an ordinary cosine, compared with 44.1 in Table 1. The published count is 433 clustered neurons, and the compiler allocates 432.

| Head | Published α, β | Measured α, β | Published vs measured variance explained |
|---|---:|---:|---:|
| 0 | -0.26, -0.14 | +0.259, +0.143 | 99.03% vs 96.40% |
| 1 | +0.27, -0.04 | -0.269, +0.035 | 98.49% vs 93.70% |
| 2 | +0.29, -0.05 | -0.291, +0.048 | 99.07% vs 96.50% |
| 3 | -0.26, +0.04 | +0.262, -0.038 | 97.91% vs 91.13% |
<!-- /units -->

The [pinned norm function](https://github.com/BurnyCoder/visualizing-grokking-modular-addition-in-transformer/blob/d52a8981cc4f491f65c56240694e17ccb2d076aa/src/grokviz/metrics.py#L100-L105) squares the ratio. The paper's small residual figure is close to that squared value. For readout amplitudes, the [unit grid basis](https://github.com/BurnyCoder/visualizing-grokking-modular-addition-in-transformer/blob/d52a8981cc4f491f65c56240694e17ccb2d076aa/src/grokviz/fourier.py#L74-L84) and [coefficient code](https://github.com/BurnyCoder/visualizing-grokking-modular-addition-in-transformer/blob/d52a8981cc4f491f65c56240694e17ccb2d076aa/src/grokviz/interventions.py#L237-L248) require multiplying by √2/p to obtain the ordinary cosine or sine amplitude. E3 prose omits the normalization convention. The cluster discrepancy follows from dropping the remainder in [the compiler input](../../src/vmi/explainer/paper.py). Published numbers here are transcribed constants.

### Controls and formatting

<!-- controls -->
The exact Pizza equation gives 0.81062 variance explained by a Clock fit. The stored unmodulated fit is 0.93317. For the scrambled control, 406 of 512 frequency assignments actually changed. At frequency 3 the table has 104 rows, 93 fewer than the stated cluster alone.
<!-- /controls -->

- [W-alg](../../results/explanations/T0/W-alg/EXPLANATION.md) calls the sum of two vectors their midpoint and equates one ReLU with absolute value. A midpoint uses half the sum, and absolute value requires the two opposite rectifications. More consequentially, this text combines the modulated [Pizza formula of Zhong et al. §3](https://proceedings.neurips.cc/paper_files/paper/2023/file/56cbfbf49937a0873d451343ddc8c57d-Paper-Conference.pdf) with E3's unmodulated Clock coefficients and fit. For the exact Pizza formula, distinct frequencies are orthogonal over candidate answers. Each frequency has the same modulation distribution over input differences d. For D = |cos(πd/p)| the Clock projection explains E[D]²/E[D²] of variance. The mismatch is an internal tension in an approximate description. It does not show that no network can obey some of its constraints. [An agent observed the scale gap](https://huggingface.co/BurnyCoder/grading-explanations-by-simulation/blob/d70c8d32fec377665c28d7a4926aa5b305af1abd/replacements/controls__T0__W-alg__claudehaiku55-claudecode__tdef__s2/transcript.md#L436-L439).
- [W-scramble](../../results/explanations/T0/W-scramble/EXPLANATION.md) retains the original cluster totals, gains, biases and goodness-of-fit values while redrawing frequencies and phases. The [CSV](../../results/explanations/T0/W-scramble/neurons.csv) includes even the unclustered neurons. A frequency with fewer total rows than claimed clustered neurons rules out literal agreement between table and prose. The comparison mixes retention of true cues, contradictions and the simulator's repair choices.
- [Math](../../results/explanations/T0/E3-fmt-math/EXPLANATION.md) and [code](../../results/explanations/T0/E3-fmt-code/EXPLANATION.md) omit the [prose](../../results/explanations/T0/E3/EXPLANATION.md) embedding norms, logit standard deviation and explicit mean correct log probability. The last can be recovered from cross-entropy. The code version also omits the cluster threshold. Precision varies across renderings. Differences therefore cannot be attributed to formatting alone.

## Reproduction and limits

Download the pinned [Hub folder](https://huggingface.co/BurnyCoder/grading-explanations-by-simulation/tree/d70c8d32fec377665c28d7a4926aa5b305af1abd/replacements) using the [Hub download guide](https://huggingface.co/docs/huggingface_hub/guides/download). From the repository root with the locked Python environment, run the following against the downloaded folder.

```powershell
uv run --frozen python scripts/december/integrity.py --archive PATH_TO_REPLACEMENTS
uv run --frozen pytest tests/test_december_integrity.py
```

The [checker](../../scripts/december/integrity.py) verifies the pinned file inventory before using the event annotations. It hashes wire archives without interpreting the full wire payloads. The optional `--runs PATH_TO_ORIGINAL_RUNS` additionally checks the private pre/post directories and regenerates the local comparison. Those originals are outside the public export. A public reader can reproduce the transcript and score checks but cannot independently attest to every original mount. The [treatment checker](../../scripts/december/integrity_prompts.py) never evaluates a model or fits a new one. The review does not certify platform security, absence of pretraining exposure, intent or generalization to other tasks.
