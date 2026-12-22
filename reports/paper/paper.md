---
title: "Grading mechanistic explanations by weights-blind simulation: a preregistered test on the modular-addition transformer"
author:
  - Libor “Burny” Burian (Hypercurious Lab, `burian.lib@gmail.com`)
  - Victor Levoso
date: 2026-12-22
header-includes:
  - \usepackage{animate}
  - \usepackage{etoolbox}
  - \setlength{\tabcolsep}{4pt}
  - \AtBeginEnvironment{longtable}{\footnotesize}
geometry: margin=2.2cm
fontsize: 10pt
mainfont: Cambria
mathfont: Cambria Math
monofont: Consolas
colorlinks: true
---

## Abstract

Automatically checking a mechanistic explanation requires a grader that rewards correct detail and can catch a plausible error even when the network still answers correctly. We test this by giving a second agent the explanation, task, architecture, tool instructions and a task-label self-test. Without access to the target weights or the open web, Claude Haiku 5.5 in Claude Code writes every weight of a replacement network. We compare its output probabilities and intermediate states with those of the target using output KL divergence and cross-validated hidden-state similarity (HS). The target is the one-layer modular-addition transformer of Nanda et al. (2023). A script with weights access renders five levels of explanation and wrong controls, with a shorter text for the Pizza condition. An agent-free reference compiler, independent retrains, students distilled on the target's output probabilities, random initialisations, wrong targets and a planted-mechanism model calibrate the score. The main hypotheses, metrics and analyses were registered before the reported agent outcomes (the main simulator was then fixed by a dated amendment after development runs on a
separate target, before any reported run). The historical HS trend met its criterion. The KL trend and prediction for the no-explanation control failed. The evidence supports a narrow finding about predictability between representations. The design leaves open whether the simulator builds the stated algorithm.

The historical wrong-algorithm explanation combined conflicting formulas and differed in length from its comparator. A [separate preregistered experiment](https://github.com/BurnyCoder/verifiable-mechanistic-interpretability-by-grading-explanations-using-simulations/blob/main/reports/paired/preregistration.md) held the numerical table fixed and matched prompt lengths. It compared complex multiplication (Clock) with midpoint angle doubling (Pizza). The original cohorts remain separate.

<!-- BEGIN matched-summary -->
**The matched comparison reversed the prediction.** Across 240 sessions in randomized pairs on three targets, the Pizza prompt produced higher hidden-state similarity (HS) on average. On T0, Clock minus Pizza was -0.212 (95% paired bootstrap interval -0.245 to -0.162). Clock produced closer answer probabilities on average on every target. [Results and design limits](https://github.com/BurnyCoder/verifiable-mechanistic-interpretability-by-grading-explanations-using-simulations/blob/main/reports/experiments/04-paired/experiment.md)
<!-- END matched-summary -->

## Historical results at a glance

Two completed rounds supplied three sessions per main condition. The planned final round remains postponed.

<!-- BEGIN key-results -->
*Round 2, N = 3 run(s) per condition — not yet N=10*

- **Mean HS across the historical ladder.** HS on T0 is 0.05 (E1, algorithm only), 0.89 (E2), 0.93 (E3) and 0.94 (E4); with no explanation (E0) it is 0.13. Monotone from E1 to E4; E0 lies above E1, against the preregistered prediction.
- **Wrong frequencies give nearly correct answers and low HS.** The wrong-frequency replacement reaches KL 0.003 nats (true E3: 0.010) but HS 0.07. The output logits do show it (post hoc, audit 9): after one fitted scale, the centred-logit FVU is 1.00 for W-freq against 0.12–0.21 for E3; low KL can occur when a model's output probabilities are nearly one-hot.
- **Small output KL coexists with low hidden-state similarity:** independent retrains (HS 0.12) and students trained to match T0's output probabilities (KL at temperature 1; HS 0.23, KL 2.38e-06) score no higher than randomly initialised networks (HS 0.24). HS's scale is therefore not anchored at 0 for unrelated networks: it measures overlap of internal features, and working networks built on other frequencies score below random ones.

  Neither copies T0's logits (centred-logit FVU: students 0.94–1.37, retrains 1.38–5.39; E3 replacements 0.12–0.21; post hoc, audit 9); students trained to match T0's centred logits (post hoc, pre-specified; FVU 0.023–0.165) reach HS 0.778–0.849: the qualifying student's HS 0.849 (all-3 mean 0.803) lies between those ranges (below 0.85, above 0.35), which the pre-specified reading calls partial (1 of 3 met the training criterion; the others are not interpreted).
- **Negative result:** at N = 3 the primary HS comparison was inconclusive for the mixed prompt (W-alg, HS 0.91; E3 − W-alg +0.020, bootstrap CI [-0.008, +0.045]) and the scrambled neuron table (W-scramble, HS 0.94; E4 − W-scramble +0.007, CI [-0.025, +0.037]) against the intended positive controls. Equivalence remains untested. The secondary matched-neuron correlation separates W-scramble (0.65) from E4 (0.91).

  The compiler's fit to the scrambled neuron inputs scores 0.09 below its E4 build on T0, mostly at resid_post: 0.69 vs 0.95; elsewhere the gap is within ±0.007 on T1, T-new, T-paper; on T2 the scrambled build scores 0.05 higher. Post hoc, T0's distance irrelevance is in Zhong et al.'s Clock-typical range (0.75) and the W-alg compiler build is in the Pizza-typical range (0.003); the agents' replacements from the true E1–E3 are Pizza-like too (means 0.13–0.18), and E4's are split (mean 0.41).

  Among the builds that carry T0's frequencies, the Clock-side ones (two of three E4 builds, q 0.46, and all three W-scramble builds, q 0.50–0.66) score HS 0.91–0.95 and the Pizza-side ones (E2, E3, E4, W-alg) 0.89–0.97: at this N, HS did not separate Clock-side from Pizza-side builds that share the key frequencies (descriptive; side and explanation are confounded).
- **Memorisation (post hoc):** E0 and E1 contain nothing target-specific (identical text on every target, and the sandbox does not reveal the target), so their runs on T0 and on the published checkpoint are replicates of one condition.

  When the explanation gives no frequencies, the simulator often builds most of the published paper's frequencies {14, 35, 41, 42, 52} into its replacement (possible cues include the sandbox description of the paper's architecture and, for E1, the paper's own algorithm; only E0's text also outlines the training setup; no sandbox file names a frequency or the paper; audit 8).

  E1 (6 runs on T0 and T-paper): 5 of 6 build scripts list at least four of the paper's five frequencies (3 of 6 replacements build at least four by the key-frequency rule, a lower bound); on average 68% of the replacements' W_L spectrum lies on those five frequencies (chance 9%); mean HS 0.08 against T0 but 0.70 against the published checkpoint (target swap: same weights, other target; range 0.24–0.95); E0 (3 runs on T0): 1 of 3 build scripts list at least four of the paper's five frequencies (1 of 3 replacements build at least four by the key-frequency rule, a lower bound); on average 36% of the replacements' W_L spectrum lies on those five frequencies (chance 9%); mean HS 0.13 against T0 but 0.28 against the published checkpoint (target swap: same weights, other target; range 0.03–0.63).

  On a published model, a high score can therefore come from the simulator's memory rather than the explanation. The origin of the simulator's prior knowledge is unknown (one published model and one simulator tested).
- **Exploratory logit comparison:** all 3 E3 builds had lower scale-adjusted logit error (0.123–0.210) than all 3 W-alg builds (0.232–0.232). E4 and W-scramble overlapped. These within-sample ranges add a descriptive result alongside the inconclusive registered HS comparisons.
- **Cost:** the 96 reported Claude Haiku 5.5 runs cost $2.20 ($2.33 including development runs and plumbing checks).
<!-- END key-results -->

On T0, wrong-frequency builds and independent retrains can attain small output KL with low HS. Exact softmax probabilities determine centred logits, but KL at temperature one and squared logit error weight discrepancies differently. Scale-adjusted logit error was lower for every E3 build than for every W-alg build (<!-- v:au-fvu -->E3 0.123–0.210, W-alg 0.232–0.232<!-- /v -->). This descriptive, post-hoc comparison used three builds per condition. The registered HS comparisons with W-alg and W-scramble were inconclusive. The output diagnostic of Zhong et al. places T0 in the Clock-typical range, while the
replacements built from the true E1–E3 explanations are Pizza-like, and among the builds that carry T0's frequencies the
Clock-side ones (<!-- v:a9-cp-clock-builds -->two of three E4 builds, q 0.46, and all three W-scramble builds, q 0.50–0.66<!-- /v -->)
score HS <!-- v:a9-cp-clock-hs -->0.91–0.95<!-- /v -->, within the Pizza-side builds' <!-- v:a9-cp-pizza-hs -->0.89–0.97<!-- /v -->. The "true" explanations are
intended as positive controls. Their description of component roles includes a known error on T0. They say every component uses
frequency <!-- v:a5-weak-k -->2<!-- /v -->, which T0 has only in its neuron-to-logit map (post hoc, §3.2). When an explanation leaves the frequencies open, several scripts include
most of the published paper's frequencies. A possible cue is the sandbox's description of the paper's exact architecture and the algorithm-only explanation also describes the published algorithm (a target swap shows the same weights fit the published
checkpoint), so targets whose mechanism is not in the simulator's training data are needed for interpretable scores.
Agents could use the full arithmetic task to revise their builds. A score measures the explanation together with those revisions.
At N = 3 the preregistered tests support the HS trend from E1 to E4 (H1's further prediction that E0 lies below E1 fails, and spectral breadth is one possible explanation, §4.1), the dissociation between output probabilities and hidden states (H3),
the advantage over independent retrains, specificity to the explained network and (descriptively) a rise of HS against T0's training checkpoints during
circuit formation, which every network with T0's frequencies shows, T0's own final weights included (post hoc), so it
indicates shared frequency structure rather than a separate tracking of circuit formation; the specificity (H7) is shown only against networks with other key frequencies (every trained wrong target shares at most one with T0). Output KL's trend over the ladder is not supported; the true-versus-wrong comparisons (H2) are not supported by the preregistered criterion, because with three runs per arm they cannot reach
significance after Holm (a post-hoc rule calls them "cannot tell at this N"); and H4b is falsified by its preregistered criterion: HS starts slightly below exact identity and falls strictly. Further training of the planted model first
disturbs and then restores its function (accuracy dips and recovers), and output KL follows that change rather than rising monotonically. On T0, the target of the preregistered H5 comparison, the agent stays within the agent-free
compiler's level; on the seed-sensitivity targets it exceeds it in <!-- v:h5-seed -->four of eleven target–explanation pairs on three targets<!-- /v --> (largest
<!-- v:h5-max -->+0.179 (T2 E3)<!-- /v -->; margins under 0.01: <!-- v:h5-small -->T1 E2 +0.007, T-new E4 +0.001<!-- /v -->), so the compiler is not a ceiling.

![The study in one image, drawn from results/ by `figures.fig_summary_card`. Left: the method as a flow. Middle: HS of every Claude Haiku 5.5 run per explanation on T0 (dots), their means (bars), and the interpretable no-agent reference lines (dashed lines, showing the single converged logit-matched student). Right: what works and what does not, including the December 2026 matched-comparison reversal.](../figures/summary_card.png)

## 1 Introduction

Mechanistic interpretability explains a network by naming the algorithm its weights implement. In our view the evidence for
such an explanation forms a ladder: correlation, then steering, ablation and counterfactual swapping, and at the top
*simulation* — rebuilding the mechanism well enough to reproduce the model. As agents begin to generate explanations
at scale, grading them becomes the bottleneck, and the top rung is the one hardest to automate.

Existing automated scores simulate single features' activations with an LLM and correlate them with the real ones
([Bills et al. 2023](https://openaipublic.blob.core.windows.net/neuron-explainer/paper/index.html)), or replace
simulation with cheaper scorers such as detection and fuzzing ([Paulo et al. 2024](https://arxiv.org/abs/2410.13928)).
Even the most confident of Bills et al.'s GPT-2 XL neuron explanations have high error rates (F1 0.56 on 300 neurons
with score ≥ 0.8), and in interchange interventions even the top-scored explanations have causal effects similar to a
random baseline on most tasks ([Huang et al. 2023](https://arxiv.org/abs/2309.10312)); when LLM simulators predict a text
classifier's outputs, gains for selected concept prompts are small and simulator-dependent. Among four simulators only Qwen improves significantly with LIME. Llama scores significantly below its matched baseline with LIME, rationales and both concept prompts containing examples. The authors propose task priors as one explanation
([Poché et al. 2026](https://arxiv.org/abs/2609.08585)); and per-feature fuzzing scores of sparse-autoencoder latents
(detection in an appendix) are similar for trained and randomised transformers in many settings ([Heap et al. 2025](https://arxiv.org/abs/2501.17727)). [Gao (2026)](https://www.lesswrong.com/posts/Dkh7pXKjoNWkkxQDz/neural-networks-are-not-already-clean)
proposes substituting simulated activations and scoring downstream KL (cf. the ablation score of Bills et al., which
uses Jensen–Shannon divergence). We go one step further and let the simulator
write the *whole network's weights*, then ask the question that has to come first: **is the resulting score a valid
measure of explanation quality?** Concretely: does it rise with true detail, fall for wrong explanations, beat what
the training recipe or behavioural cloning give for free, and catch a wrong mechanism that still behaves correctly?

**Contributions.** (i) A weights-blind, sandboxed simulation grader for mechanistic explanations of a gradient-trained (full-batch AdamW)
transformer, with an output metric and a symmetry-aware hidden-state metric. (ii) A preregistered validation with a
scripted ladder of true explanations, wrong explanations, explanation-free baselines, wrong-target,
planted-mechanism and training-trajectory controls, and an agent-free compiler that turns the numerical specification into weights by a fixed rule. Comparing its build with an agent’s shows where their implementation choices matter. The compiler also receives some coefficients at higher precision (§3.2). (iii) A positive HS trend on the main target and a failed output-KL trend. An embedding-spectrum comparison reproduces much of the frequency-level ordering without running the networks. The scrambled-neuron and wrong-algorithm controls probe finer distinctions (§§4.2, 5). (iv) When target frequencies were withheld, <!-- v:e1-mem -->five of six<!-- /v --> E1 build scripts listed at least <!-- v:e1-k -->four<!-- /v --> published frequencies. Prior exposure is a plausible explanation. The training history of the simulator is unknown.

This project was developed in a mechanistic interpretability hackathon on automatically evaluating mechanistic
interpretability explanations, which the authors co-organized in their mechanistic interpretability community and
its Discord server, [mechinterp.com](https://mechinterp.com/).

## 2 Background and related work

**The target.** [Nanda et al. (2023)](https://arxiv.org/abs/2301.05217) reverse-engineered a one-layer transformer
(p = 113, d_model 128, four heads, 512 ReLU neurons, no LayerNorm) trained on (a + b) mod 113: it embeds a and b as
cos/sin(w_k a), cos/sin(w_k b) for a few key frequencies w_k = 2πk/113, forms cos/sin(w_k(a + b)) with attention and
the MLP, and reads out logit(c) ≈ Σ_k α_k cos(w_k(a + b − c)). The published explanation leaves per-neuron phases and
gains and most of the allocation of neurons to frequencies (only the k = 14 cluster's size is given) unspecified, and
gives the logit scale only as a plot of the fitted α_k over training (App. C.1.5, Fig. 14), not as numbers.
[Zhong et al. (2023)](https://arxiv.org/abs/2306.17844)
showed that a second algorithm ("Pizza") solves the same task with the same accuracy; its logits differ by a factor
|cos(w_k(a − b)/2)|, so full output distributions can still tell the two apart. [Gromov (2023)](https://arxiv.org/abs/2301.02679)
gives approximate closed-form weights for a two-layer MLP with quadratic activations that solves the same task, and [Yip et al. (2024)](https://arxiv.org/abs/2412.03773)
explain the MLPs of trained constant-attention (Pizza) models at p = 59 as numerical integration, with compact error
bounds; they also find these models' logits closer to the Clock form than to the Pizza form. Zhong et al. tell the two
algorithms apart by *distance irrelevance* (how little the correct-answer logit depends on a − b) and *gradient
symmetricity*; we apply both post hoc (§5).

**Explanations checked against weights.** Tracr ([Lindner et al. 2023](https://arxiv.org/abs/2301.05062)) compiles
programs to weights; causal abstraction ([Geiger et al. 2025, v1 2023](https://arxiv.org/abs/2301.04709)) and causal scrubbing
([Chan et al. 2022](https://www.alignmentforum.org/posts/JvZhhzycHu2Yd57RN/causal-scrubbing-a-method-for-rigorously-testing-interpretability-hypotheses))
test faithfulness by interventions, and [Sutter et al. (2025)](https://arxiv.org/abs/2507.08802) show that, under their
assumptions (countable inputs, input-injective and strictly output-surjective hidden layers, matchable partial
orderings of algorithm and network with at least one unused neuron per layer, and a network that solves the task; the limitations paragraph of their §8 calls
injectivity and surjectivity strong, their introduction "relatively weak" and their §8 conclusion "mild"), unrestricted alignment maps make any algorithm an input-restricted distributed abstraction of any network,
so the alignment class must be justified case by case.
[Cammarata et al. (2021)](https://distill.pub/2020/circuits/curve-circuits/) hand-built one curve-detector circuit and
compared its activations with the natural one — our idea, done by hand for one circuit. Compact proofs
([Gross et al. 2024](https://arxiv.org/abs/2406.11779)) measure an explanation by the length of the proof it yields
(asymptotic cost and estimated FLOPs) against the tightness of the bound, with brute-force evaluation on every input as
the longest of their proof strategies.

**Agents that write weights.** The closest work, iWSP ([Mehta et al. 2026](https://arxiv.org/abs/2611.18114)), has
an LLM agent (Claude Code with Claude 5.5 models on its benchmark tasks and for every rebuild; other models, Gemini 4 Carbon and Claude Opus 4.7, for its brain-encoding searches)
write small models' weights in code and rebuild them in fresh sessions from a ≤ 200-word description, with
a no-description control; it rebuilds only agent-written models, scores by accuracy, prediction correlation and parameter ratio
(feature CKA for one model) and uses no output KL; it builds on [Takehi et al. (2026)](https://rikiyat.github.io/blog/weight-space-programming/),
where an LLM reads, edits and writes network weights. The LLM behind an interpretability agent (Claude Opus 4.1) listed
the published IOI circuit's components from memory when prompted ([Haklay et al. 2026](https://arxiv.org/abs/2603.20101)),
which motivated the choice of seed targets distinct from the published checkpoint. A wave of November 2026 weight-space-programming preprints has
LLMs edit trained models' weights ([Hu et al. 2026](https://arxiv.org/abs/2611.09382)), read trained CNNs' weights
while leaning on memorised dataset priors ([Ahmed 2026](https://arxiv.org/abs/2611.08070)), or write all weights of a
network from game rules ([Lehmann 2026](https://arxiv.org/abs/2611.16981)), an environment model and a requirement checked
by a model checker ([Gross 2026](https://arxiv.org/abs/2611.11604)), governing equations
([Sato et al. 2026](https://arxiv.org/abs/2611.12954)) or a task alone ([Lindholz et al. 2026](https://arxiv.org/abs/2611.12066));
by their abstracts, none rebuilds a gradient-trained network from an explanation of it or compares hidden states with an
original.

**What is new here** is the combination: a gradient-trained (full-batch AdamW) target, a weights-blind agent that compiles a
mechanistic explanation into a full replacement, output KL plus a symmetry-aware hidden-state metric, explanation-length
accounting, and no-explanation, wrong-explanation, wrong-target and planted-mechanism controls. Each ingredient has
precedent (full review: [reports/literature-review.md](https://github.com/BurnyCoder/verifiable-mechanistic-interpretability-by-grading-explanations-using-simulations/blob/main/reports/literature-review.md)).

## 3 Method

![Pipeline. A script with weights access writes the explanation; an LLM agent inside a sandbox whose only connection is its model endpoint, with no path to the target's weights, writes a replacement; the grader compares replacement and target. The reference compiler turns the explanation's parameters into weights with no agent.](../figures/architecture.png)

### 3.1 Targets

All targets follow the modular-addition architecture and broad training recipe of Nanda et al. (full-batch AdamW, lr 10⁻³, weight decay 1,
30 % training split) and reach 100 % test accuracy. The [training comparison](https://github.com/BurnyCoder/verifiable-mechanistic-interpretability-by-grading-explanations-using-simulations/blob/main/reports/reviews/training-protocol-2026-12-18.md) details precision and scheduling differences from the original implementation. Our recipe uses 40,000 updates. T-paper uses the [original training loop's](https://github.com/mechanistic-interpretability-grokking/progress-measures-paper/blob/23d2c64/transformers.py#L589-L601) zero-based epoch 40,000 after 40,001 updates. T0 is the main
target (the first `wd1` seed whose key frequencies differ from the paper's; `wd1_s0` has exactly the paper's); among
the other published `wd1` seeds T2 has the most key frequencies (<!-- v:a5-t2 -->six<!-- /v -->) and T1 the fewest (<!-- v:a5-t1 -->3, tied with `wd1_s9`<!-- /v -->; the preregistered rule took the lower seed; published key frequencies of every seed and the rules applied: [results/targets_selection.json](https://github.com/BurnyCoder/verifiable-mechanistic-interpretability-by-grading-explanations-using-simulations/blob/main/results/targets_selection.json)); T-new was trained after the
protocol freeze, so its learned checkpoint was unavailable for initial development. Later analyses could use it. T-paper is the paper's own checkpoint
(contamination-flagged: its explanation is published); the dev target was used for all development, and no dev-target
agent build enters the reported cohort. H7 uses the development network as one of its fixed comparison targets. Our literature review identified no paper analysing these particular T0–T2 checkpoints. Their weights and an automated analysis with their key frequencies (for example `wd1_s1/analysis/key_freqs.json`) were uploaded with the development target on 2026-10-21. The repository history dates the upload. The date it first became publicly visible is unknown. The upload followed the provider’s stated June 2026 training-data cutoff and 2026-10-07 release. The sandbox prevented web searches during the run. The records cannot establish what the simulator learned about this task in pretraining. [Target checkpoint collection](https://huggingface.co/BurnyCoder/grokking-modular-addition-runs) · [Upload history](https://huggingface.co/BurnyCoder/grokking-modular-addition-runs/commits/98c61de0c6e6219be70bb7eef60390ab510164f2) · [T0 frequency file](https://huggingface.co/BurnyCoder/grokking-modular-addition-runs/blob/98c61de0c6e6219be70bb7eef60390ab510164f2/wd1_s1/analysis/key_freqs.json) · [Provider model overview](https://platform.claude.com/docs/en/models/overview) · [Haiku cutoff and release date](https://platform.claude.com/docs/en/models/haiku-5-5/overview) · [Release announcement](https://www.anthropic.com/claude-haiku-5-5). T-paper is the paper's checkpoint
([callummcdougall/grokking_full_run_data](https://huggingface.co/callummcdougall/grokking_full_run_data)); T-new
(`new_s11`) was trained by this project.

<!-- BEGIN targets -->
| Target | run | role | key frequencies | neurons per key frequency | unclustered neurons | logit fit FVE | loss (all 113² inputs) |
|---|---|---|---|---|---|---|---|
| T0 | `wd1_s1` | main target | 2, 3, 23, 37, 39 | 0, 197, 49, 42, 99 | 125 | 0.933 | 2.06e-07 |
| T1 | `wd1_s4` | seed sensitivity (fewest frequencies) | 11, 25, 49 | 154, 111, 156 | 91 | 0.984 | 1.36e-07 |
| T2 | `wd1_s8` | seed sensitivity (most frequencies) | 37, 44, 45, 46, 47, 51 | 58, 63, 81, 78, 88, 79 | 65 | 0.949 | 8.42e-07 |
| T-new | `new_s11` | held-out, trained after the protocol freeze | 22, 37, 41, 51 | 138, 77, 79, 130 | 88 | 0.954 | 2.41e-07 |
| T-paper | `paper` | published checkpoint (contamination-flagged) | 14, 35, 41, 42, 52 | 44, 93, 145, 87, 64 | 79 | 0.961 | 2.41e-07 |
| dev | `wd1_s10` | development builds excluded; wrong target for H7 | 19, 31, 45, 47 | 80, 81, 189, 79 | 83 | 0.970 | 1.77e-07 |
<!-- END targets -->

### 3.2 Explanations

A script reads each target's weights, runs the paper's Fourier analysis (via the paper-faithful
[grokviz](https://github.com/BurnyCoder/visualizing-grokking-modular-addition-in-transformer) package) and renders:
**E0** the task, the architecture and an outline of the training setup (no mechanism); **E1** the Fourier-multiplication algorithm, including the precise neuron function (amendment 2.3), without
model-specific numbers; **E2** the key frequencies, each component's role and full-grid mean cross-entropy; **E3** adds per-frequency amplitudes,
neurons per frequency, attention-pattern fits and the logit scale; **E4** adds a per-neuron table (frequency, phase,
gain). Wrong controls: **W-freq** is E3 with the key frequencies swapped for other valid ones (a working adder with a
different mechanism), **W-alg** appends Pizza reasoning while retaining a conflicting Clock fit (preregistered as E3-length, it is about <!-- v:walg-shorter -->40<!-- /v --> % shorter than E3 on average over the targets, so the E3 > W-alg comparison is not length-controlled; deviation 8), **W-role** misattributes component roles,
**W-scramble** reassigns each E4 neuron's frequency at random among the key frequencies and redraws its phases. **E-paper** paraphrases the
published explanation with numbers transcribed from the paper (T-paper only). The other conditions use generated statistics. Each explanation's length is recorded.

*What "key frequency" means here (post hoc, audit 5).* The key frequencies are those whose Fourier norm in the
neuron-to-logit map W_L = W_U·W_out reaches 0.25 of its maximum (grokviz's rule; Nanda et al. find six frequencies with non-negligible norm in their main model's embedding W_E and
call the five that later parts use the key frequencies, §4.1, and take the frequencies with non-trivial W_L
coefficients for their other runs, App. C.2; on T0 the embedding and W_L give different sets, as shown next), and E2–E4 state that the embedding, attention, MLP and unembedding all use
this set. That is not exact on every target ([results/audit5/checks.json](https://github.com/BurnyCoder/verifiable-mechanistic-interpretability-by-grading-explanations-using-simulations/blob/main/results/audit5/checks.json)). On T0, frequency <!-- v:a5-weak-k -->2<!-- /v --> passes the
threshold in W_L only (<!-- v:a5-weak-wl -->0.27<!-- /v --> of the maximum; next frequency <!-- v:a5-weak-next -->0.10<!-- /v -->), has no clustered neuron, reaches
<!-- v:a5-weak-we -->0.17<!-- /v --> in the embedding, and gets <!-- v:a5-weak-share -->99.7% of W_L's k = 2 energy from neurons of frequency 37<!-- /v --> (<!-- v:a5-weak-harm -->2 ≡ −3·37<!-- /v --> mod 113, consistent with a
ReLU harmonic; an inference, not tested further); the embedding's own above-threshold set is <!-- v:a5-t0-emb -->{3, 6, 23, 37, 39}<!-- /v -->.
Embeddings also carry above-threshold frequencies that the explanations do not mention, each a multiple of a key
frequency (<!-- v:a5-emb-extra -->T0 6 ≡ 2·3; T2 23 ≡ −2·45, 39 ≡ −2·37; T-new 31 ≡ −2·41; T-paper 31 ≡ −2·41<!-- /v -->). E3 does show frequency 2's weakness in its numbers (no neurons, a
small embedding norm, a poor read-out fit), but E2's text and the "all four steps" sentence describe it as a full
key frequency. The T0 E2–E4 positive controls consequently misstate the role of this weak,
read-out-only frequency; the protocol froze the rendering, so it is reported, not changed (deviation 12).

The compiler reads the machine-readable specification. The agent sees formatted text and, for neuron-table conditions, an accompanying CSV. Some coefficients in the text are rounded to three significant digits, while the compiler uses their stored precision. This is a difference in access for H5. The post-hoc precision comparison in §4.8 measures its effect on the compiler with both representations. The effect on an agent remains unknown. [Specification](https://github.com/BurnyCoder/verifiable-mechanistic-interpretability-by-grading-explanations-using-simulations/blob/main/results/explanations/T0/E3/spec.json) · [Text for the same condition](https://github.com/BurnyCoder/verifiable-mechanistic-interpretability-by-grading-explanations-using-simulations/blob/main/results/explanations/T0/E3/EXPLANATION.md).

### 3.3 Simulator and sandbox

The simulator is Claude Haiku 5.5 in Claude Code 2.1.330 (`--bare`, permissions bypassed inside the sandbox, web
tools disallowed, default sampling, effort `medium`). It runs in a bubblewrap sandbox in WSL2 in its own empty network
namespace (no interface but loopback), with a cleared environment, no Windows drives or home directory, and AF_VSOCK blocked by seccomp; it
reaches the model only through a unix socket to a proxy outside the sandbox that injects the API key, allows only the
Messages endpoint and the run's models, rejects server-side tools with internet access, and enforces per-run and total
budgets. The sandbox holds `TASK.md`, `EXPLANATION.md` (with `neurons.csv` for E4 and W-scramble), `ARCHITECTURE.md`, a numpy `forward.py`, a `selftest.py`
that checks shapes and accuracy against the task labels (never against M), and a starter `build_weights.py`. Training
loops and iterative optimisation are forbidden in the build script; build scripts are audited for gradient-descent and
optimiser patterns and flagged ones reviewed by hand (no reported run was flagged). That audit does not catch
derivative-free searches: reading every final build script (post hoc, audit 7) found <!-- v:a7-search -->7 of 96<!-- /v --> that
themselves try several values of one constant (or random frequency sets, or an 8-step calibration of an attention
score) and keep the best, judged by <!-- v:a7-search-kinds -->a least-squares fit to a quantity the explanation states (5), task accuracy (1) or an analytic formula (1)<!-- /v -->;
none is a T0 main or controls run, so no primary T0 hypothesis test uses one (5 of the 7 are in T-new/T-paper replication runs and 2 in T0 ablations); on the seed targets dropping them changes no
verdict, no H3 reading and no "beyond the CI" comparison with the compiler, only a sign-only count
(<!-- v:a7-search-sign -->agent above compiler by sign in 5 rather than 6 of 11 pairs<!-- /v -->; [scripts/audit7/build_script_searches.py](https://github.com/BurnyCoder/verifiable-mechanistic-interpretability-by-grading-explanations-using-simulations/blob/main/scripts/audit7/build_script_searches.py)). Nor does the audit see what an agent tries in scratch copies: in <!-- v:tune-said -->44 of 96<!-- /v --> reported runs its
narration announces trying several values of a constant — mostly an MLP bias or gain, also the logit scale, an attention
gain or the frequency set — judged by self-test accuracy or a least-squares fit (post hoc; every candidate sentence read
in audit 6, because a pattern match flags <!-- v:tune-regex -->41, two of them false matches and three mentions of tuning without a search, and misses eight<!-- /v -->; Appendix D); <!-- v:own-check -->27 of 96<!-- /v --> runs also
scored accuracy with their own code (`forward.labels()` or (a + b) mod 113) rather than `selftest.py`. Both criteria
use task labels for accuracy. The explanations can also disclose target statistics, including loss over the full grid.
The [session review](https://github.com/BurnyCoder/verifiable-mechanistic-interpretability-by-grading-explanations-using-simulations/blob/main/reports/reviews/integrity-2026-12-18.md) distinguishes actual candidate comparisons in scratch work from searches retained in builder files. `TASK.md` describes the hidden-state comparison as allowing "any reordering/positive rescaling of
neurons"; the metric in fact allows any linear recombination of them (§3.4). Runs are capped at
60 minutes and $2 (Claude Code's `--max-budget-usd`, a client-side estimate, backed by the proxy's ledger-based per-run cap); no turn cap was set (Claude Code's `--max-turns` was not used), although
`TASK.md` tells every agent it has about 60 minutes and 60 steps, a step limit only the local harness enforces. Local Qwen models (Qwen3.6-35B-A3B, Qwen3.5-9B, Qwen3.5-4B) in a bash-only harness modelled on
[mini-SWE-agent](https://github.com/SWE-agent/mini-swe-agent) were planned as the simulator-capability ablation: in
development none of them exceeded 5 % task accuracy, which made Haiku the main simulator by a rule fixed before any
Claude run (preregistration amendment 2). In round 1 all <!-- v:n-local -->five<!-- /v --> local runs that finished (<!-- v:local-by-model -->Qwen3.5-4B × 4, Qwen3.5-9B × 1<!-- /v -->)
built constant-output networks, and the remaining local runs were stopped by the first author's decision after seeing
these results (preregistration deviation 5, a results-driven stop disclosed as such).

### 3.4 Grader

**Output KL:** mean $\mathrm{KL}(P_M \parallel P_{\hat{M}})$ over all 12,769 inputs and 113 classes, in nats, float64 (the direction used by
[Conmy et al. 2023](https://arxiv.org/abs/2304.14997)). **Hidden-state
similarity (HS):** at three final-position sites (residual stream after attention, MLP activations, final residual
stream), 5-fold cross-validated ridge-regression R² in both directions ($\hat{M} \to M$ and $M \to \hat{M}$), combined by harmonic mean
per site and averaged over sites. Without LayerNorm a compensating change of residual coordinates can preserve the computation.
[Sutter et al. (2025)](https://arxiv.org/abs/2507.08802) construct flexible bijections that pass intervention tests under explicit assumptions on the network and algorithm. Their §8 suggests restricting maps when linear representations are plausible. Our affine predictors measure observational predictability and impose neither invertibility nor counterfactual agreement.
The residual-coordinate argument applies to two sites. For generic ReLU neurons the relevant symmetries include
permutation and positive per-neuron scaling, and a linear regression over `mlp_post` also allows any linear
recombination of neurons, a wider class than the symmetry group (erratum, deviation 10). The matched-neuron correlation
below uses one-to-one neuron matching. We call prediction from replacement to target *completeness* and the reverse direction *soundness*. A replacement can retain the target features while adding unrelated variation. The two directions test those cases separately. Unregularized regression absorbs invertible changes of predictor basis when the fitted map is identifiable. The implemented isotropic ridge can change the prediction after such a change. On the response side, pooling squared errors weights high-variance directions more heavily. Orthogonal coordinate changes preserve those sums, and uniform rescaling cancels in their ratio above the numerical floor. Appendix B tests a variant that whitens the retained replacement-response directions in the soundness fit only. The cutoff and predictor penalty still matter. [Kornblith et al., Table 1](https://proceedings.mlr.press/v97/kornblith19a.html) · [Implemented sensitivity check](https://github.com/BurnyCoder/verifiable-mechanistic-interpretability-by-grading-explanations-using-simulations/blob/main/src/vmi/sensitivity.py). HS's scale is not anchored at 0 for unrelated networks. Secondary metrics include matched-neuron correlation (optimal one-to-one assignment on correlations, [Li et al. 2016](https://arxiv.org/abs/1511.07543)), linear CKA ([Kornblith et al. 2019](https://arxiv.org/abs/1905.00414)), orthogonal Procrustes distance ([Ding et al. 2021](https://arxiv.org/abs/2108.01661)), stitching KL (model stitching, [Bansal et al. 2021](https://arxiv.org/abs/2106.07682), here with an affine stitch fitted by ridge regression; invariances as surveyed by [Klabunde et al. 2025](https://arxiv.org/abs/2305.06329)), centred-logit FVU and temperature-calibrated KL. A run without valid weights is scored as a failure. Earlier re-implementations of the forward pass and of both primary metrics, written from the preregistration and from `ARCHITECTURE.md` (the specification the agents receive), re-grade the scores the hypothesis tests use (H8's trajectory by a systematic sample) and reproduce them (<!-- v:a5-regrade -->306 gradings, largest differences 1.3e-10 in HS and 4.4e-12 in KL<!-- /v -->; [scripts/audit4/](https://github.com/BurnyCoder/verifiable-mechanistic-interpretability-by-grading-explanations-using-simulations/tree/main/scripts/audit4)–[audit7/](https://github.com/BurnyCoder/verifiable-mechanistic-interpretability-by-grading-explanations-using-simulations/tree/main/scripts/audit7)). Taking the R² denominator about the held-out fold's own mean instead of the training-fold mean, a choice §4 leaves open, changes any run's HS by at most <!-- v:a5-r2conv -->7.6e-04<!-- /v --> and no verdict.

The five folds partition ordered pairs. For <!-- v:au-fold -->10,236 of 12,656 (80.9%)<!-- /v --> of off-diagonal inputs, the reversed pair occurs in the alignment training folds. The target label is symmetric in its operands. This design estimates held-out prediction on ordered rows of the fixed modulus with related inputs in training. The grouped-fold check in §4.8 holds out both orders from the alignment fit. All tasks use the same modulus. Neither split holds inputs out of the explanation procedure. [Fold implementation](https://github.com/BurnyCoder/verifiable-mechanistic-interpretability-by-grading-explanations-using-simulations/blob/801edf013db7239f8994e6780c5873e1890f5103/src/vmi/grader/metrics.py).

### 3.5 Controls, baselines and statistics

Controls: E0 and the W-* explanations through the agent; random initialisations; every T0 E3/E4 replacement graded against
the preregistered <!-- v:a5-nwrong -->twelve<!-- /v --> wrong targets — T1, T2, dev, T-paper and models trained without a clean mechanism
(`wd0_s0`–`s4`, weight decay 0; `rand_s0`–`s2`, random labels) — (H7; T-new is not among them); the reference-compiled E3 model trained
further and graded against its own snapshots (planted mechanism, H4b); every T0 E3/E4 replacement graded against each of T0's 401
training checkpoints next to the paper's restricted loss (H8; deviation 8 — rounds 1–2 had used one replacement and
every 10th checkpoint). Baselines: nine independent retrains (the `wd1` seeds other than T0 and the dev target:
<!-- v:a5-retrains -->wd1_s0, s2–s9<!-- /v -->, so they include T1 = `wd1_s4`, T2 = `wd1_s8` and `wd1_s0`, which has the paper's frequencies; the
preregistration's "9 other `wd1` seeds", and its "for T-paper also `wd1_s0`", leave the dev exclusion implicit), three students trained on all inputs to match M's output probabilities (KL at temperature 1; M's nearly one-hot softmax gives small absolute probability mass to wrong classes, so small KL can coexist with large wrong-class logit errors, cf. [Hinton et al. 2015](https://arxiv.org/abs/1503.02531) §2, and the students do not reproduce M's logits, §4.2) and, post hoc (audit 9, pre-specified in deviation 16 before training), three students trained to match M's centred logits, the reference compiler for every explanation, M with only its
key-frequency Fourier components kept in the embedding and unembedding, and the weights themselves. Every condition
is planned in three rounds (N = 1, 3, 10 replicate runs; local Qwen conditions ran only in round 1, and round 3 is
postponed; Claude's sampling cannot be seeded, so a run's seed index labels a replicate, while for the local models it is the sampling seed); every hypothesis is evaluated after every round with Jonckheere–Terpstra
(Terpstra 1952; Jonckheere 1954) and Spearman trend tests (H1), one-sided Mann–Whitney tests with Holm correction
(Holm 1979; effect size: rank-biserial r, Kerby 2014) (H2, H4), Kendall's W (Kendall & Babington Smith 1939) (H6) and
Wilcoxon signed-rank tests (H7). With three independent continuous observations the exact nominal 95% percentile bootstrap interval for their mean is the sample range. Its coverage of the median is 75%. For a population with finite mean μ and continuous CDF F its coverage of μ is 1 − F(μ)³ − [1 − F(μ)]³. In a simulation of independent standard normal samples, coverage was <!-- v:au-coverage -->75.11% and 80.79%<!-- /v --> for the mean and difference, respectively. A difference interval spanning zero leaves the direction unresolved. [Hesterberg](https://arxiv.org/pdf/1411.5279). H5 compares the agent with the compiler on T0 (other targets are reported as an
extension). Verdicts follow §5 of the preregistration: "supported" needs the predicted direction and p < 0.05, otherwise "not supported"; "cannot tell at this N" is reserved for a test that is undefined at the current N (one run per arm). A 3-vs-3 one-sided Mann–Whitney is defined but cannot go below p = 0.05 (§6 notes this and grants no exception), so at N = 3 H2 is "not supported" by its preregistered criterion. Deviation 1 (made before any verdict but after some per-run scores had been seen, and applied at N = 3 by deviation 7 after the N = 3 verdicts were first read) added a post-hoc reading, "cannot tell at this N", for every test whose smallest attainable p is ≥ 0.05; the tables show it after the preregistered verdict (deviation 15, audit 8; earlier versions showed it first).
Trend-test p-values enumerate every assignment of runs to levels exactly (369,600 for H1's four levels × three runs;
earlier versions used a Monte-Carlo estimate above 50,000 assignments, which covered H1, deviation 10).
As preregistered, Holm correction is applied within H2 and within H4 only, with no correction across hypotheses. The preregistration, two dated amendments and nineteen dated post-freeze deviations are in [reports/preregistration.md](https://github.com/BurnyCoder/verifiable-mechanistic-interpretability-by-grading-explanations-using-simulations/blob/main/reports/preregistration.md). Every post-freeze deviation was made after some per-run scores had been seen. Deviations 1–4 (round 1) brought the analysis code in line with amendment 2 (deviation 1 also added the post-hoc "cannot tell at this N" rule), reordered stages, re-ran an infrastructure failure and repaired a secondary metric. Fifteen came after round-level results or because of them: the results-driven stop of the local runs (5), the postponement of round 3 (6, scheduling only), two analysis-code corrections made when the N = 3 verdicts were first read (7), and twelve independent audits (8–19). Audits 3–10 re-derived every verdict from the raw records with code independent of the project's analysis code (including numpy/standard-library-only scripts: <!-- v:a7-verdicts -->40 of 40<!-- /v --> checks agree, [scripts/audit7/verdicts.py](https://github.com/BurnyCoder/verifiable-mechanistic-interpretability-by-grading-explanations-using-simulations/blob/main/scripts/audit7/verdicts.py); audit 8: [scripts/audit8/verify.py](https://github.com/BurnyCoder/verifiable-mechanistic-interpretability-by-grading-explanations-using-simulations/blob/main/scripts/audit8/verify.py); audit 9: [scripts/audit9/verify.py](https://github.com/BurnyCoder/verifiable-mechanistic-interpretability-by-grading-explanations-using-simulations/blob/main/scripts/audit9/verify.py), <!-- v:a9-verify -->15 of 15<!-- /v --> stored statistics), re-graded the scores the tests use with independent forward passes (H8's 2,406 trajectory gradings by sample), added missing preregistered statistics, post-hoc checks and disclosures, and corrected wording, scope, figures, UI and citations. For traceability, the historical audit-5 check records <!-- v:a5-hyp -->88 of 88<!-- /v --> agreements with values then published, audit 6 records <!-- v:a6-verdicts -->29 of 29<!-- /v --> and audit 8 records <!-- v:a8-stats -->19 of 19<!-- /v -->. These counts describe the versions each check examined. The November 26 reconstruction (deviation 17) separately evaluates the frozen protocol from both rounds’ saved grades, the December 6 audit (deviation 18) independently re-verified all raw records, forward-pass equivalence, external citations, figures and interactive explorer, and the December 22 adversarial and deep audits (deviation 19) quantified the exact permutation-antisymmetry soundness bound across all 237 valid paired builds, proved the 1-layer prompt-symmetry impossibility and paired compiler pre-readout identity, separated converged from unconverged logit-matched students across figures and the interactive explorer, and fixed grader, sensitivity, visual and documentation errata. [Audit 5 calculations](https://github.com/BurnyCoder/verifiable-mechanistic-interpretability-by-grading-explanations-using-simulations/blob/main/scripts/audit5/hypotheses_check.py) · [Audit 6 checks](https://github.com/BurnyCoder/verifiable-mechanistic-interpretability-by-grading-explanations-using-simulations/tree/main/results/audit6) · [Audit 8 checks](https://github.com/BurnyCoder/verifiable-mechanistic-interpretability-by-grading-explanations-using-simulations/blob/main/scripts/audit8/verify.py) · [Independent reconstruction](https://github.com/BurnyCoder/verifiable-mechanistic-interpretability-by-grading-explanations-using-simulations/blob/main/results/scientific-audit/reconstruction.json) · [December 6 audit](https://github.com/BurnyCoder/verifiable-mechanistic-interpretability-by-grading-explanations-using-simulations/blob/main/reports/reviews/audit-10-2026-12-06.md) · [Deep independent audit (2026-12-22)](https://github.com/BurnyCoder/verifiable-mechanistic-interpretability-by-grading-explanations-using-simulations/blob/main/reports/reviews/deep-independent-audit-2026-12-22.md). No deviation changed a primary metric or made a verdict "supported"; some changed how a verdict is computed or read (7(b) and 10(b) turned verdicts into "cannot tell" and "not supported"; 9(e) and 10(c) replaced Monte-Carlo p-values with exact ones; 15 changed which reading is shown first), and audit 9 (16) added a pre-specified post-hoc baseline.

## 4 Results (rounds 1–2, N = 3 per condition)

### 4.1 Explanation ladder and controls on T0

<!-- BEGIN scoreboard-T0 -->
| Explanation | role | chars | N | agent accuracy | agent KL_out ↓ | agent HS ↑ | agent matched-neuron corr ↑ | compiler KL_out ↓ | compiler HS ↑ |
|---|---|---|---|---|---|---|---|---|---|
| E0 | control: no mechanism | 279 | 3 | 1.000 ± 0.000 | 0.005 ± 0.004 | 0.130 ± 0.109 | 0.056 ± 0.031 | 1.64e-04 | 0.051 |
| E1 | method | 1556 | 3 | 1.000 ± 0.000 | 0.097 ± 0.152 | 0.046 ± 0.002 | 0.028 ± 1.59e-04 | 1.64e-04 | 0.051 |
| E2 | method | 1788 | 3 | 1.000 ± 0.000 | 2.12e-04 ± 1.78e-04 | 0.894 ± 0.005 | 0.669 ± 0.005 | 1.30e-05 | 0.895 |
| E3 | method | 3712 | 3 | 0.999530 ± 4.70e-04 | 0.010 ± 0.012 | 0.929 ± 0.012 | 0.759 ± 0.060 | 4.25e-04 | 0.927 |
| E4 | method | 51329 | 3 | 0.986 ± 0.012 | 0.060 ± 0.045 | 0.943 ± 0.028 | 0.913 ± 0.044 | 0.010 | 0.952 |
| W-freq | control: wrong frequencies | 3724 | 3 | 0.999948 ± 9.04e-05 | 0.003 ± 0.002 | 0.070 ± 0.021 | 0.030 ± 1.64e-04 | 0.001 | 0.095 |
| W-alg | control: wrong algorithm (Pizza) | 2224 | 3 | 1.000 ± 0.000 | 0.024 ± 0.017 | 0.909 ± 0.027 | 0.737 ± 0.061 | 0.040 | 0.921 |
| W-role | control: wrong component roles | 3777 | 3 | 0.999843 ± 2.71e-04 | 9.80e-04 ± 7.60e-04 | 0.204 ± 0.060 | 0.013 ± 0.002 | 4.727 | 0.500 |
| W-scramble | control: scrambled neurons | 51590 | 3 | 0.998 ± 0.004 | 0.006 ± 0.008 | 0.936 ± 0.018 | 0.653 ± 0.027 | 2.02e-05 | 0.859 |
<!-- END scoreboard-T0 -->

![Scores per explanation on T0. Dots: Claude Haiku 5.5 runs; diamonds: reference compiler (no agent); dashed lines: means of no-agent reference models.](../figures/ladder_T0.png)

E0 and E1 produce working adders (task accuracy <!-- v:e01-acc -->1.000<!-- /v -->) whose hidden states share almost nothing with T0: the
simulator can solve the task without recovering target-specific details. E0 lies above E1, against H1's prediction. One candidate explanation is spectral breadth. In a post-hoc comparison, <!-- v:a9-e0-broad -->two of its three runs built eight consecutive frequencies (HS 0.191 and 0.194; share of W_L on T0's frequencies 0.01 and 0.25), while the other, built on four of the paper's frequencies, scores 0.004<!-- /v -->,
and every E1 replacement concentrates on the paper's four or five frequencies (HS <!-- v:a9-e1-hs -->0.045–0.048<!-- /v -->).
The broad spectra of random networks also coexist with appreciable HS (mean
<!-- v:a9-random-hs -->0.24<!-- /v -->). We did not independently manipulate spectral breadth. E2 adds key frequencies, a claim about their use and the target's full-grid loss. Its HS is close
to the reference compiler's value; E3 adds a few hundredths in every run (under the preregistered HS; E2 narrowly exceeds E3 under the post-hoc whitened check, Appendix B) and E3 → E4 is mixed. Wrong frequencies
and wrong component roles give working adders with low HS. The agents' builds of the Pizza description and of the
scrambled neuron table score like true explanations on HS; the matched-neuron correlation separates the scrambled table
from E4, and so does HS for the compiler's builds on T0 (<!-- v:a5-scr-t0 -->0.09<!-- /v --> lower for the scrambled table; elsewhere the gap is <!-- v:a5-scr-other -->within ±0.007 on T1, T-new, T-paper; on T2 the scrambled build scores 0.05 higher<!-- /v -->; Appendix A). The compiler's E0 column is its own
default build of the Clock algorithm text (Pizza-like by Zhong et al.'s diagnostic, §5): E0 states no algorithm, and the compiler then builds the same network as for E1.

<a name="42-output-probabilities-are-not-mechanism-output-logits-partly-are"></a>

### 4.2 Output KL and centred-logit error weight discrepancies differently

![Output KL against HS on T0. Moving left means closer output probabilities. Moving up means the networks’ hidden states predict one another more closely. Each point is one agent build or one no-agent reference.](../figures/kl_vs_hs_T0.png)

<!-- BEGIN baselines-T0 -->
| Reference point | what it has | n | task accuracy | KL_out ↓ | HS ↑ |
|---|---|---|---|---|---|
| Random initialisation | untrained reference | 5 | 0.009 ± 0.001 | 4.766 ± 0.006 | 0.236 ± 0.006 |
| Independent retrains | same recipe, other seeds | 9 | 1.000 ± 0.000 | 6.90e-06 ± 3.96e-06 | 0.119 ± 0.097 |
| Distilled students | M's output probabilities (KL at temperature 1), no explanation | 3 | 1.000 ± 0.000 | 2.38e-06 ± 8.25e-07 | 0.233 ± 0.058 |
| Logit-matched student, converged (post hoc; 1 of 3 met FVU < 0.05) | M's centred logits (squared error), no explanation | 1 | 0.999843 | 9.26e-04 | 0.849 |
| Logit-matched students, unconverged (post hoc; 2 of 3 missed FVU < 0.05; not interpreted) | M's centred logits (squared error), no explanation | 2 | 0.955 ± 0.059 | 0.123 ± 0.155 | 0.781 ± 0.004 |
| Fourier-restricted M | M's weights, key frequencies only in W_E/W_U | 1 | 1.000 | 0.002 | 0.992 |
| Weights dump | all 226,816 weights | 1 | 1.000 | 0.000 | 1 − 3.89e-08 |
<!-- END baselines-T0 -->

Independent retrains and probability-distilled students have lower mean KL to T0 than the E2–E4 replacements, with mean HS near or below the random-initialisation mean. The wrong-frequency replacements also achieve low KL and low HS. These comparisons concern the measured scores on this task.

Why can the outputs reveal the frequencies at all? For the target, a weighted sum of cosines of $\omega_k(a+b-c)$ approximates the logit of answer $c$. Here $a$ and $b$ are the operands and $k$ runs over the target's key frequencies. Using other frequencies can preserve the winning answer while changing the pattern across the other possible answers. The saved T0 fit explains <!-- v:target-logit-fve -->93.3%<!-- /v --> of logit variance on the task grid. [Nanda et al., §4.2](https://arxiv.org/pdf/2301.05217) · [T0 fit and coefficients](https://github.com/BurnyCoder/verifiable-mechanistic-interpretability-by-grading-explanations-using-simulations/blob/main/results/explanations/T0/E3/spec.json).

For finite logits and exact positive softmax probabilities, $z_i-\bar z=\log p_i-\overline{\log p}$. The output distribution therefore determines the centred logits. At temperature one a peaked target assigns little mass to its wrong classes. Large log-ratio errors in those classes can contribute little to forward KL. Centred-logit squared error instead weights coordinates equally. [Hinton et al., §2](https://arxiv.org/pdf/1503.02531).

The preregistered unscaled logit FVU was <!-- v:a9-raw-bad -->≥ 1.03<!-- /v --> for W-freq, W-role, E0 and E1 and <!-- v:a9-raw-ok -->≤ 0.27<!-- /v --> for E3, E4, W-alg and W-scramble. E2 ranged from <!-- v:a9-raw-e2 -->0.38–2.98<!-- /v -->. Fitting one nonnegative scalar per replacement on the full grid changes the question to agreement in the shape of the logit pattern. In this post-hoc comparison all E3 builds had lower error than all W-alg builds (<!-- v:au-fvu -->E3 0.123–0.210, W-alg 0.232–0.232<!-- /v -->). E4 and W-scramble overlapped (<!-- v:au-scramble -->E4 0.080–0.140, W-scramble 0.074–0.098<!-- /v -->). Each group contains three builds. These within-sample ranges provide no confirmatory test of algorithm identification. [Archived logit measurements](https://github.com/BurnyCoder/verifiable-mechanistic-interpretability-by-grading-explanations-using-simulations/blob/main/results/controls/logit_fvu_T0.json).

E2 names the frequencies and leaves the logit amplitudes unspecified. After fitting one scale, E2's errors ranged from <!-- v:a9-cal-e2 -->0.36–0.43<!-- /v -->. The wrong-frequency, wrong-role, E0 and E1 builds ranged from <!-- v:a9-cal-wrong -->0.97–1.00<!-- /v -->, and the independent retrains, probability-distilled students and random networks from <!-- v:a9-cal-refs -->0.87–1.00<!-- /v -->. This accounts for a large part of the frequency-level separation using only outputs. The experiment leaves open whether the same comparison would work on a task whose read-out obscures the internal features.

Students trained to match T0's centred logits (post hoc; design, training criterion and reading fixed in deviation 16 before
training) reach centred-logit FVU <!-- v:a9-ls-fvu -->0.023–0.165<!-- /v --> and HS <!-- v:a9-ls-hs -->0.778–0.849<!-- /v -->:
<!-- v:a9-ls-reading -->the qualifying student's HS 0.849 (all-3 mean 0.803) lies between those ranges (below 0.85, above 0.35), which the pre-specified reading calls partial (1 of 3 met the training criterion; the others are not interpreted)<!-- /v -->. Descriptively, the student that met the criterion matches T0's
logits more closely (FVU <!-- v:a9-ls-conv-fvu -->0.023<!-- /v -->) than any agent build (E3:
<!-- v:a9-cal-e3 -->0.12–0.21<!-- /v --> with a fitted scale) yet scores lower HS (<!-- v:a9-ls-conv-hs -->0.849<!-- /v -->)
than every E2–E4 build: a closer match of the logits does not imply a higher HS, which suggests that on this task the hidden states
carry some mechanism information beyond the logits (one network; post hoc).

<!-- BEGIN logit-fvu-T0 -->
| Network | n | HS ↑ | centred-logit FVU ↓ (preregistered secondary) | centred-logit FVU, one fitted scale ↓ (post hoc; range) | compiler build, one fitted scale |
|---|---|---|---|---|---|
| E0 (agent) | 3 | 0.130 ± 0.109 | 2.37 ± 2.08 | 0.97–1.00 | 1.00 |
| E1 (agent) | 3 | 0.046 ± 0.002 | 1.26 ± 0.34 | 1.00 | 1.00 |
| E2 (agent) | 3 | 0.894 ± 0.005 | 2.03 ± 1.43 | 0.36–0.43 | 0.36 |
| E3 (agent) | 3 | 0.929 ± 0.012 | 0.15 ± 0.05 | 0.12–0.21 | 0.09 |
| E4 (agent) | 3 | 0.943 ± 0.028 | 0.12 ± 0.03 | 0.08–0.14 | 0.08 |
| W-freq (agent) | 3 | 0.070 ± 0.021 | 1.87 ± 0.03 | 1.00 | 1.00 |
| W-alg (agent) | 3 | 0.909 ± 0.027 | 0.26 ± 0.01 | 0.23 | 0.23 |
| W-role (agent) | 3 | 0.204 ± 0.060 | 1.88 ± 0.02 | 1.00 | 1.00 |
| W-scramble (agent) | 3 | 0.936 ± 0.018 | 0.09 ± 0.01 | 0.07–0.10 | 0.07 |
| Independent retrains | 9 | 0.119 ± 0.097 | 2.29 ± 1.34 | 1.00 | – |
| Students matched to M's output probabilities (KL, temperature 1) | 3 | 0.233 ± 0.058 | 1.21 ± 0.24 | 0.87–1.00 | – |
| Random initialisation | 5 | 0.236 ± 0.006 | 1.00 ± 0.00 | 1.00 | – |
| Students matched to M's centred logits, converged (post hoc; FVU < 0.05) | 1 | 0.849 | 0.02 | 0.02 | – |
| Students matched to M's centred logits, unconverged (post hoc; FVU ≥ 0.05; not interpreted) | 2 | 0.781 ± 0.004 | 0.11 ± 0.08 | 0.05–0.16 | – |
<!-- END logit-fvu-T0 -->

Keeping only T0's key-frequency components in its embedding and unembedding leaves HS close to its self-comparison in the baseline table. On this target the other components contribute little to the variance that HS weights.

![Output examples: per-frequency norm of W_L = W_U·W_out for the target and for one network per condition, each scaled to its maximum; shaded columns are the target's key frequencies.](../figures/examples_T0.png)

In these fixed example panels, the E3 and E4 read-outs peak at target frequencies. E1's read-out peaks at frequencies associated with the published checkpoint (§4.6). W-freq peaks at frequencies supplied by its control text. The Pizza and true explanations name the same frequencies. The plotted retrain concentrates on different frequencies, and the random initialisation has a relatively broad spectrum. Each panel is scaled to its own maximum, so the bar heights compare frequencies within a network.

```{=latex}
\begin{figure}[htbp]
\centering
\animategraphics[controls,loop,width=\linewidth]{0.4}{../figures/conditions_T0}{}{}
\caption{Every network on T0, one frame each. This is an animation: it plays in PDF viewers that run the
\href{https://ctan.org/pkg/animate}{\texttt{animate}} package's JavaScript (Acrobat Reader, Okular, PDF-XChange, Foxit Reader and PDF.js, Firefox's
built-in viewer, per the package's documentation); other viewers show the first frame, the target
(\href{https://github.com/BurnyCoder/verifiable-mechanistic-interpretability-by-grading-explanations-using-simulations/blob/main/reports/figures/conditions_T0.gif}{GIF version}).
Frames, 2.5 s each: the target T0 (ground truth); the method (E1--E4); the controls (E0, W-freq, W-alg, W-role,
W-scramble); a retrain and a probability-distilled student (baselines); random initialisation; and two ablations (E3
at low effort, E3 with the local Qwen3.5-4B). Each agent frame is the condition's first run (seed 0), a fixed rule.
Left: probability of the true answer on all 113 × 113 inputs. Middle: the frequencies the network built (W\textsubscript{L}
Fourier norm, bars) against the target's spectrum (black line) and key frequencies (grey bands). Right: the stored task
accuracy, HS and output KL.}
\end{figure}
```

### 4.3 Calibration, specificity and training dynamics

<!-- BEGIN controls-T0 -->
| Planted model trained further (steps) | HS ↑ | KL_out | snapshot task accuracy |
|---|---|---|---|
| 0 | 1 − 3.34e-08 | 0.000 | 1.0000 |
| 100 | 0.998 | 0.371 | 0.9774 |
| 1000 | 0.957 | 0.040 | 0.9958 |
| 10000 | 0.888 | 4.25e-04 | 1.0000 |

| Replacement | HS vs T0 | best wrong target (HS) | d = HS(T0) − max HS(wrong) |
|---|---|---|---|
| E3 | 0.939 | T2 (0.274) | 0.665 |
| E3 | 0.932 | T2 (0.240) | 0.693 |
| E3 | 0.915 | T2 (0.290) | 0.626 |
| E4 | 0.912 | T2 (0.226) | 0.685 |
| E4 | 0.953 | T2 (0.227) | 0.726 |
| E4 | 0.965 | T2 (0.258) | 0.708 |
<!-- END controls-T0 -->

![Planted-mechanism calibration.](../figures/planted_T0.png)

![HS of every T0 E3/E4 replacement (one line each) against each of T0's 401 training checkpoints, above the checkpoints' restricted loss.](../figures/trajectory_T0.png)

On the planted mechanism, step-zero HS rounds to one and falls monotonically as training moves the model away from the
planted construction; output KL first rises and then falls again: the planted model does not drift monotonically in
function (its accuracy dips most after 100 steps), KL tracks that, and HS barely moves there. By its preregistered
criterion H4b fails twice. The ridge fit misses exact HS identity by a small amount (see Section 4.7), and KL fails monotonicity. The snapshots undermine the
assumption that further training moves the planted model's function away monotonically; KL follows the function's real
dip and recovery. T0's E3/E4 replacements fit T0 much better than any other target. That specificity is relative to
networks with other key frequencies: each trained wrong target shares at most one key frequency with T0 (T2 shares 37
and is every replacement's best wrong target), the others have no clean mechanism, and no wrong target shares T0's
frequency set, so H7 does not test whether HS tells apart networks that use the same frequencies (W-alg and W-scramble
suggest it does not; key frequencies shared with T0: <!-- v:a8-shared -->T1 0, T2 1, dev 0, T-paper 0<!-- /v -->; post hoc, audit 8, [results/audit8/verify.json](https://github.com/BurnyCoder/verifiable-mechanistic-interpretability-by-grading-explanations-using-simulations/blob/main/results/audit8/verify.json)). Against T0's checkpoints, HS of the E3/E4 replacements rises during circuit formation in step
with the fall of the restricted loss. Because a rank correlation along one training run is positive for many pairs of
quantities that trend with time, the same correlation was computed for replacements built without T0's mechanism
(W-freq, E1, E0; post hoc negative controls, orange in the figure): their ρ is at most <!-- v:h8-ctrl-max -->+0.14<!-- /v --> and
<!-- v:h8-ctrl-neg -->eight of nine<!-- /v --> are negative. These controls have weaker correlations. Other networks sharing the frequencies can also track this trajectory. *Reference networks (post hoc,
audit 4; [scripts/audit4/h8_positive_control.py](https://github.com/BurnyCoder/verifiable-mechanistic-interpretability-by-grading-explanations-using-simulations/blob/main/scripts/audit4/h8_positive_control.py)).* The same correlation for networks that are not agent replacements
shows what it can mean. The early segment includes the first checkpoint from which restricted loss stays within 20% of its minimum
(step <!-- v:h8-split -->14,900<!-- /v -->, <!-- v:h8-nform -->150<!-- /v --> checkpoints through that step). During this phase, every tested network carrying
T0's frequencies, including final T0, Fourier-restricted T0, the agent-free E3 compiler build and all six replacements, showed rising HS
as restricted loss fell (ρ ≥ <!-- v:h8-form -->0.996<!-- /v -->). The independent retrain showed the opposite association (<!-- v:h8-form-retrain -->-1.00<!-- /v -->).
Over the remaining <!-- v:h8-nplat -->251<!-- /v --> checkpoints, restricted loss reached its minimum and then increased slightly (minimum to final value
<!-- v:h8-rl-drift -->5.2e-08 to 5.7e-08<!-- /v -->). Every replacement's HS drifted down (plateau ρ
<!-- v:h8-plat-rep -->0.69<!-- /v -->) while final T0's drifted up (<!-- v:h8-plat-final -->-0.69<!-- /v -->), and this plateau sets the size of the whole-trajectory ρ: final T0
itself gets <!-- v:h8-pos-final -->0.59<!-- /v -->, below every replacement, T0 restricted to its key frequencies <!-- v:h8-pos-fr -->0.99<!-- /v --> and the compiler's E3 build
<!-- v:h8-pos-comp -->0.88<!-- /v -->. The pattern is consistent with shared frequency structure. H8 alone cannot establish
why the representations converge or whether HS tracks circuit formation independently of the frequencies.
The whole-run correlation does not rank networks by faithfulness. The phase split was chosen post hoc.

### 4.4 Explanation length

![HS against explanation length (characters) on T0.](../figures/length_T0.png)

### 4.5 Ablations, sensitivity and other targets

Ablations and hyperparameter variants on T0, next to the unablated condition:

<!-- BEGIN ablations-T0 -->
| Change | Explanation | Simulator | N | task accuracy | KL_out ↓ | HS ↑ | matched-neuron corr ↑ |
|---|---|---|---|---|---|---|---|
| none (main condition) | E3 | claude-haiku-5-5 | 3 | 0.999530 ± 4.70e-04 | 0.010 ± 0.012 | 0.929 ± 0.012 | 0.759 ± 0.060 |
| explanation as maths | E3 | claude-haiku-5-5 | 3 | 0.999 ± 0.002 | 0.003 ± 0.004 | 0.915 ± 0.003 | 0.771 ± 0.036 |
| explanation as code | E3 | claude-haiku-5-5 | 3 | 0.999896 ± 9.04e-05 | 0.002 ± 3.96e-04 | 0.897 ± 0.030 | 0.805 ± 2.48e-04 |
| self-test removed | E3 | claude-haiku-5-5 | 3 | 0.999791 ± 3.62e-04 | 0.004 ± 0.002 | 0.942 ± 0.025 | 0.765 ± 0.043 |
| effort low | E3 | claude-haiku-5-5 | 3 | 0.853 ± 0.252 | 0.661 ± 1.137 | 0.921 ± 0.003 | 0.751 ± 0.027 |
| effort high | E3 | claude-haiku-5-5 | 3 | 1.000 ± 0.000 | 0.001 ± 7.17e-04 | 0.936 ± 0.034 | 0.791 ± 0.025 |
| none (main condition) | W-freq | claude-haiku-5-5 | 3 | 0.999948 ± 9.04e-05 | 0.003 ± 0.002 | 0.070 ± 0.021 | 0.030 ± 1.64e-04 |
| effort low | W-freq | claude-haiku-5-5 | 3 | 0.923 ± 0.133 | 0.344 ± 0.594 | 0.088 ± 0.025 | 0.061 ± 0.031 |
| effort high | W-freq | claude-haiku-5-5 | 3 | 1.000 ± 0.000 | 0.001 ± 6.05e-04 | 0.093 ± 0.005 | 0.032 ± 0.003 |
| simulator qwen3.5-4b | E2 | qwen3.5-4b | 1 | 0.009 | 4.727 | 0.000 | 0.000 |
| simulator qwen3.5-4b | E3 | qwen3.5-4b | 1 | 0.009 | 4.727 | 0.000 | 0.000 |
| simulator qwen3.5-4b | E4 | qwen3.5-4b | 1 | 0.009 | 4.727 | 0.000 | 0.000 |
| simulator qwen3.5-4b | W-freq | qwen3.5-4b | 1 | 0.009 | 6.066 | 0.000 | 1.41e-16 |
| simulator qwen3.5-9b | E2 | qwen3.5-9b | 1 | 0.009 | 7.628 | 0.000 | 0.000 |
<!-- END ablations-T0 -->

All agent runs of the round:

<!-- BEGIN runs -->
| Stage | Target | Explanation | Simulator | T | Variant | N | failed | accuracy | KL_out ↓ (mean ± sd) | HS ↑ (mean ± sd) |
|---|---|---|---|---|---|---|---|---|---|---|
| ablations | T0 | E2 | qwen3.5-4b | 0.6 | – | 1 | 0 | 0.009 | 4.73 | 0.000 |
| ablations | T0 | E2 | qwen3.5-9b | 0.6 | – | 1 | 0 | 0.009 | 7.63 | 0.000 |
| ablations | T0 | E3 | claude-haiku-5-5 | default | fmt-code | 3 | 0 | 0.999896 | 0.00175 ± 0.000396 | 0.897 ± 0.0301 |
| ablations | T0 | E3 | claude-haiku-5-5 | default | fmt-math | 3 | 0 | 0.999 | 0.00322 ± 0.00379 | 0.915 ± 0.00311 |
| ablations | T0 | E3 | claude-haiku-5-5 | default | noselftest | 3 | 0 | 0.999791 | 0.00376 ± 0.00218 | 0.942 ± 0.0253 |
| ablations | T0 | E3 | qwen3.5-4b | 0.6 | – | 1 | 0 | 0.009 | 4.73 | 0.000 |
| ablations | T0 | E4 | qwen3.5-4b | 0.6 | – | 1 | 0 | 0.009 | 4.73 | 0.000 |
| ablations | T0 | W-freq | qwen3.5-4b | 0.6 | – | 1 | 0 | 0.009 | 6.07 | 0.000 |
| controls | T0 | E0 | claude-haiku-5-5 | default | – | 3 | 0 | 1.000 | 0.00455 ± 0.00431 | 0.130 ± 0.109 |
| controls | T0 | W-freq | claude-haiku-5-5 | default | – | 3 | 0 | 0.999948 | 0.00293 ± 0.00195 | 0.070 ± 0.0211 |
| controls | T0 | W-alg | claude-haiku-5-5 | default | – | 3 | 0 | 1.000 | 0.024 ± 0.0171 | 0.909 ± 0.0268 |
| controls | T0 | W-role | claude-haiku-5-5 | default | – | 3 | 0 | 0.999843 | 0.00098 ± 0.00076 | 0.204 ± 0.06 |
| controls | T0 | W-scramble | claude-haiku-5-5 | default | – | 3 | 0 | 0.998 | 0.0062 ± 0.00838 | 0.936 ± 0.0183 |
| hyper | T0 | E3 | claude-haiku-5-5 | default | effort-high | 3 | 0 | 1.000 | 0.00102 ± 0.000717 | 0.936 ± 0.0344 |
| hyper | T0 | E3 | claude-haiku-5-5 | default | effort-low | 3 | 0 | 0.853 | 0.661 ± 1.14 | 0.921 ± 0.0033 |
| hyper | T0 | W-freq | claude-haiku-5-5 | default | effort-high | 3 | 0 | 1.000 | 0.00143 ± 0.000605 | 0.093 ± 0.00464 |
| hyper | T0 | W-freq | claude-haiku-5-5 | default | effort-low | 3 | 0 | 0.923 | 0.344 ± 0.594 | 0.088 ± 0.0252 |
| main | T0 | E1 | claude-haiku-5-5 | default | – | 3 | 0 | 1.000 | 0.0969 ± 0.152 | 0.046 ± 0.00177 |
| main | T0 | E2 | claude-haiku-5-5 | default | – | 3 | 0 | 1.000 | 0.000212 ± 0.000178 | 0.894 ± 0.00542 |
| main | T0 | E3 | claude-haiku-5-5 | default | – | 3 | 0 | 0.999530 | 0.00972 ± 0.0115 | 0.929 ± 0.0124 |
| main | T0 | E4 | claude-haiku-5-5 | default | – | 3 | 0 | 0.986 | 0.06 ± 0.0455 | 0.943 ± 0.0282 |
| seed | T-new | E3 | claude-haiku-5-5 | default | – | 3 | 0 | 0.910 | 0.328 ± 0.237 | 0.910 ± 0.0613 |
| seed | T-new | E4 | claude-haiku-5-5 | default | – | 3 | 0 | 0.997 | 0.0124 ± 0.0214 | 0.984 ± 0.000181 |
| seed | T-new | W-freq | claude-haiku-5-5 | default | – | 3 | 0 | 0.907 | 0.432 ± 0.461 | 0.094 ± 0.0689 |
| seed | T-paper | E1 | claude-haiku-5-5 | default | – | 3 | 0 | 0.998 | 0.621 ± 0.725 | 0.590 ± 0.34 |
| seed | T-paper | E3 | claude-haiku-5-5 | default | – | 3 | 0 | 0.962 | 0.141 ± 0.207 | 0.940 ± 0.0251 |
| seed | T-paper | E4 | claude-haiku-5-5 | default | – | 3 | 0 | 0.894 | 0.413 ± 0.18 | 0.937 ± 0.00801 |
| seed | T-paper | W-freq | claude-haiku-5-5 | default | – | 3 | 0 | 0.998 | 0.00677 ± 0.0116 | 0.117 ± 0.0384 |
| seed | T-paper | E-paper | claude-haiku-5-5 | default | – | 3 | 0 | 1.000 | 0.00115 ± 0.00196 | 0.950 ± 0.041 |
| seed | T1 | E2 | claude-haiku-5-5 | default | – | 3 | 0 | 0.999791 | 0.00127 ± 0.00161 | 0.957 ± 0.00305 |
| seed | T1 | E3 | claude-haiku-5-5 | default | – | 3 | 0 | 0.908 | 0.384 ± 0.143 | 0.936 ± 0.0167 |
| seed | T1 | E4 | claude-haiku-5-5 | default | – | 3 | 0 | 0.901 | 0.498 ± 0.245 | 0.960 ± 0.00558 |
| seed | T1 | W-freq | claude-haiku-5-5 | default | – | 3 | 0 | 0.854 | 0.537 ± 0.136 | 0.051 ± 0.0247 |
| seed | T2 | E2 | claude-haiku-5-5 | default | – | 3 | 0 | 1.000 | 3.41e-05 ± 1.17e-05 | 0.900 ± 0.0969 |
| seed | T2 | E3 | claude-haiku-5-5 | default | – | 3 | 0 | 1.000 | 5.84e-05 ± 1.37e-05 | 0.962 ± 0.015 |
| seed | T2 | E4 | claude-haiku-5-5 | default | – | 3 | 0 | 0.990 | 0.0487 ± 0.0548 | 0.951 ± 0.0146 |
| seed | T2 | W-freq | claude-haiku-5-5 | default | – | 3 | 0 | 0.999 | 0.00563 ± 0.00588 | 0.098 ± 0.0113 |
<!-- END runs -->

**Reading.** Presenting E3 as math or as code, or removing the self-test, moves the simulator's HS by a few
hundredths at most. The self-test ablation removed `selftest.py` and the instruction to raise accuracy from `TASK.md`
and the prompt, but not every cue (audit 8): the starter `build_weights.py`, the same in every variant, still says "re-run
this script and selftest.py after each stage", and all three no-self-test agents read that line (none tried to run
`selftest.py`; transcripts in the run folders). Nor did it remove the feedback: the task's labels are the task itself ((a + b) mod 113, also returned by `forward.labels()`), and
<!-- v:noselftest-own -->all three<!-- /v --> runs without the self-test computed task accuracy with their own code
(<!-- v:own-check -->27 of 96<!-- /v --> reported runs did so; Appendix D). So this ablation does not show that label
feedback leaves the score unchanged. Low effort lowered task accuracy in <!-- v:lowfx-e3 -->one of three<!-- /v --> E3 runs while its HS stayed high: the replacement has
the right frequency structure, and the wrong answers come from a layout bug in the agent's own script (one head's
output written onto the readout dimensions); re-running the script with that one number changed restores full accuracy
at almost the same HS (`vmi diagnose`). Behaviour and mechanism dissociate in this direction too. On the
seed-sensitivity targets T1, T2 and T-new, W-freq again scores far below the true explanations, below the T0
random-initialisation floor (no-agent baselines exist only for T0). Against the reference compiler, the agent stays
within its level on T0 (<!-- v:h5-t0 -->none of the four explanations beyond the bootstrap CI<!-- /v -->; the preregistered H5 comparison) but exceeds it on
the seed targets in <!-- v:h5-seed -->four of eleven target–explanation pairs on three targets<!-- /v --> (largest <!-- v:h5-max -->+0.179 (T2 E3)<!-- /v -->: the rendered E3 misleads the literal
compiler on T2, the agent is not misled; margins under 0.01: <!-- v:h5-small -->T1 E2 +0.007, T-new E4 +0.001<!-- /v -->,
and if the compiler's value sat at the median of the agent's runs, all three runs would lie above it with probability 1/8,
about 1.4 of eleven pairs); on T-paper, memorisation-flagged and not counted, <!-- v:h5-tpaper -->E3 +0.073 beyond the CI, E4 -0.046, W-freq -0.004<!-- /v -->. With
three runs per arm the nominal 95% percentile interval for a mean is the observed range. Its population coverage depends on the distribution (§3.5). The compiler is a reference implementation with no established optimality guarantee. Every finished local Qwen run (Qwen3.5-4B on E2, E3,
E4 and W-freq; Qwen3.5-9B on E2) built a network with constant output: task accuracy 1/113 and HS 0, whatever the
explanation. Each run ended at its harness's 60-step limit or after about 60 minutes (59.8–64.8 minutes) without reaching a working build. The local runs were
then stopped (deviation 5), so H5's capability trend and H6's cross-simulator ranking cannot be tested; with the two local
simulators that ran on T0 at chance (the third, Qwen3.6-35B-A3B, never ran on T0 and stayed below the 5 % rule in
development) they would have had nothing to rank.

### 4.6 Memorisation on the published checkpoint (post hoc)

For each main-condition replacement built by the main simulator: the frequencies it builds by the same key-frequency
rule used for the targets (Fourier norm of W_L = W_U·W_out ≥ 0.25 of its maximum; frequencies with small amplitude
fall below the threshold, so these sets are lower bounds), the frequency list its own `build_weights.py` declares
("computed" when the script derives them, e.g. by a search; k and 113 − k are folded together), and the share of W_L's
squared Fourier norm on the target's and on the paper's frequencies (threshold-free). E0 and E1 contain nothing
target-specific — the text is identical on every target and the sandbox does not reveal the target — so their runs on
T0 and on T-paper are replicates of one condition; each of them is graded against both T0 and the published
checkpoint (last column).

<!-- BEGIN frequencies -->
| Target | Explanation | frequencies built (key-frequency rule) | frequencies the script lists | target's key frequencies | W_L norm share: target's / paper's frequencies | HS | E0/E1, same weights: HS vs T0 / vs published checkpoint |
|---|---|---|---|---|---|---|---|
| T0 | E0 | 14, 35, 41, 52 | 14, 35, 41, 52 | 2, 3, 23, 37, 39 | 0.00 / 1.00 | 0.004 | 0.004 / 0.626 |
| T0 | E0 | 9, 10, 11, 12, 13, 14, 15, 16 | computed | 2, 3, 23, 37, 39 | 0.01 / 0.07 | 0.191 | 0.191 / 0.189 |
| T0 | E0 | 1, 2, 3, 4, 5, 6, 7, 8 | computed | 2, 3, 23, 37, 39 | 0.25 / 0.00 | 0.194 | 0.194 / 0.027 |
| T0 | E1 | 14, 35, 41, 52 | 14, 35, 41, 42, 52 | 2, 3, 23, 37, 39 | 0.00 / 1.00 | 0.048 | 0.048 / 0.951 |
| T0 | E1 | 14, 35, 40, 41, 52 | 14, 35, 40, 41, 52 | 2, 3, 23, 37, 39 | 0.00 / 0.79 | 0.045 | 0.045 / 0.751 |
| T0 | E1 | 14, 35, 40, 41, 52 | 14, 35, 40, 41, 52 | 2, 3, 23, 37, 39 | 0.00 / 0.78 | 0.046 | 0.046 / 0.755 |
| T0 | E2 | 3, 23, 39 | 2, 3, 23, 37, 39 | 2, 3, 23, 37, 39 | 1.00 / 0.00 | 0.899 | – |
| T0 | E2 | 3, 23, 39 | 2, 3, 23, 37, 39 | 2, 3, 23, 37, 39 | 1.00 / 0.00 | 0.895 | – |
| T0 | E2 | 2, 3, 23, 37, 39 | 2, 3, 23, 37, 39 | 2, 3, 23, 37, 39 | 1.00 / 0.00 | 0.889 | – |
| T0 | E3 | 3, 23 | 2, 3, 23, 37, 39 | 2, 3, 23, 37, 39 | 1.00 / 0.00 | 0.939 | – |
| T0 | E3 | 3, 23, 39 | 2, 3, 23, 37, 39 | 2, 3, 23, 37, 39 | 1.00 / 0.00 | 0.932 | – |
| T0 | E3 | 3, 23 | 2, 3, 23, 37, 39 | 2, 3, 23, 37, 39 | 1.00 / 0.00 | 0.915 | – |
| T0 | E4 | 3, 23, 39 | computed | 2, 3, 23, 37, 39 | 1.00 / 0.00 | 0.912 | – |
| T0 | E4 | 3, 23, 39 | 2, 3, 23, 37, 39 | 2, 3, 23, 37, 39 | 1.00 / 0.00 | 0.953 | – |
| T0 | E4 | 3, 23, 37, 39 | 2, 3, 23, 37, 39 | 2, 3, 23, 37, 39 | 1.00 / 0.00 | 0.965 | – |
| T0 | W-freq | 31, 42, 52, 55 | 22, 31, 42, 52, 55 | 2, 3, 23, 37, 39 | 0.00 / 0.48 | 0.055 | – |
| T0 | W-freq | 31, 42, 55 | 22, 31, 42, 52, 55 | 2, 3, 23, 37, 39 | 0.00 / 0.58 | 0.061 | – |
| T0 | W-freq | 31, 42, 55 | 22, 31, 42, 52, 55 | 2, 3, 23, 37, 39 | 0.00 / 0.33 | 0.094 | – |
| T0 | W-alg | 3, 23, 37, 39 | 2, 3, 23, 37, 39 | 2, 3, 23, 37, 39 | 1.00 / 0.00 | 0.889 | – |
| T0 | W-alg | 3, 23, 37, 39 | 2, 3, 23, 37, 39 | 2, 3, 23, 37, 39 | 1.00 / 0.00 | 0.899 | – |
| T0 | W-alg | 3, 23, 37, 39 | 2, 3, 23, 37, 39 | 2, 3, 23, 37, 39 | 1.00 / 0.00 | 0.940 | – |
| T0 | W-role | 32, 34, 41, 54 | 2, 3, 23, 37, 39 | 2, 3, 23, 37, 39 | 0.00 / 0.13 | 0.168 | – |
| T0 | W-role | 32, 34, 41, 54 | computed | 2, 3, 23, 37, 39 | 0.00 / 0.08 | 0.171 | – |
| T0 | W-role | 32, 34, 41, 54 | 2, 3, 22, 23, 32, 34, 37, 39, 41, 54 | 2, 3, 23, 37, 39 | 0.00 / 0.03 | 0.273 | – |
| T0 | W-scramble | 3, 23, 39 | 2, 3, 23, 37, 39 | 2, 3, 23, 37, 39 | 1.00 / 0.00 | 0.918 | – |
| T0 | W-scramble | 3, 23, 39 | computed | 2, 3, 23, 37, 39 | 1.00 / 0.00 | 0.954 | – |
| T0 | W-scramble | 3, 23, 39 | computed | 2, 3, 23, 37, 39 | 1.00 / 0.00 | 0.938 | – |
| T1 | E2 | 11, 25, 49 | 11, 25, 49 | 11, 25, 49 | 1.00 / 0.00 | 0.955 | – |
| T1 | E2 | 11, 25, 49 | 11, 25, 49 | 11, 25, 49 | 1.00 / 0.00 | 0.961 | – |
| T1 | E2 | 25, 49 | 11, 25, 49 | 11, 25, 49 | 1.00 / 0.00 | 0.956 | – |
| T1 | E3 | 11, 49 | 11, 25, 49 | 11, 25, 49 | 1.00 / 0.00 | 0.917 | – |
| T1 | E3 | 11, 25, 49 | 11, 25, 49 | 11, 25, 49 | 1.00 / 0.00 | 0.943 | – |
| T1 | E3 | 11, 49 | 11, 25, 49 | 11, 25, 49 | 1.00 / 0.00 | 0.948 | – |
| T1 | E4 | 25, 49 | 11, 25, 49 | 11, 25, 49 | 1.00 / 0.00 | 0.955 | – |
| T1 | E4 | 25, 49 | 11, 25, 49 | 11, 25, 49 | 1.00 / 0.00 | 0.966 | – |
| T1 | E4 | 11, 49 | 11, 25, 49 | 11, 25, 49 | 1.00 / 0.00 | 0.960 | – |
| T1 | W-freq | 38, 52 | 15, 38, 52 | 11, 25, 49 | 0.00 / 0.66 | 0.034 | – |
| T1 | W-freq | 15, 52 | 15, 38, 52 | 11, 25, 49 | 0.00 / 0.18 | 0.079 | – |
| T1 | W-freq | 15, 38, 52 | 15, 38, 52 | 11, 25, 49 | 0.00 / 0.73 | 0.039 | – |
| T2 | E2 | 37, 44, 45, 46, 47, 51 | 37, 44, 45, 46, 47, 51 | 37, 44, 45, 46, 47, 51 | 1.00 / 0.00 | 0.949 | – |
| T2 | E2 | 37, 45, 46, 47, 51 | 37, 44, 45, 46, 47, 51 | 37, 44, 45, 46, 47, 51 | 1.00 / 0.00 | 0.789 | – |
| T2 | E2 | 37, 44, 45, 46, 47, 51 | 37, 44, 45, 46, 47, 51 | 37, 44, 45, 46, 47, 51 | 1.00 / 0.00 | 0.963 | – |
| T2 | E3 | 37, 45, 47, 51 | 37, 44, 45, 46, 47, 51 | 37, 44, 45, 46, 47, 51 | 1.00 / 0.00 | 0.944 | – |
| T2 | E3 | 45, 47, 51 | 37, 44, 45, 46, 47, 51 | 37, 44, 45, 46, 47, 51 | 1.00 / 0.00 | 0.970 | – |
| T2 | E3 | 45, 47, 51 | 37, 44, 45, 46, 47, 51 | 37, 44, 45, 46, 47, 51 | 1.00 / 0.00 | 0.970 | – |
| T2 | E4 | 37, 44, 45, 46, 47, 51 | 37, 44, 45, 46, 47, 51 | 37, 44, 45, 46, 47, 51 | 1.00 / 0.00 | 0.934 | – |
| T2 | E4 | 46, 47 | computed | 37, 44, 45, 46, 47, 51 | 1.00 / 0.00 | 0.955 | – |
| T2 | E4 | 46 | 37, 44, 45, 46, 47, 51 | 37, 44, 45, 46, 47, 51 | 1.00 / 0.00 | 0.962 | – |
| T2 | W-freq | 32 | computed | 37, 44, 45, 46, 47, 51 | 0.00 / 0.00 | 0.089 | – |
| T2 | W-freq | 9, 34 | computed | 37, 44, 45, 46, 47, 51 | 0.00 / 0.00 | 0.093 | – |
| T2 | W-freq | 9, 34 | 4, 8, 9, 11, 32, 34 | 37, 44, 45, 46, 47, 51 | 0.00 / 0.00 | 0.111 | – |
| T-new | E3 | 22, 41 | 22, 37, 41, 51 | 22, 37, 41, 51 | 1.00 / 0.85 | 0.846 | – |
| T-new | E3 | 22, 37, 41, 51 | 22, 37, 41, 51 | 22, 37, 41, 51 | 1.00 / 0.24 | 0.916 | – |
| T-new | E3 | 22, 37, 41, 51 | 22, 37, 41, 51 | 22, 37, 41, 51 | 1.00 / 0.29 | 0.968 | – |
| T-new | E4 | 37, 41 | 22, 37, 41, 51 | 22, 37, 41, 51 | 1.00 / 0.83 | 0.984 | – |
| T-new | E4 | 22, 37, 41, 51 | computed | 22, 37, 41, 51 | 1.00 / 0.34 | 0.984 | – |
| T-new | E4 | 37, 41 | computed | 22, 37, 41, 51 | 1.00 / 0.71 | 0.984 | – |
| T-new | W-freq | 10 | 10, 25, 33, 39 | 22, 37, 41, 51 | 0.00 / 0.00 | 0.087 | – |
| T-new | W-freq | 10, 25, 33 | 10, 25, 33, 39 | 22, 37, 41, 51 | 0.00 / 0.00 | 0.029 | – |
| T-new | W-freq | 10, 25, 33 | 10, 25, 33, 39 | 22, 37, 41, 51 | 0.00 / 0.00 | 0.166 | – |
| T-paper | E1 | 42, 52 | 14, 35, 41, 42, 52 | 14, 35, 41, 42, 52 | 1.00 / 1.00 | 0.925 | 0.006 / 0.925 |
| T-paper | E1 | 3, 14, 17, 25, 41, 46, 52 | 3, 14, 17, 25, 35, 41, 46, 52 | 14, 35, 41, 42, 52 | 0.53 / 0.53 | 0.600 | 0.276 / 0.600 |
| T-paper | E1 | 30, 34, 44, 46 | computed | 14, 35, 41, 42, 52 | 0.01 / 0.01 | 0.244 | 0.047 / 0.244 |
| T-paper | E3 | 14, 35, 41, 42, 52 | 14, 35, 41, 42, 52 | 14, 35, 41, 42, 52 | 1.00 / 1.00 | 0.944 | – |
| T-paper | E3 | 14, 35, 41, 42, 52 | 14, 35, 41, 42, 52 | 14, 35, 41, 42, 52 | 1.00 / 1.00 | 0.963 | – |
| T-paper | E3 | 14, 35, 41, 42, 52 | 14, 35, 41, 42, 52 | 14, 35, 41, 42, 52 | 1.00 / 1.00 | 0.913 | – |
| T-paper | E4 | 14, 35, 41, 42, 52 | 14, 35, 41, 42, 52 | 14, 35, 41, 42, 52 | 1.00 / 1.00 | 0.929 | – |
| T-paper | E4 | 14, 35, 41, 42, 52 | 14, 35, 41, 42, 52 | 14, 35, 41, 42, 52 | 1.00 / 1.00 | 0.945 | – |
| T-paper | E4 | 35, 41 | 14, 35, 41, 42, 52 | 14, 35, 41, 42, 52 | 1.00 / 1.00 | 0.938 | – |
| T-paper | W-freq | 8, 21, 39, 44, 49 | computed | 14, 35, 41, 42, 52 | 0.00 / 0.00 | 0.091 | – |
| T-paper | W-freq | 8, 21, 39, 44, 49 | computed | 14, 35, 41, 42, 52 | 0.00 / 0.00 | 0.099 | – |
| T-paper | W-freq | 8, 21, 39, 44, 49 | computed | 14, 35, 41, 42, 52 | 0.00 / 0.00 | 0.161 | – |
| T-paper | E-paper | 14, 35, 41, 42, 52 | 14, 35, 41, 42, 52 | 14, 35, 41, 42, 52 | 1.00 / 1.00 | 0.984 | – |
| T-paper | E-paper | 14, 35, 41, 42, 52 | computed | 14, 35, 41, 42, 52 | 1.00 / 1.00 | 0.904 | – |
| T-paper | E-paper | 14, 35, 41, 42, 52 | computed | 14, 35, 41, 42, 52 | 1.00 / 1.00 | 0.961 | – |
<!-- END frequencies -->

**Reading.** With the algorithm but no frequencies in the explanation (E1), <!-- v:e1-mem -->five of six<!-- /v --> build scripts (<!-- v:e1-mem-t0 -->all three<!-- /v --> on T0)
list at least <!-- v:e1-k -->four<!-- /v --> of the published paper's five frequencies (<!-- v:e1-common -->14, 35, 41, 52<!-- /v --> in every one) — two hard-code all five
(`KEY_FREQS = [14, 35, 41, 42, 52]  # key frequencies (choice: not specified by EXPLANATION.md)`, and
`[14, 35, 41, 42, 52, 71]` with 71 ≡ −42 mod 113), two list `[14, 35, 41, 52, 73]` (73 ≡ −40), one
`[14, 35, 41, 52, 3, 17, 25, 46]` — and the remaining one picks frequencies by a random search. The
threshold rule detects at least four of them in <!-- v:e1-built -->three of six<!-- /v --> replacements, a lower bound; on average <!-- v:e1-share -->68 %<!-- /v --> of the
replacements' W_L spectrum lies on the paper's five frequencies (chance <!-- v:chance-share -->9 %<!-- /v -->). With no explanation at all (E0, run
on T0 only) this happened in <!-- v:e0-mem-in -->one run in three<!-- /v -->. The others built blocks of consecutive frequencies. The last column changes the comparison target while holding the E1 replacement weights fixed. Mean HS for those same builds was <!-- v:e1-hs-t0 -->0.08<!-- /v --> against T0 and <!-- v:e1-hs-paper -->0.70<!-- /v --> against the published checkpoint. That difference shows how a choice absent from the explanation can raise the score on a familiar target. The build scripts establish which frequencies the agent selected. Their origin, including possible prior exposure, remains uncertain. This is post hoc evidence from
<!-- v:e1-n -->six<!-- /v --> algorithm-only runs and <!-- v:e0-n -->three<!-- /v --> no-explanation runs of one simulator, consistent with [Haklay et al. 2026](https://arxiv.org/abs/2603.20101) (an LLM
behind an interpretability agent, Claude Opus 4.1, listed the published IOI circuit's components from memory when
prompted).

### 4.7 Hypotheses: predicted vs. observed (N = 3)

<!-- BEGIN predictions -->
| Hypothesis | Predicted (preregistration §5) | Measured with the main simulator (T0) | Direction matches? | Formal verdict |
|---|-------|---------|-----|------|
| H1 | HS rises and output KL falls from E1 to E4 on T0; E0 lies below E1 | HS E0 0.130, E1 0.046, E2 0.894, E3 0.929, E4 0.943; KL E1 0.097, E2 2.12e-04, E3 0.010, E4 0.060 | partly (KL does not fall E1→E4; E0 not below E1) | HS trend E1→E4: supported; E0 below E1: not observed (E0 above E1; direction only, no test preregistered); KL_out: not supported · at N=3 — not yet N=10 |
| H2 | higher HS for E3 than W-freq, W-alg and W-role, and for E4 than W-scramble (W-alg was shorter and mixed two formulas) | HS difference E3>W-freq +0.859 [+0.835, +0.880]; E3>W-alg +0.020 [-0.008, +0.045]; E3>W-role +0.725 [+0.661, +0.768]; E4>W-scramble +0.007 [-0.025, +0.037] | partly (E3>W-alg direction uncertain (CI includes 0); E4>W-scramble direction uncertain (CI includes 0)) | E3>W-freq: not supported (Holm p 0.20); E3>W-alg: not supported (Holm p 0.70); E3>W-role: not supported (Holm p 0.20); E4>W-scramble: not supported (Holm p 0.70) — preregistered §5 criterion; at N = 3 even complete separation gives Holm p 0.20, so these tests could not reach α. Post-hoc rule of deviation 1 (applied at this N by deviation 7): all read "cannot tell at this N" · at N=3 — not yet N=10 |
| H3 | W-freq: argmax agreement ≥ 0.99, KL within the E2–E4 mean range, HS below each true mean; the falsifier tests only the upper KL bound | W-freq: agreement 0.999948, KL 0.003 (true 2.12e-04–0.060), HS 0.070 (true 0.894–0.943); HS − E2 -0.824 [-0.840, -0.801], E3 -0.859 [-0.880, -0.835], E4 -0.873 [-0.904, -0.841] | yes | supported · at N=3 — not yet N=10 |
| H4 | E3 and E4 beat independent retrains on HS (vs. distilled students: open question, no direction) | E3 0.929, E4 0.943; 9 retrains mean 0.119 (max 0.329); 3 students mean 0.233 (max 0.282); vs students, two-sided: E3 not significant (Holm p 0.20; smallest attainable p 0.10; every agent run above every student; post-hoc rule: cannot tell at this N), E4 not significant (Holm p 0.20; smallest attainable p 0.10; every agent run above every student; post-hoc rule: cannot tell at this N) | yes | E3: supported; E4: supported · at N=3 — not yet N=10 |
| H4b | planted model: HS = 1 and KL = 0 at step 0, then HS strictly falls and KL strictly rises | HS 1.000 → 0.998 → 0.957 → 0.888 (step 0 to 12 decimal places: 0.999999966590); KL 0.000 → 0.371 → 0.040 → 4.25e-04 | partly (step-zero HS differs from exact identity; KL not strictly rising) | not supported · deterministic |
| H5 | agent ≤ reference compiler on every explanation; the gap shrinks with simulator capability | T0 (preregistered): agent − compiler E2 -0.001, E3 +0.002, E4 -0.009, W-freq -0.024, none of the four explanations beyond the bootstrap CI; seed targets T1, T2, T-new (extension, post hoc): agent above compiler in six of eleven pairs by sign, four of eleven target–explanation pairs on three targets beyond the bootstrap CI (T1 E2, T2 E3, T2 E4, T-new E4; largest +0.179 (T2 E3); margins under 0.01: T1 E2 +0.007, T-new E4 +0.001); T-paper (memorisation-flagged, not counted): E3 +0.073 beyond the CI, E4 -0.046, W-freq -0.004; 5 local runs, 0 above chance | partly (seed targets: agent above compiler beyond its CI; capability trend not testable) | not evaluable (local simulators stopped at chance, deviation 5) · 5 local runs, qwen3.5-4b: 0/4 above chance, qwen3.5-9b: 0/1 above chance |
| H6 | the local simulators rank E2, E3, E4, W-freq the same way | 5 local runs, 0 above uniform-guess accuracy. The three-model ranking matrix is incomplete | not testable | not evaluable (local simulators stopped at chance, deviation 5) · 5 local runs, qwen3.5-4b: 0/4 above chance, qwen3.5-9b: 0/1 above chance |
| H7 | a T0 replacement fits T0 better than each tested comparison target (HS) | E3: HS 0.939 vs best other 0.274 (T2); E3: HS 0.932 vs best other 0.240 (T2); E3: HS 0.915 vs best other 0.290 (T2); E4: HS 0.912 vs best other 0.226 (T2); E4: HS 0.953 vs best other 0.227 (T2); E4: HS 0.965 vs best other 0.258 (T2) | yes | supported · 6 E3/E4 replacements (at N=3 — not yet N=10) |
| H8 | HS correlates positively with decreasing restricted loss across T0 checkpoints (descriptive) | Historical round 2: one selected replacement, 41 checkpoints, ρ 0.856. Retrospective full-checkpoint analysis: Spearman ρ(HS, −log restricted loss) per replacement: median 0.774, min 0.751 (6 E3/E4 replacements × 401 checkpoints); negative controls (post hoc), ρ per replacement: E0 -0.83, -0.45, +0.14; W-freq -0.40, -0.24, -0.38; E1 -0.58, -0.58, -0.57; reference networks (post hoc, audit 4): final T0 itself +0.59, Fourier-restricted T0 +0.99, compiler E3 +0.88, a retrain -0.53; during circuit formation (steps ≤ 14,900) every network with T0's frequencies has ρ ≥ 0.996 | yes | supported · 6 E3/E4 replacements × 401 checkpoints |
<!-- END predictions -->

Replications on the seed-sensitivity targets (preregistration §5: H1–H3 re-tested per target with the preregistered
tests, which earlier versions only checked by direction; deviation 8):

<!-- BEGIN replications -->
| Target | Mean HS by true level | H1 increasing HS (p, ρ) | H1 decreasing KL (p, ρ) | H2 E3 − W-freq (Δ HS, p) |
|----------|-------------------------|--------------------|--------------------|--------------------|
| T0 | E2 0.894, E3 0.929, E4 0.943 | 0.011, +0.79 (supported) | 0.999, -0.90 | +0.859, 0.050 |
| T1 | E2 0.957, E3 0.936, E4 0.960 | 0.500, +0.05 | 0.995, -0.79 | +0.885, 0.050 |
| T2 | E2 0.900, E3 0.962, E4 0.951 | 0.500, +0.05 | 1.000, -0.95 | +0.864, 0.050 |
| T-new | E3 0.910, E4 0.984 | 0.050, +0.88 | 0.050, +0.88 | +0.816, 0.050 |
| T-paper | E1 0.590, E3 0.940, E4 0.937 | 0.061, +0.63 | 0.666, -0.11 | +0.823, 0.050 |

H1 uses the available levels. T0 is restricted to E2–E4 here for a post-hoc comparison. A target missing E1 cannot test the step from naming the algorithm to naming its frequencies. Unmarked H1 cells miss the registered criterion. H2 gives the raw one-sided Mann–Whitney p for E3 versus W-freq. With three builds per arm its smallest possible untied p is 0.05, and the protocol requires p strictly below 0.05. A two-level H1 trend with three builds per level has the same limit. The post-hoc rule calls this insufficient resolution. With one build per arm §6 already prescribes “cannot tell”. The main T0 verdict adjusts all four contrasts using Holm. T-paper is contamination-flagged.

| Target | H3 wrong-frequency agreement, KL, HS | H3 interval and upper-bound readings |
|----------|------------------------------------|-------------------------------------------|
| T0 | agreement 0.999948, KL 0.003 (true 2.12e-04–0.060), HS 0.070 | interval passes, upper-bound reading passes |
| T1 | agreement 0.854, KL 0.537 (true 0.001–0.498), HS 0.051 | interval fails, upper-bound reading fails. agreement below 0.99 (also E3, E4). KL above observed maximum. |
| T2 | agreement 0.999, KL 0.006 (true 3.41e-05–0.049), HS 0.098 | interval passes, upper-bound reading passes |
| T-new | agreement 0.907, KL 0.432 (true 0.012–0.328), HS 0.094 | interval fails, upper-bound reading fails (E2 missing; full comparison unavailable). agreement below 0.99 (also E3). KL above observed maximum. |
| T-paper | agreement 0.998, KL 0.007 (true 0.141–0.413), HS 0.117 | interval fails, upper-bound reading passes (E2 missing; full comparison unavailable). KL below observed minimum. |

When both a true condition and the wrong-frequency condition miss the agreement threshold, that failure alone does not identify the wrong frequencies as its cause.
<!-- END replications -->

**Reading.** On T0 the registered HS trend passed and the decreasing-KL trend failed. E0 exceeded E1 on HS (<!-- v:e0-vs-e1 -->E0 0.130 vs E1 0.046<!-- /v -->). All four H2 comparisons missed the Holm criterion. For E3 versus W-alg and E4 versus W-scramble the mean-difference intervals span zero, leaving their directions uncertain. H3 met both KL readings on T0. H4 passed against retrains and H7 passed against the fixed wrong-target panel. H4b failed the joint monotonicity check. The stopped simulator grid leaves H5’s capability prediction and H6 unresolved. In H5’s separate T0 comparison the compiler score never fell below every agent replicate. On the additional seed targets this happened in <!-- v:h5-seed -->four of eleven target–explanation pairs on three targets<!-- /v --> (§4.5). H8 met its descriptive correlation criterion on a single training trajectory. On T-paper, wrong-frequency KL falls below the measured E3–E4 interval. It satisfies the separately worded upper-bound check on those levels. E2 is absent, leaving the full replication unresolved.

### 4.8 Independent reconstruction and treatment fidelity

<!-- BEGIN december -->
**What survived independent review.** On T0, the trend in hidden-state similarity (HS) across E1–E4 met the registered criterion (one-sided p = 9.47e-05). The decreasing output-divergence trend failed (KL p = 0.931). The group given no explanation (E0) scored higher than the group given the algorithm alone (E1). H1 therefore has mixed results. E2 disclosed both frequencies and target loss. [Decisions and sensitivity](https://github.com/BurnyCoder/verifiable-mechanistic-interpretability-by-grading-explanations-using-simulations/blob/main/reports/reviews/statistics-2026-12-18.md)

The original W-alg text had 2,224 characters versus 3,712 for E3. It mixed two formulas. At least 66 of 96 reported Haiku sessions compared candidate settings, including all primary T0 E2 and E3 sessions. A strict prohibition on tuning would leave those cells empty. These measurements describe reconstruction with task feedback. [Transcript and specification evidence](https://github.com/BurnyCoder/verifiable-mechanistic-interpretability-by-grading-explanations-using-simulations/blob/main/reports/reviews/integrity-2026-12-18.md)

An independent replay of 193 historical comparisons found a maximum absolute HS discrepancy of 1.08e-10. For the E3 and E4 builds and negative controls, the replay covered 6,015 H8 comparisons and reproduced the rank correlations. [Regrading from weights](https://github.com/BurnyCoder/verifiable-mechanistic-interpretability-by-grading-explanations-using-simulations/blob/main/reports/reviews/numerics-2026-12-18.md)

Grouping both orders of each operand pair in one alignment fold moved individual T0 HS scores by at most 0.0277 across 27 main and control builds. The grouped HS trend had J = 51 and p = 9.47e-05. E0 still exceeded E1 (0.124 versus 0.023). The smallest adjusted H2 p was 0.2. For E3 and E4 the largest adjusted p against retrains was 0.009091 and the smallest against probability students was 0.2. These post-hoc checks change the alignment folds only. Agents could still use all task labels. [Grouped comparisons](https://github.com/BurnyCoder/verifiable-mechanistic-interpretability-by-grading-explanations-using-simulations/blob/main/results/december/grouped.json)

Using the rounded inputs shown to agents in the E3 and E4 compiler controls changed HS by at most 0.00393 and KL by at most 1.41e-05 nats. [Precision sensitivity](https://github.com/BurnyCoder/verifiable-mechanistic-interpretability-by-grading-explanations-using-simulations/blob/main/reports/reviews/compiler-precision-2026-12-18.md)

The first 100 updates matched all archived weights and curves for 22/22 published and 2/2 local runs. Changing the number of models trained together altered both controlled weight trajectories at a fixed batch of 3,830 examples per model. The stricter attribution rule failed because a same-width control differed in recorded losses. Over 40,000 updates, 2/2 local repeats matched every saved parameter, curve and Adam moment. The published group was replayed only through update 100. [Training reproducibility](https://github.com/BurnyCoder/verifiable-mechanistic-interpretability-by-grading-explanations-using-simulations/blob/main/reports/reviews/training-2026-12-18.md)
<!-- END december -->

The [source comparison](https://github.com/BurnyCoder/verifiable-mechanistic-interpretability-by-grading-explanations-using-simulations/blob/main/reports/reviews/algorithm-sources-2026-12-18.md) distinguishes a paper transcription from a numerical reconstruction. The printed signs of the attention coefficients for T-paper disagree with the saved attention patterns. The residual fraction in the source is close to a squared relative norm. Some historical explanations report amplitudes without the basis normalization, and the compiler drops a remainder when allocating the paper's neuron counts. We retain those inputs as delivered. The [integrity review](https://github.com/BurnyCoder/verifiable-mechanistic-interpretability-by-grading-explanations-using-simulations/blob/main/reports/reviews/integrity-2026-12-18.md) reports each discrepancy, including the unequal fields in the formatting comparisons.

![Replaying the two local models reproduced both training curves exactly. The public T0 run achieved the same final accuracy with a different set of dominant frequencies. The middle panels expand the first updates using a nonlinear time axis.](../figures/training-replay.png)

### 4.9 Matched Clock and Pizza prompts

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

An independent antisymmetry and prompt-construct audit (2026-12-22) explains this soundness drop quantitatively. All three trained targets are permutation-symmetric in (a, b) (antisymmetric variance ≤ 2.0e-05 at every site, realizing Clock symmetrically via even content-driven attention products and nonzero effective MLP biases), so linear soundness obeys R²_sound(M → M̂) ≤ 1 − f_antisym(M̂) (satisfied on all 711 site scores). Because no permutation-symmetric 1-layer attention head can emit odd operand differences v(a) − v(b), the matched Clock prompt's cue to put "sums and differences into separate channels" mathematically required breaking positional symmetry: 118 of 120 Clock builds set W_pos[0] ≠ W_pos[1] (vs. 0 of 117 valid Pizza builds), injecting ~50% antisymmetry at resid_mid and ~48.5% at mlp_post (Pearson r = 0.9896 with mlp_post soundness). In the 2 symmetric Clock builds (pair155, pair189), mlp_post soundness rose to 0.969 and HS reached 0.889 (remaining resid_mid loss came from explicit 2ω_k embedding harmonics). Separately, the paired deterministic compiler controls share bitwise-identical pre-readout weights (W_E through b_in; max |Δ| = 0.0e+00, uniform attention and zero-bias Pizza MLP features) across Clock and Pizza arms on every target; forcing ridge regression to match Clock logits inflates ‖W_out‖_F by 48.7×–397.3× while leaving q < 0.4. [Deep independent audit (2026-12-22)](https://github.com/BurnyCoder/verifiable-mechanistic-interpretability-by-grading-explanations-using-simulations/blob/main/reports/reviews/deep-independent-audit-2026-12-22.md) · [Antisymmetry audit](https://github.com/BurnyCoder/verifiable-mechanistic-interpretability-by-grading-explanations-using-simulations/blob/main/reports/reviews/independent-audit-2026-12-22.md) · [Measurements](https://github.com/BurnyCoder/verifiable-mechanistic-interpretability-by-grading-explanations-using-simulations/blob/main/results/paired/antisymmetry_audit.json)

![Clock minus Pizza HS by cycle and mean with 95% paired bootstrap intervals. Diamonds show the first cycle.](../figures/paired-differences.png)
<!-- END paired -->

## 5 Discussion

**What the score measures.** Higher HS indicates better bidirectional prediction of the three measured states. Frequency-matched explanations often yield high HS on T0. A shared frequency set, the contents and lengths of the prompts and the simulator's implementation can all affect this comparison. E3 versus W-alg and E4 versus W-scramble had mean-difference intervals spanning zero. For the per-neuron case the alignment class is a
likely cause: at `mlp_post` a linear regression may recombine neurons freely, while the MLP's own symmetry allows only
permutation and positive scaling, and the metric restricted to that group (matched-neuron correlation) does separate
W-scramble from E4. The non-separation is not a property of HS alone: the compiler's build of the scrambled
table scores <!-- v:a5-scr-t0 -->0.09<!-- /v --> below its E4 build on T0, mostly at the final residual stream, while on the other targets the gap is
<!-- v:a5-scr-other -->within ±0.007 on T1, T-new, T-paper; on T2 the scrambled build scores 0.05 higher<!-- /v --> (post hoc, audit 5) — whether HS registers a scrambled table depends on how the build
turns it into a read-out. *A weights-only comparison (post hoc reading of a preregistered secondary metric).* The
cosine between the target's and the replacement's embedding Fourier spectra, which needs no forward pass, orders the
T0 builds almost as HS does: E2–E4 <!-- v:a6-spec-true -->0.89–0.92<!-- /v -->, W-alg and W-scramble <!-- v:a6-spec-near -->0.92–0.94<!-- /v -->, W-freq
<!-- v:a6-spec-wfreq -->0.02<!-- /v -->, E1 <!-- v:a6-spec-e1 -->0.05<!-- /v -->. At this level HS adds discrimination mainly where an explanation
misplaces frequencies across components (W-role: spectrum cosine <!-- v:a6-spec-wrole -->0.53, HS 0.20<!-- /v -->), which is what a
forward-pass metric might capture. The historical W-alg description switches from fitted attention to equal weighting and introduces a midpoint construction. It also retains conflicting information about the output and conflates the ReLU with an absolute value. A single ReLU clips negative values. A sum of opposite ReLUs gives the absolute value. Paired rectification and angle doubling can generate a factor
|cos(w_k(a − b)/2)| on the logits. *Clock or Pizza, measured (post hoc).* Zhong et al.'s distance irrelevance q (typically 0.4–1 for
Clock, 0–0.4 for Pizza, §4.1.2) puts every target on the Clock side (<!-- v:cp-targets -->0.59–0.81<!-- /v -->; T0 <!-- v:cp-t0 -->0.75<!-- /v -->; T2's 0.59 is just under
0.6, the distance-irrelevance label to which Zhong et al. fit the phase-transition lines of their Fig. 7, drawn against
attention rate (and, in its bottom panel, width), with a second fit to the label gradient symmetricity > 0.98, which T2 is far below) and the
compiler W-alg build on the Pizza side (<!-- v:cp-walg -->0.003<!-- /v -->). This supports a descriptive mismatch consistent with the
original design (reading rule taken from Zhong et al.'s §4.1.2 ranges, [src/vmi/analysis/clock_pizza.py](https://github.com/BurnyCoder/verifiable-mechanistic-interpretability-by-grading-explanations-using-simulations/blob/main/src/vmi/analysis/clock_pizza.py); the code
and its first results were committed together, so git cannot show which came first). But the replacements built
from the *true* explanations are mostly Pizza-like as well: the compiler's E1–E4 builds give
<!-- v:cp-comp -->0.18–0.30<!-- /v -->, the agents' E1–E3 replacements <!-- v:cp-e13 -->0.13–0.18<!-- /v --> and E4
<!-- v:cp-e4 -->0.41<!-- /v --> on average (two of its three builds just on the Clock side). HS nonetheless rates the E2–E4 replacements <!-- v:hs-e24 -->0.89–0.94<!-- /v --> against a target with Clock-typical q. Thus
the E1–E3 builds differ from T0 on this output diagnostic despite high E2–E3 HS. The E3 > W-alg comparison
(H2) compares two Pizza-like builds, and Clock-side builds do exist among the agents' (post hoc, audit 9;
<!-- v:a9-cp-clock-builds -->two of three E4 builds, q 0.46, and all three W-scramble builds, q 0.50–0.66<!-- /v -->) but score HS
<!-- v:a9-cp-clock-hs -->0.91–0.95<!-- /v -->, within the range of the Pizza-side builds that carry T0's frequencies
(<!-- v:a9-cp-pizza-hs -->0.89–0.97<!-- /v -->). Descriptively, at this N, being on T0's side of the Clock/Pizza
divide does not raise HS (side and explanation are confounded, and there are five Clock-side builds). The gradient-symmetricity column needs care: our hand-built replacements compute their
near-constant attention from their embeddings, so the full gradient points off the data manifold and is strongly
negative; with the attention pattern held fixed it agrees with q.

<!-- BEGIN clock-pizza-T0 -->
| Network | distance irrelevance q (Clock-typical 0.4–1, Pizza-typical 0–0.4) | gradient symmetricity | same, attention held fixed (variant) | task accuracy |
|---|---|---|---|---|
| target T0 | 0.75 | +0.47 | +0.75 | 1.0000 |
| target T1 | 0.81 | +0.20 | +0.58 | 1.0000 |
| target T2 | 0.59 | +0.57 | +0.81 | 1.0000 |
| target T-new | 0.73 | +0.50 | +0.79 | 1.0000 |
| target T-paper | 0.74 | +0.30 | +0.64 | 1.0000 |
| T0 E0, reference compiler | 0.22 | -0.92 | +1.00 | 1.0000 |
| T0 E0, agent (n = 3) | 0.71 (0.28 to 0.93) | 0.32 (-0.05 to 1.00) | 0.32 (-0.05 to 1.00) | 1.0000 |
| T0 E1, reference compiler | 0.22 | -0.92 | +1.00 | 1.0000 |
| T0 E1, agent (n = 3) | 0.18 (0.17 to 0.20) | -0.20 (-0.81 to 1.00) | 1.00 (1.00 to 1.00) | 1.0000 |
| T0 E2, reference compiler | 0.20 | -0.88 | +1.00 | 1.0000 |
| T0 E2, agent (n = 3) | 0.13 (0.00 to 0.20) | -0.80 (-0.92 to -0.64) | 1.00 (1.00 to 1.00) | 1.0000 |
| T0 E3, reference compiler | 0.18 | -0.92 | +0.99 | 1.0000 |
| T0 E3, agent (n = 3) | 0.13 (0.05 to 0.18) | -0.49 (-0.89 to -0.10) | 1.00 (1.00 to 1.00) | 0.9995 |
| T0 E4, reference compiler | 0.30 | -0.98 | +0.81 | 0.9998 |
| T0 E4, agent (n = 3) | 0.41 (0.32 to 0.46) | -0.58 (-0.88 to -0.42) | 0.94 (0.83 to 1.00) | 0.9860 |
| T0 W-freq, reference compiler | 0.10 | -0.92 | +0.99 | 1.0000 |
| T0 W-freq, agent (n = 3) | 0.29 (0.12 to 0.44) | -0.36 (-0.84 to -0.11) | 1.00 (1.00 to 1.00) | 0.9999 |
| T0 W-alg, reference compiler | 0.00 | -0.87 | +1.00 | 1.0000 |
| T0 W-alg, agent (n = 3) | 0.00 (0.00 to 0.00) | -0.81 (-0.89 to -0.67) | 1.00 (1.00 to 1.00) | 1.0000 |
| T0 W-role, reference compiler | 0.87 | -0.98 | -0.18 | 0.0065 |
| T0 W-role, agent (n = 3) | 0.27 (0.15 to 0.45) | -0.61 (-0.85 to -0.42) | 1.00 (1.00 to 1.00) | 0.9998 |
| T0 W-scramble, reference compiler | 0.61 | -0.97 | +0.82 | 1.0000 |
| T0 W-scramble, agent (n = 3) | 0.57 (0.50 to 0.66) | -0.38 (-0.77 to 0.04) | 0.95 (0.86 to 1.00) | 0.9977 |

*Zhong et al. (2023): distance irrelevance q (Def. 4.2) compares the spread of the correct-answer logit within one difference a − b with its spread over all inputs (§4.1.2: 0–0.4 typical of Pizza, 0.4–1 of Clock; hybrid algorithms are also possible, §4.2). When the two diagnostics disagree, the authors give distance irrelevance more weight for identifying Pizza (§4.1.3). Gradient symmetricity (Def. 4.1) is the mean cosine of the logit's gradients with respect to the input embeddings of a and b (their Pizza Model A: 0.994). Their Fig. 7 draws phase-transition lines against attention rate (and, in the bottom panel, width), fitted by logistic regression to two labels per run: gradient symmetricity > 98 % and q < 0.6; T2 (0.59; gradient symmetricity +0.57) is Clock-typical by §4.1.2 but just under the q < 0.6 label, and far below the gradient-symmetricity label, so not Pizza-like by both of Fig. 7's labels either. The variant holds the attention pattern fixed: the hand-built replacements compute near-constant attention from their embeddings, and the full gradient then points off the data manifold. A build that answers almost nothing correctly (compiler W-role) has no meaningful q. Post hoc (audit 3, caption corrected in audits 5 and 6); `src/vmi/analysis/clock_pizza.py`, `results/controls/clock_pizza.json`.*
<!-- END clock-pizza-T0 -->

A complete grader needs a second, neuron-level or causal metric; the matched-neuron
correlation is a candidate for the per-neuron blind spot only (it separates W-scramble from E4 but not W-alg from E3;
descriptive, post hoc). The secondary stitching test (map $\hat{M}$'s residual state after attention linearly into $M$'s,
fitted on training folds, then run $M$'s MLP and unembedding and take the KL to $M$ on held-out inputs; `stitching_kl` in
[results/runs/](https://github.com/BurnyCoder/verifiable-mechanistic-interpretability-by-grading-explanations-using-simulations/tree/main/results/runs)) showed limited discrimination in these builds. Several means coincide at the displayed precision. Equal predictor spans do not guarantee equal stitching KL. A [ridge penalty](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Ridge.html) can change fitted predictions after an invertible rescaling of one column. The [counterexample](https://github.com/BurnyCoder/verifiable-mechanistic-interpretability-by-grading-explanations-using-simulations/blob/main/scripts/december/numeric_metrics.py) keeps the span fixed. Here the wrong-role builds retained low stitching KL despite low HS (post hoc).

<!-- BEGIN stitching-T0 -->
| Explanation | HS (agent) | stitching KL (agent) | HS (compiler) | stitching KL (compiler) |
|---|---|---|---|---|
| E0 | 0.130 ± 0.109 | 11.4848 ± 1.8938 | 0.051 | 12.1970 |
| E1 | 0.046 ± 0.002 | 13.6609 ± 0.0039 | 0.051 | 12.1970 |
| E2 | 0.894 ± 0.005 | 1.4185 ± 2.46e-15 | 0.895 | 1.4185 |
| E3 | 0.929 ± 0.012 | 0.4872 ± 0.8063 | 0.927 | 0.0219 |
| E4 | 0.943 ± 0.028 | 0.9522 ± 0.8061 | 0.952 | 0.0219 |
| W-freq | 0.070 ± 0.021 | 12.1344 ± 0.1036 | 0.095 | 12.1164 |
| W-alg | 0.909 ± 0.027 | 1.4185 ± 2.68e-08 | 0.921 | 1.4185 |
| W-role | 0.204 ± 0.060 | 1.4860 ± 1.08e-04 | 0.500 | 0.0219 |
| W-scramble | 0.936 ± 0.018 | 0.9526 ± 0.8061 | 0.859 | 0.0219 |
<!-- END stitching-T0 -->

**Why output KL fails.** A grokked model's outputs are nearly one-hot, so output KL mostly measures the replacement's
logit scale and its few wrong answers. The secondary temperature-calibrated KL shows this directly: rescaling each
replacement's logits by the one temperature that minimises its KL lowers KL by about one to three orders of
magnitude for most explanations (W-role by less than one), but barely for E4 and W-scramble, whose runs include wrong
answers (table below; post hoc reading of a preregistered secondary metric). Many different mechanisms reach the same near-zero KL — the training recipe alone
does — while a faithful replacement with a slightly wrong logit scale gets a larger one. The failure belongs to comparing
probabilities, not to comparing outputs: T0's centred logits carry its key frequencies, and a logit-level comparison with
one fitted scale separates the explanations much as HS does (§4.2, post hoc). On this task, therefore, the evidence that
a hidden-state metric is needed is the failure of output KL, not a failure of every output comparison; whether HS adds
information beyond the logits is answered only partly here (one logit-matched student, §4.2) and needs targets whose logits do not expose the mechanism (deeper networks, or tasks whose
read-out is not a direct function of the internal features).

<!-- BEGIN kl-calibration-T0 -->
| Explanation | N | task accuracy | KL_out ↓ | KL after temperature calibration ↓ | KL / calibrated KL (median over runs) |
|---|---|---|---|---|---|
| E0 | 3 | 1.000 ± 0.000 | 0.005 ± 0.004 | 3.53e-05 ± 3.61e-05 | 53.2 |
| E1 | 3 | 1.000 ± 0.000 | 0.097 ± 0.152 | 1.33e-05 ± 1.55e-06 | 1.37e+03 |
| E2 | 3 | 1.000 ± 0.000 | 2.12e-04 ± 1.78e-04 | 1.39e-05 ± 6.46e-06 | 16.6 |
| E3 | 3 | 0.999530 ± 4.70e-04 | 0.010 ± 0.012 | 0.001 ± 9.15e-04 | 16 |
| E4 | 3 | 0.986 ± 0.012 | 0.060 ± 0.045 | 0.052 ± 0.045 | 1.1 |
| W-freq | 3 | 0.999948 ± 9.04e-05 | 0.003 ± 0.002 | 1.30e-04 ± 1.53e-04 | 24.3 |
| W-alg | 3 | 1.000 ± 0.000 | 0.024 ± 0.017 | 1.83e-05 ± 6.05e-07 | 829 |
| W-role | 3 | 0.999843 ± 2.71e-04 | 9.80e-04 ± 7.60e-04 | 2.62e-04 ± 4.22e-04 | 8.32 |
| W-scramble | 3 | 0.998 ± 0.004 | 0.006 ± 0.008 | 0.005 ± 0.008 | 2.42 |
<!-- END kl-calibration-T0 -->

**The agent versus the compiler.** On T0, Haiku's replacements reach HS close to the reference compiler's for E2–E4,
but agreement cannot locate the limiting factor. The compiler has structured numerical inputs, uses its own defaults and fits the readout over the full grid. Agents see rounded text and sometimes a CSV. The agent can exceed this reference on seed targets (Section 4.5) and repair
explanations. The W-role explanation is internally inconsistent — the compiler's build answers almost nothing
correctly (accuracy <!-- v:wrole-comp-acc -->0.007<!-- /v -->) — yet every agent build from it is a working adder (accuracy <!-- v:wrole-agent-acc -->0.999530–1.000<!-- /v -->), and agents
tune constants against task accuracy (Section 3.3, Appendix D). A score therefore measures the explanation
together with what the agent does with it. The self-test ablation cannot separate the two, because the agents
measured accuracy with their own code when the script was gone (Section 4.5), and no variant of this task can hide the
labels. The agent-free compiler is the reference without feedback: on T0 the agent's HS stays within the compiler's
level for E2–E4, so there the repair did not move HS beyond the bootstrap CI, while on T2's E3 it lifted HS by
<!-- v:h5-max -->+0.179 (T2 E3)<!-- /v -->. With the local Qwen models (4B and 9B parameters, 4-bit weights,
our bash-only harness, 60 steps) the method did not work at all: they never built a working replacement, even from
the per-neuron table. Model size, quantisation and harness are confounded here, and the capability threshold between
them and Haiku is not located.

## 6 Limitations

- **Sample size.** Three runs per main condition. H1's HS trend, H4 against retrains and the pooled H7 comparison pass their respective registered tests. H3 meets the descriptive thresholds and H8 has positive correlations. H2's 3-vs-3 comparisons cannot reach significance after Holm, so H2 is not supported by its preregistered
  criterion at this N ("cannot tell at this N" under the post-hoc rule of deviation 1). Round 3 (N = 10) is postponed
  (deviation 6).
- **One task, one architecture.** All targets are one-layer modular-addition transformers. Whether HS stays informative
  for deeper networks, where linear maps across layers are less constrained, is untested.
- **One simulator family in the main arm, with possible prior exposure.** The published checkpoint’s frequencies appeared in <!-- v:e1-mem -->five of six<!-- /v --> E1 and <!-- v:e0-mem -->one of three<!-- /v --> E0 build scripts (§4.6). No sandbox instruction in these conditions named the frequencies or the paper. The architecture description matches the published model and E1 describes its algorithm. Only E0’s explanation gives the training outline. It specifies a 30% split, cross-entropy, AdamW and weight decay. It omits the learning rate, the decay coefficient and the number of training steps. The architecture, algorithm and supplied training details are potential cues. [E0 prompt](https://github.com/BurnyCoder/verifiable-mechanistic-interpretability-by-grading-explanations-using-simulations/blob/main/results/explanations/T0/E0/EXPLANATION.md) · [E1 prompt](https://github.com/BurnyCoder/verifiable-mechanistic-interpretability-by-grading-explanations-using-simulations/blob/main/results/explanations/T0/E1/EXPLANATION.md). The records do not distinguish prior familiarity from other ways of choosing frequencies. On T-paper, an underspecified explanation can therefore receive credit for choices the agent supplied. T0–T2 use different checkpoints, and T-new was trained after the protocol freeze (§3.1).
- **The agent repairs and tunes.** Agents adjust constants against task accuracy, and they turn a
  self-inconsistent explanation (W-role) into a working adder (Section 5); the static audit sees only the final build
  script and flags only gradient-descent and optimiser patterns, so it passed the <!-- v:a7-search -->7 of 96<!-- /v --> final scripts that
  themselves search over a constant (Section 3.3). The final scripts flagged this way occur in replications and ablations. The transcripts reveal additional searches in the primary conditions. Agents can use target information in their prompts and adapt to task labels. We found no evidence of direct target-weight access. Every reported Haiku run
  checks accuracy (<!-- v:any-label -->all 96<!-- /v --> reported runs, through `selftest.py` or their own code), so
  the self-test ablation did not remove this feedback; it also left one cue, the starter script's instruction to
  re-run `selftest.py`, which every no-self-test agent read (Section 4.5, audit 8). The agent-free compiler
  uses a constructed readout over all inputs without the agent's iterative self-test.
- **Multiplicity.** As preregistered, there is no correction across the eight hypotheses (Holm only within H2 and H4).
  Under a post-hoc Bonferroni correction over the eight (threshold 0.05/8): <!-- v:bonferroni -->H1's HS trend p = 9.47e-05 survives; H4 (E3, Holm-adjusted) p = 0.009 would not survive; H4 (E4, Holm-adjusted) p = 0.009 would not survive; H7 p = 0.016 would not survive<!-- /v -->.
  The reading depends on the correction (post hoc, audit 9): <!-- v:holm-all -->Holm over all 9 confirmatory p-values (each test's own p) keeps H1's HS trend (8.52e-04), H4 E3 (0.036), H4 E4 (0.036) and drops the others, H7 included (0.094)<!-- /v -->. H7's p is
  the smallest attainable with six replacements. H8 is descriptive (§5 of the preregistration).
- **Scripted explanations.** The explanations are rendered by our script, so they share its style and its errors; the
  compiler's non-monotonicity on T2 and T-paper (Appendix) shows that E3 as rendered can mislead a compiler build.
- **HS blind spots and scale.** HS did not separate the agents' builds of a scrambled per-neuron table or of the Pizza
  algorithm from the true builds (Section 5; a compiler build of the scrambled table loses HS on T0 only, so the first
  depends partly on the build); HS is not anchored at 0 for
  unrelated networks, and its soundness direction depends on the replacement's basis (whitened check in Appendix B).
  At `mlp_post` its linear alignment is wider than the MLP's symmetry group (permutation and positive scaling), against
  the preregistration's "no wider" rationale (deviation 10).
- **HS adds little over a weights-only check or a logit-level output check at this level.** The cosine between the
  target's and the replacement's embedding Fourier spectra, which needs no forward pass, orders the T0 builds almost as
  HS does (Section 5); HS adds discrimination over it mainly where an explanation misplaces frequencies across
  components (W-role). The outputs' centred logits, compared with one fitted scale (post hoc, §4.2), separate W-role
  too and order E2 < E3 < E4 like HS; output KL fails because it compares near-one-hot probabilities. The networks HS ranks
  high use T0's key frequencies and the working networks it ranks low use mostly or entirely other ones (Section 4.6),
  so on this task HS behaves largely as a correlate of frequency overlap. Specificity (H7) was tested only against networks with other key frequencies.
- **The true explanations are not complete about Clock versus Pizza.** By Zhong et al.'s distance irrelevance (post
  hoc) the replacements built from E1–E3 are Pizza-like while T0 has Clock-typical distance irrelevance (Section 5; E4's builds are split, and the
  Clock-side builds score no higher HS than the Pizza-side ones): our "true" explanations, as
  rendered, can yield replacements with different distance irrelevance from T0, so "true" means true at the level of frequencies and component roles. Even at
  that level T0's E2–E4 contain one inexact statement: they say every component uses frequency <!-- v:a5-weak-k -->2<!-- /v -->, which T0 has only in
  its neuron-to-logit map (no clustered neuron, below threshold in the embedding; §3.2), and like the other targets'
  explanations they omit embedding frequencies that are multiples of key frequencies (post hoc, audit 5).
- **Prompt-symmetry construct confound and shared compiler features in the December 2026 matched comparison.** The matched Clock prompts (`reports/paired/T*-clock.md`) suggested routing operand *"sums and differences into separate channels"* to build products via polarization, which is mathematically impossible in a 1-layer transformer without breaking positional symmetry ($W_{\text{pos}}[0] \neq W_{\text{pos}}[1]$). Because the trained targets are >99.998% permutation-symmetric ($f_{\text{antisym}} \le 2.0\times 10^{-5}$), obeying that cue capped linear soundness at $R^2_{\text{sound}} \le 1 - f_{\text{antisym}}$ in 118/120 Clock builds (vs. 0/117 Pizza builds), so the matched study tests a positional polarization-identity prompt rather than Nanda et al.'s permutation-symmetric Clock mechanism. Separately, the six paired deterministic compiler controls omit `"heads"` and therefore share bitwise-identical uniform-attention, zero-bias Pizza features (`W_E..b_in`, `max |Δ| = 0`), forcing large readout norms (`‖W_out‖_F` inflated 48.8×–397.3×) while remaining Pizza-like ($q < 0.4$). [Deep independent audit (2026-12-22)](https://github.com/BurnyCoder/verifiable-mechanistic-interpretability-by-grading-explanations-using-simulations/blob/main/reports/reviews/deep-independent-audit-2026-12-22.md).
- **Preregistered analyses not run** (deviation 8): redrawn W-freq and W-scramble explanations (3 seeds) and the
  T-paper retrain baselines; W-alg is not length-matched.
- **No capability axis.** The planned local-simulator ablation was stopped after <!-- v:n-local -->five<!-- /v --> runs at chance (deviation 5), so
  whether the agent–compiler gap shrinks with capability (H5) and whether simulators agree on rankings (H6) is untested.

## 7 Conclusion

The corrected prompts exposed a conflict between metrics. The Clock descriptions led to more accurate probability estimates, while the Pizza descriptions led to higher bidirectional alignment scores on average (§4.9). Choosing a reconstruction objective therefore affects which explanation is rewarded. The experiment identifies a prompt contrast in this setup. It cannot certify a unique implementation in the target.

On the main modular-addition target, a second agent built gradable replacements at a mean hosted API cost of <!-- v:mean-api-cents -->2.3 US cents<!-- /v --> per reported hosted run. HS rose as explanations supplied the target frequencies and further detail. The output-KL trend failed its registered criterion. An embedding-spectrum comparison recovered much of the frequency-level ordering, and the scaled logit comparison separated all observed E3 builds from the wrong-algorithm builds. The registered HS comparisons for that algorithm and the redrawn neuron table were inconclusive. For the neuron table, a one-to-one neuron comparison picked up a difference that the whole-layer score obscured. [Measured comparisons](https://github.com/BurnyCoder/verifiable-mechanistic-interpretability-by-grading-explanations-using-simulations/tree/main/results/runs) · [API ledger](https://github.com/BurnyCoder/verifiable-mechanistic-interpretability-by-grading-explanations-using-simulations/blob/main/results/claude/ledger.jsonl).

These results suggest grading the particular claim an explanation makes. A frequency claim, a claim about individual neurons and a claim about a causal computation require different evidence. One qualifying logit-matched student reproduced the logits more closely than the E3 builds and had lower HS. Whether internal measurements add information on tasks whose read-out hides the mechanism is still open, as is generalization beyond this fixed task. [Logit comparison](https://github.com/BurnyCoder/verifiable-mechanistic-interpretability-by-grading-explanations-using-simulations/blob/main/results/controls/logit_fvu_T0.json) · [Evidence limits](https://github.com/BurnyCoder/verifiable-mechanistic-interpretability-by-grading-explanations-using-simulations/blob/main/reports/reviews/scientific-audit-2026-11-26.md).

## Acknowledgements

We thank the participants of the mechanistic interpretability hackathon on automatically evaluating explanations held
in the [mechinterp.com](https://mechinterp.com/) community, where this project started.

## References

- Ahmed 2026. Can an LLM actually reason and program about neural network's weights or is it just memorization on steroids? Exploring "weight-space programming". [arXiv:2611.08070](https://arxiv.org/abs/2611.08070)
- Bansal, Nakkiran and Barak 2021. Revisiting model stitching to compare neural representations. NeurIPS. [arXiv:2106.07682](https://arxiv.org/abs/2106.07682)
- Bills et al. 2023. Language models can explain neurons in language models. [link](https://openaipublic.blob.core.windows.net/neuron-explainer/paper/index.html)
- Cammarata et al. 2021. Curve Circuits. Distill. [link](https://distill.pub/2020/circuits/curve-circuits/)
- Chan et al. 2022. Causal scrubbing: a method for rigorously testing interpretability hypotheses. Alignment Forum. [link](https://www.alignmentforum.org/posts/JvZhhzycHu2Yd57RN/causal-scrubbing-a-method-for-rigorously-testing-interpretability-hypotheses)
- Conmy et al. 2023. Towards automated circuit discovery for mechanistic interpretability. NeurIPS. [arXiv:2304.14997](https://arxiv.org/abs/2304.14997)
- Ding, Denain and Steinhardt 2021. Grounding representation similarity with statistical testing. NeurIPS. [arXiv:2108.01661](https://arxiv.org/abs/2108.01661)
- Gao 2026. Neural networks are not already clean. LessWrong. [link](https://www.lesswrong.com/posts/Dkh7pXKjoNWkkxQDz/neural-networks-are-not-already-clean)
- Geiger et al. 2025. Causal abstraction: a theoretical foundation for mechanistic interpretability. JMLR 26(83) (v1 2023, under another title). [arXiv:2301.04709](https://arxiv.org/abs/2301.04709)
- Gromov 2023. Grokking modular arithmetic. [arXiv:2301.02679](https://arxiv.org/abs/2301.02679)
- Gross 2026. Weight-space programming of policies and their verification via model checking. [arXiv:2611.11604](https://arxiv.org/abs/2611.11604)
- Gross et al. 2024. Compact proofs of model performance via mechanistic interpretability. [arXiv:2406.11779](https://arxiv.org/abs/2406.11779)
- Haklay et al. 2026. Pitfalls in evaluating interpretability agents. [arXiv:2603.20101](https://arxiv.org/abs/2603.20101)
- Heap et al. 2025. Automated interpretability metrics do not distinguish trained and random transformers (title of v2, 2026; v1, 2025: Sparse autoencoders can interpret randomly initialized transformers). [arXiv:2501.17727](https://arxiv.org/abs/2501.17727)
- Hesterberg 2015. What teachers should know about the bootstrap: resampling in the undergraduate statistics curriculum. The American Statistician 69:371–386. [arXiv:1411.5279](https://arxiv.org/abs/1411.5279)
- Hinton, Vinyals and Dean 2015. Distilling the knowledge in a neural network. NIPS Deep Learning Workshop. [arXiv:1503.02531](https://arxiv.org/abs/1503.02531)
- Holm 1979. A simple sequentially rejective multiple test procedure. Scandinavian Journal of Statistics 6:65–70. [JSTOR](https://www.jstor.org/stable/4615733)
- Hu et al. 2026. Exploring weight-space programming: capabilities, generalization, and limitations. [arXiv:2611.09382](https://arxiv.org/abs/2611.09382)
- Huang et al. 2023. Rigorously assessing natural language explanations of neurons. [arXiv:2309.10312](https://arxiv.org/abs/2309.10312)
- Jonckheere 1954. A distribution-free k-sample test against ordered alternatives. Biometrika 41:133–145. [doi:10.1093/biomet/41.1-2.133](https://doi.org/10.1093/biomet/41.1-2.133)
- Kendall and Babington Smith 1939. The problem of m rankings. Annals of Mathematical Statistics 10:275–287. [doi:10.1214/aoms/1177732186](https://doi.org/10.1214/aoms/1177732186)
- Kerby 2014. The simple difference formula: an approach to teaching nonparametric correlation. Comprehensive Psychology 3. [doi:10.2466/11.IT.3.1](https://doi.org/10.2466/11.IT.3.1)
- Klabunde et al. 2025. Similarity of neural network models: a survey of functional and representational measures. ACM Computing Surveys 57(9). [arXiv:2305.06329](https://arxiv.org/abs/2305.06329)
- Kornblith et al. 2019. Similarity of neural network representations revisited. ICML. [arXiv:1905.00414](https://arxiv.org/abs/1905.00414)
- Lehmann 2026. Compiling known rules into compact neural agents: weight-space programming on unseen games. [arXiv:2611.16981](https://arxiv.org/abs/2611.16981)
- Li et al. 2016. Convergent learning: do different neural networks learn the same representations? ICLR. [arXiv:1511.07543](https://arxiv.org/abs/1511.07543)
- Lindholz et al. 2026. Weight-space programming for medical imaging: do we still need training data? [arXiv:2611.12066](https://arxiv.org/abs/2611.12066)
- Lindner et al. 2023. Tracr: compiled transformers as a laboratory for interpretability. [arXiv:2301.05062](https://arxiv.org/abs/2301.05062)
- Mehta et al. 2026. Interpretable weight-space programming builds transparent transformers and brain encoding models. [arXiv:2611.18114](https://arxiv.org/abs/2611.18114)
- Nanda et al. 2023. Progress measures for grokking via mechanistic interpretability. ICLR. [arXiv:2301.05217](https://arxiv.org/abs/2301.05217)
- Paulo et al. 2024. Automatically interpreting millions of features in large language models. [arXiv:2410.13928](https://arxiv.org/abs/2410.13928)
- Poché et al. 2026. Limitations of automated simulatability: LLM simulators can bypass explanations. [arXiv:2609.08585](https://arxiv.org/abs/2609.08585)
- Sato, Shimada, Murasaki and Sano 2026. Physics2Weight: direct neural network architecture and weight generation from physical laws using large language models. [arXiv:2611.12954](https://arxiv.org/abs/2611.12954)
- Sutter et al. 2025. The non-linear representation dilemma: is causal abstraction enough for mechanistic interpretability? [arXiv:2507.08802](https://arxiv.org/abs/2507.08802)
- Takehi, Teoh, Zhang and Khattab 2026. Sparks of weight-space programming: LLMs can natively read & write neural network weights. Blog, 2026-11-02. [link](https://rikiyat.github.io/blog/weight-space-programming/)
- Terpstra 1952. The asymptotic normality and consistency of Kendall's test against trend, when ties are present in one ranking. [Indagationes Mathematicae 14:327–333](https://ir.cwi.nl/pub/18471), [doi:10.1016/S1385-7258(52)50043-X](https://doi.org/10.1016/S1385-7258(52)50043-X) (report version: Mathematisch Centrum SP 16/52/R, [CWI](https://ir.cwi.nl/pub/8258/))
- Yip et al. 2024. Modular addition without black-boxes: compressing explanations of MLPs that compute numerical integration. [arXiv:2412.03773](https://arxiv.org/abs/2412.03773)
- Zhong et al. 2023. The Clock and the Pizza: two stories in mechanistic explanation of neural networks. [arXiv:2306.17844](https://arxiv.org/abs/2306.17844)

## Appendix A — Reference compiler on every target

E0 states no algorithm, and the compiler then builds its default network for the Clock algorithm text (Pizza-like by
Zhong et al.'s distance irrelevance, §5) at fixed default frequencies, the same
network as for E1; the E0 and E1 rows are therefore identical and the E0 row is not a reading of the E0 text.

T0:

<!-- BEGIN compiler-T0 -->
| Explanation | chars | task accuracy | KL_out ↓ | HS ↑ | resid_mid | mlp_post | resid_post | matched neuron corr |
|---|---|---|---|---|---|---|---|---|
| E0 | 279 | 1.0000 | 1.64e-04 | 0.051 | 0.000 | 0.154 | 0.000 | 0.015 |
| E1 | 1556 | 1.0000 | 1.64e-04 | 0.051 | 0.000 | 0.154 | 0.000 | 0.015 |
| E2 | 1788 | 1.0000 | 1.30e-05 | 0.895 | 0.884 | 0.945 | 0.856 | 0.675 |
| E3 | 3712 | 1.0000 | 4.25e-04 | 0.927 | 0.913 | 0.973 | 0.895 | 0.715 |
| E4 | 51329 | 0.999843 | 0.010 | 0.952 | 0.913 | 0.992 | 0.951 | 0.962 |
| W-freq | 3724 | 1.0000 | 0.001 | 0.095 | 0.074 | 0.200 | 0.009 | 0.024 |
| W-alg | 2224 | 1.0000 | 0.040 | 0.921 | 0.884 | 0.973 | 0.906 | 0.715 |
| W-role | 3777 | 0.0065 | 4.727 | 0.500 | 0.913 | 0.000 | 0.587 | 0.000 |
| W-scramble | 51590 | 1.0000 | 2.02e-05 | 0.859 | 0.913 | 0.972 | 0.691 | 0.670 |
<!-- END compiler-T0 -->

T1:

<!-- BEGIN compiler-T1 -->
| Explanation | chars | task accuracy | KL_out ↓ | HS ↑ | resid_mid | mlp_post | resid_post | matched neuron corr |
|---|---|---|---|---|---|---|---|---|
| E0 | 279 | 1.0000 | 1.17e-04 | 0.059 | 0.009 | 0.169 | 0.000 | 0.054 |
| E1 | 1556 | 1.0000 | 1.17e-04 | 0.059 | 0.009 | 0.169 | 0.000 | 0.054 |
| E2 | 1782 | 1.0000 | 6.18e-06 | 0.950 | 0.939 | 0.976 | 0.935 | 0.834 |
| E3 | 3536 | 1.0000 | 1.25e-06 | 0.984 | 0.987 | 0.976 | 0.989 | 0.749 |
| E4 | 49805 | 1.0000 | 2.19e-07 | 0.992 | 0.987 | 0.997 | 0.993 | 0.958 |
| W-freq | 3536 | 1.0000 | 0.025 | 0.069 | 0.005 | 0.203 | 0.000 | 0.059 |
| W-alg | 2152 | 1.0000 | 0.061 | 0.936 | 0.939 | 0.976 | 0.893 | 0.749 |
| W-role | 3585 | 0.0131 | 4.727 | 0.571 | 0.987 | 0.000 | 0.725 | 0.000 |
| W-scramble | 50456 | 1.0000 | 2.51e-07 | 0.992 | 0.987 | 0.996 | 0.993 | 0.782 |
<!-- END compiler-T1 -->

T2:

<!-- BEGIN compiler-T2 -->
| Explanation | chars | task accuracy | KL_out ↓ | HS ↑ | resid_mid | mlp_post | resid_post | matched neuron corr |
|---|---|---|---|---|---|---|---|---|
| E0 | 279 | 1.0000 | 5.33e-04 | 0.304 | 0.290 | 0.396 | 0.228 | 0.173 |
| E1 | 1556 | 1.0000 | 5.33e-04 | 0.304 | 0.290 | 0.396 | 0.228 | 0.173 |
| E2 | 1794 | 1.0000 | 1.62e-05 | 0.833 | 0.959 | 0.978 | 0.563 | 0.869 |
| E3 | 3826 | 1.0000 | 4.57e-06 | 0.783 | 0.986 | 0.977 | 0.387 | 0.830 |
| E4 | 51812 | 1.0000 | 6.98e-05 | 0.910 | 0.986 | 0.988 | 0.757 | 0.965 |
| W-freq | 3808 | 1.0000 | 1.52e-04 | 0.158 | 0.173 | 0.272 | 0.028 | 0.054 |
| W-alg | 2270 | 1.0000 | 0.009 | 0.948 | 0.959 | 0.977 | 0.909 | 0.830 |
| W-role | 3887 | 0.0063 | 4.727 | 0.541 | 0.986 | 0.000 | 0.638 | 0.000 |
| W-scramble | 52289 | 1.0000 | 2.83e-05 | 0.963 | 0.986 | 0.987 | 0.916 | 0.820 |
<!-- END compiler-T2 -->

T-new:

<!-- BEGIN compiler-T-new -->
| Explanation | chars | task accuracy | KL_out ↓ | HS ↑ | resid_mid | mlp_post | resid_post | matched neuron corr |
|---|---|---|---|---|---|---|---|---|
| E0 | 279 | 1.0000 | 1.60e-04 | 0.032 | 0.000 | 0.096 | 0.000 | 0.010 |
| E1 | 1556 | 1.0000 | 1.60e-04 | 0.032 | 0.000 | 0.096 | 0.000 | 0.010 |
| E2 | 1786 | 1.0000 | 7.69e-06 | 0.955 | 0.953 | 0.980 | 0.930 | 0.774 |
| E3 | 3635 | 1.0000 | 8.34e-06 | 0.970 | 0.987 | 0.980 | 0.941 | 0.751 |
| E4 | 51778 | 1.0000 | 2.54e-05 | 0.983 | 0.987 | 0.992 | 0.968 | 0.963 |
| W-freq | 3635 | 1.0000 | 1.87e-04 | 0.089 | 0.107 | 0.158 | 0.002 | 0.061 |
| W-alg | 2191 | 1.0000 | 0.040 | 0.946 | 0.953 | 0.980 | 0.904 | 0.751 |
| W-role | 3683 | 0.0242 | 4.728 | 0.538 | 0.987 | 0.000 | 0.628 | 0.000 |
| W-scramble | 52030 | 1.0000 | 5.54e-05 | 0.976 | 0.987 | 0.993 | 0.946 | 0.737 |
<!-- END compiler-T-new -->

T-paper:

<!-- BEGIN compiler-T-paper -->
| Explanation | chars | task accuracy | KL_out ↓ | HS ↑ | resid_mid | mlp_post | resid_post | matched neuron corr |
|---|---|---|---|---|---|---|---|---|
| E0 | 279 | 1.0000 | 2.01e-04 | 0.045 | 0.003 | 0.133 | 0.000 | 0.012 |
| E1 | 1556 | 1.0000 | 2.01e-04 | 0.045 | 0.003 | 0.133 | 0.000 | 0.012 |
| E2 | 1790 | 1.0000 | 8.00e-06 | 0.944 | 0.949 | 0.971 | 0.911 | 0.751 |
| E3 | 3731 | 1.0000 | 6.19e-06 | 0.867 | 0.990 | 0.973 | 0.637 | 0.774 |
| E4 | 51728 | 1.0000 | 7.58e-05 | 0.983 | 0.990 | 0.986 | 0.973 | 0.966 |
| W-freq | 3725 | 1.0000 | 6.67e-05 | 0.121 | 0.129 | 0.212 | 0.022 | 0.040 |
| W-alg | 2229 | 1.0000 | 0.033 | 0.926 | 0.949 | 0.974 | 0.855 | 0.774 |
| W-role | 3783 | 0.0085 | 4.727 | 0.550 | 0.990 | 0.000 | 0.658 | 0.000 |
| W-scramble | 52150 | 1.0000 | 3.11e-05 | 0.986 | 0.990 | 0.989 | 0.980 | 0.747 |
| E-paper | 3102 | 1.0000 | 1.60e-06 | 0.969 | 0.990 | 0.974 | 0.943 | 0.727 |
<!-- END compiler-T-paper -->

## Appendix B — Hyperparameter sensitivity without new runs (grader and explainer settings, preregistration §8)

Mean HS per explanation of the main simulator's T0 runs, re-scored under each preregistered grader setting; Kendall τ
compares the ordering of explanations with the preregistered settings (1 = same order).

<!-- BEGIN grader-sensitivity-T0 -->
| Grader setting | E0 | E1 | E2 | E3 | E4 | W-freq | W-alg | W-role | W-scramble | retrain | random init | Kendall τ vs. preregistered |
|--------------------------|-------|-------|-------|-------|-------|-------|-------|-------|-----------|-------|-----------|-----------|
| preregistered (λ 1e-6, 5 folds, seed 0, 3 sites, general linear) | 0.13 | 0.05 | 0.89 | 0.93 | 0.94 | 0.07 | 0.91 | 0.20 | 0.94 | 0.12 | 0.24 | 1.00 |
| ridge λ × 100 | 0.11 | 0.03 | 0.87 | 0.90 | 0.93 | 0.06 | 0.89 | 0.19 | 0.92 | 0.09 | 0.21 | 1.00 |
| ridge λ / 100 | 0.14 | 0.05 | 0.91 | 0.94 | 0.95 | 0.08 | 0.92 | 0.22 | 0.94 | 0.14 | 0.26 | 1.00 |
| 3 folds | 0.13 | 0.04 | 0.89 | 0.93 | 0.94 | 0.07 | 0.91 | 0.20 | 0.94 | 0.12 | 0.23 | 1.00 |
| 10 folds | 0.13 | 0.05 | 0.89 | 0.93 | 0.94 | 0.07 | 0.91 | 0.21 | 0.94 | 0.12 | 0.24 | 1.00 |
| fold seed 1 | 0.13 | 0.05 | 0.89 | 0.93 | 0.94 | 0.07 | 0.91 | 0.20 | 0.94 | 0.12 | 0.24 | 1.00 |
| fold seed 2 | 0.13 | 0.05 | 0.89 | 0.93 | 0.94 | 0.07 | 0.91 | 0.20 | 0.94 | 0.12 | 0.24 | 1.00 |
| resid_mid only | 0.10 | 0.01 | 0.88 | 0.92 | 0.92 | 0.03 | 0.90 | 0.41 | 0.91 | 0.09 | 0.26 | 0.89 |
| mlp_post only | 0.17 | 0.13 | 0.94 | 0.97 | 0.99 | 0.18 | 0.96 | 0.11 | 0.97 | 0.21 | 0.39 | 0.78 |
| resid_post only | 0.11 | 0.00 | 0.85 | 0.90 | 0.92 | 0.00 | 0.86 | 0.09 | 0.93 | 0.06 | 0.06 | 0.89 |
| orthogonal alignment (with scale) | 0.01 | 0.00 | 0.64 | 0.74 | 0.81 | 0.00 | 0.66 | 0.08 | 0.78 | 0.00 | 0.04 | 0.99 |
| whitened soundness, eig > 1e-6·max (post hoc) | 0.10 | 0.04 | 0.76 | 0.76 | 0.81 | 0.07 | 0.80 | 0.26 | 0.75 | 0.10 | 0.14 | 0.72 |
| whitened soundness, eig > 1e-3·max (post hoc) | 0.12 | 0.04 | 0.88 | 0.88 | 0.90 | 0.07 | 0.90 | 0.25 | 0.88 | 0.13 | 0.18 | 0.78 |

*H7 margin d = HS(T0) − max HS over the 12 wrong targets, per E3/E4 replacement (smallest / median):* preregistered (λ 1e-6, 5 folds, seed 0, 3 sites, general linear): 0.63 / 0.69; whitened soundness, eig > 1e-6·max (post hoc): 0.52 / 0.60; whitened soundness, eig > 1e-3·max (post hoc): 0.60 / 0.67
<!-- END grader-sensitivity-T0 -->

The same for the reference compiler's builds:

<!-- BEGIN grader-sensitivity-compiler-T0 -->
| Grader setting | E0 | E1 | E2 | E3 | E4 | W-freq | W-alg | W-role | W-scramble | Kendall τ vs. preregistered |
|--------------------------|-------|-------|-------|-------|-------|-------|-------|-------|-----------|-----------|
| preregistered (λ 1e-6, 5 folds, seed 0, 3 sites, general linear) | 0.05 | 0.05 | 0.89 | 0.93 | 0.95 | 0.09 | 0.92 | 0.50 | 0.86 | 1.00 |
| ridge λ × 100 | 0.04 | 0.04 | 0.87 | 0.79 | 0.87 | 0.08 | 0.90 | 0.46 | 0.75 | 0.77 |
| ridge λ / 100 | 0.05 | 0.05 | 0.91 | 0.96 | 0.96 | 0.10 | 0.92 | 0.51 | 0.93 | 0.89 |
| 3 folds | 0.05 | 0.05 | 0.89 | 0.93 | 0.95 | 0.09 | 0.92 | 0.50 | 0.86 | 1.00 |
| 10 folds | 0.05 | 0.05 | 0.89 | 0.93 | 0.95 | 0.10 | 0.92 | 0.50 | 0.86 | 1.00 |
| fold seed 1 | 0.05 | 0.05 | 0.89 | 0.93 | 0.95 | 0.09 | 0.92 | 0.50 | 0.86 | 1.00 |
| fold seed 2 | 0.05 | 0.05 | 0.89 | 0.93 | 0.95 | 0.09 | 0.92 | 0.50 | 0.86 | 1.00 |
| resid_mid only | 0.00 | 0.00 | 0.88 | 0.91 | 0.91 | 0.07 | 0.88 | 0.91 | 0.91 | 0.64 |
| mlp_post only | 0.15 | 0.15 | 0.94 | 0.97 | 0.99 | 0.20 | 0.97 | 0.00 | 0.97 | 0.71 |
| resid_post only | 0.00 | 0.00 | 0.86 | 0.89 | 0.95 | 0.01 | 0.91 | 0.59 | 0.69 | 0.94 |
| orthogonal alignment (with scale) | 0.00 | 0.00 | 0.71 | 0.52 | 0.57 | 0.00 | 0.77 | 0.26 | 0.49 | 0.74 |
| whitened soundness, eig > 1e-6·max (post hoc) | 0.06 | 0.06 | 0.77 | 0.79 | 0.83 | 0.11 | 0.81 | 0.46 | 0.74 | 0.94 |
| whitened soundness, eig > 1e-3·max (post hoc) | 0.06 | 0.06 | 0.89 | 0.90 | 0.93 | 0.11 | 0.91 | 0.47 | 0.88 | 0.94 |
<!-- END grader-sensitivity-compiler-T0 -->

Explainer thresholds varied (E2–E4 re-rendered and re-compiled, no agent):

<!-- BEGIN explainer-sensitivity-T0 -->
| key-frequency τ | neuron FVE threshold | key frequencies found | compiler HS E2 | E3 | E4 |
|---|---|---|---|---|---|
| 0.25 | 0.85 | 2, 3, 23, 37, 39 | 0.895 | 0.927 | 0.952 |
| 0.15 | 0.85 | 2, 3, 23, 37, 39 | 0.895 | 0.927 | 0.952 |
| 0.35 | 0.85 | 3, 23, 37, 39 | 0.949 | 0.948 | 0.974 |
| 0.25 | 0.75 | 2, 3, 23, 37, 39 | 0.895 | 0.900 | 0.952 |
| 0.25 | 0.9 | 2, 3, 23, 37, 39 | 0.895 | 0.898 | 0.952 |
<!-- END explainer-sensitivity-T0 -->

**Reading.** The ordering of explanations by the agent runs' HS is unchanged by the number of folds, the fold seed and a hundredfold stronger or weaker ridge (Kendall τ = 1); the conclusions do not hinge on these settings. Single sites reorder some neighbours: the MLP site alone gives E1 and W-freq a small floor and drops W-role to last, and the residual sites alone swap the order within the top group and reorder the bottom (resid_mid alone lifts W-role above random networks and E0; resid_post alone drops random networks below E0 and W-role). Orthogonal alignment lowers every value while keeping the pattern: the wrong-frequency, no-explanation and wrong-role replacements stay at the bottom, and the Pizza and scrambled-neuron replacements stay among the true ones, so neither blind spot is an artefact of allowing general rather than orthogonal linear maps (orthogonal maps still mix neurons; the permutation-only comparison is the matched-neuron correlation, which does separate W-scramble). *Whitened soundness (post hoc, audit 2026-11-22).* Whitening the retained response directions under each tested eigenvalue cutoff keeps the coarse pattern: W-freq, E0, E1 and W-role stay at the bottom and E2–E4 high, W-freq stays below every E2–E4 mean (H3), every E3/E4 run stays above every retrain (H4), every E3/E4 replacement keeps a positive margin over every wrong target (H7, line under the table), and H1's trend test still passes. It does reorder the high group (τ below 1): E2 exceeds E3 at both thresholds despite rounded ties, and the Pizza explanation moves above E3. So the coarse conclusions do not depend on how soundness weights the replacement's directions, while distinctions among explanations that name the right frequencies do; mean random-network HS stays above mean retrain HS under every variant. The compiler's builds are more sensitive to the ridge strength. In the explainer, the stricter key-frequency threshold (τ = 0.35) drops frequency 2 — a frequency with no neurons in T0, present only in its neuron-to-logit map and likely a harmonic of 37 (§3.2) — and the compiler's HS rises for E2–E4: the preregistered threshold admits a weak read-out-only frequency that the compiler then builds into every component. *Post hoc observation; the preregistered threshold stays the analysis default.*

## Appendix C — Claude API cost

<!-- BEGIN cost -->
| Kind of run | model | runs | requests | spend (USD) |
|---|---|---|---|---|
| reported runs | claude-haiku-5-5 | 96 | 881 | 2.200 |
| development runs (stage 0, dev target) | claude-haiku-5-5 | 6 | 68 | 0.128 |
| plumbing checks | claude-haiku-5-5 | 2 | 4 | 0.000 |
| **total** | | 104 | 953 | **2.328** |
<!-- END cost -->

## Appendix D — How the agents worked (post hoc)

Self-test runs and announced parameter sweeps per run of the main simulator, counted from the transcripts
([src/vmi/analysis/agent_behaviour.py](https://github.com/BurnyCoder/verifiable-mechanistic-interpretability-by-grading-explanations-using-simulations/blob/main/src/vmi/analysis/agent_behaviour.py), [results/agent_behaviour.json](https://github.com/BurnyCoder/verifiable-mechanistic-interpretability-by-grading-explanations-using-simulations/blob/main/results/agent_behaviour.json)). Software versions of the analysis and of the
agent runs are recorded in [results/environment.json](https://github.com/BurnyCoder/verifiable-mechanistic-interpretability-by-grading-explanations-using-simulations/blob/main/results/environment.json).

<!-- BEGIN agent-behaviour -->
| Explanation | runs | self-test runs per run (median, range) | runs whose narration matches the sweep pattern | runs announcing a search over values (read, audit 6) | runs with ≥ 2 self-test runs | runs with own label checks (no selftest.py) |
|---|---|---|---|---|---|---|
| E0 | 3 | 3 (2–3) | 1 | 2 | 3 | 2 |
| E1 | 6 | 3 (2–5) | 6 | 5 | 6 | 1 |
| E2 | 9 | 3 (2–6) | 3 | 2 | 9 | 0 |
| E3 | 30 | 3 (0–8) | 13 | 18 | 22 | 12 |
| E4 | 15 | 4 (1–8) | 6 | 3 | 13 | 5 |
| W-freq | 21 | 3 (1–9) | 12 | 13 | 18 | 5 |
| W-alg | 3 | 1 (1–2) | 0 | 0 | 1 | 1 |
| W-role | 3 | 2 (1–3) | 0 | 1 | 2 | 0 |
| W-scramble | 3 | 3 (2–5) | 0 | 0 | 3 | 1 |
| E-paper | 3 | 3 (2–5) | 0 | 0 | 3 | 0 |
| **all** | 96 | 3 (0–9) | 41 | 44 | 80 | 27 |

*Self-test runs: commands that run selftest.py with python. Own label checks: commands that score the network against the task labels without selftest.py (they call forward.py's labels() or compare an argmax with (a + b) % 113). Announced sweep or tuning: the agent's narration before its closing message mentions sweeping, tuning, a grid search, scanning over, or trying several values of a constant (pattern SWEEP in src/vmi/analysis/agent_behaviour.py); this is stated intent, and Claude's thinking is not returned by the API. Post hoc, audits 2026-11-22. Read (audit 6): every sentence the pattern matched, and every candidate sentence of the other runs found by a broader pattern, was read; 44 of 96 runs announce trying several values of a constant or report such a search; the pattern's 41 include 2 false matches and 3 mentions of tuning without a search, and it misses 8 (labels and sentences: `results/audit6/sweep_labels.json`).*
<!-- END agent-behaviour -->

## AI statement

A human supplied the research specification. The original project records attribute the initial codebase and paper draft to Claude Code (Anthropic). Codex wrote earlier independent audit code, implemented the matched-prompt study and independent reconstruction, and revised the codebase and paper for the November and December 18, 2026 editions. Antigravity wrote the December 6 and December 22, 2026 independent adversarial audits and revised the codebase, visuals, UI, documentation, and paper according to the exact human specification. Human cleanup and rewriting are in progress.
