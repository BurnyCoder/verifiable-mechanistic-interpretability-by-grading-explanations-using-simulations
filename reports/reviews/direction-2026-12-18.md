# Why do hidden-state and output scores rank the builds differently?

18 December 2026 · Post hoc descriptive analysis of [the paired comparison](../paired/preregistration.md)

On each target, in 39 of 39 pairs with two successful builds, Pizza had higher hidden-state similarity while Clock had lower output KL, lower calibrated KL and lower centred-logit error. A post hoc breakdown shows why the direction of prediction matters. Clock states predicted target states better on average. Target states predicted Pizza states better on average. Correct answers alone cannot distinguish these builds. All 237 submitted models across all cycles answered every addition correctly.

## What survives the collection incident?

The [registered analysis](../../results/paired/summary.json) retains all assigned sessions. A [proxy failure](../paired/incident.md) affected pair001, pair003, pair005. All were Pizza sessions scheduled first. Their missing submissions received the zero model. The successful subset omits each affected pair, including its Clock session. The table gives mean paired differences in hidden-state similarity (HS), Clock minus Pizza, split by which session ran first. The [request journal](../../results/paired/charges.jsonl) confirms the [scheduled order](../paired/manifest.jsonl) within pairs.

| Target | Pairs | n | Mean difference | Clock first n | Difference | Pizza first n | Difference |
|---|---|---:|---:|---:|---:|---:|---:|
| T0 | all | 40 | -0.2124 | 22 | -0.2323 | 18 | -0.1881 |
| T0 | successful | 39 | -0.2341 | 22 | -0.2323 | 17 | -0.2365 |
| T1 | all | 40 | -0.2176 | 17 | -0.2426 | 23 | -0.1991 |
| T1 | successful | 39 | -0.2408 | 17 | -0.2426 | 22 | -0.2395 |
| T2 | all | 40 | -0.2350 | 19 | -0.2507 | 21 | -0.2208 |
| T2 | successful | 39 | -0.2585 | 19 | -0.2507 | 20 | -0.2660 |

The sign persists in both orders. This check cannot exclude shared provider conditions, dependence between sessions or an interaction with order. It adds no hypothesis test. The negative estimates contradict the registered positive prediction. The one-sided tests do not test a Pizza advantage.

### Strict pairwise comparisons after omitting the incident cycle

| Target | Pairs | Higher HS for Pizza | Lower KL for Clock | Lower calibrated KL for Clock | Lower centred-logit FVU for Clock | All four together |
|---|---:|---:|---:|---:|---:|---:|
| T0 | 39 | 39 | 39 | 39 | 39 | 39 |
| T1 | 39 | 39 | 39 | 39 | 39 | 39 |
| T2 | 39 | 39 | 39 | 39 | 39 | 39 |

KL is the average target-to-replacement Kullback–Leibler divergence in nats. Calibration fits one positive scale for replacement logits on the same grid. FVU divides squared logit error by the target's squared norm after centring each output vector. These [related measures](../../src/vmi/grader/metrics.py) use the same predictions. The counts summarize repeated sessions on fixed prompts and checkpoints.

## Which states are predictable?

R denotes the replacement and T the target. Each arrow gives the mean cross-validated R² of an affine ridge regression, pooled over held-out examples and response dimensions within a site, then averaged over sites and builds. The [grader](../../src/vmi/grader/metrics.py) clips each R² to [0, 1] and calls R → T completeness and T → R soundness. HS averages **site-wise harmonic means** of these directions, so a weak direction lowers HS. Response variance determines the weight of each dimension. Scaling channels or changing the regression penalty can affect this score.

| Target | Prompt | R → T | T → R | HS | Equal operand position vectors | All input biases zero in MLP |
|---|---|---:|---:|---:|---:|---:|
| T0 | Clock | 0.9525 | 0.5089 | 0.6580 | 1/39 | 0/39 |
| T0 | Pizza | 0.9001 | 0.8852 | 0.8922 | 39/39 | 39/39 |
| T1 | Clock | 0.9520 | 0.5537 | 0.6956 | 0/39 | 0/39 |
| T1 | Pizza | 0.8876 | 0.9929 | 0.9365 | 39/39 | 39/39 |
| T2 | Clock | 0.9524 | 0.5463 | 0.6898 | 1/39 | 0/39 |
| T2 | Pizza | 0.9142 | 0.9863 | 0.9483 | 39/39 | 38/39 |

Each cell below shows R → T / T → R at the final token. The residual stream before the feed-forward block is `resid_mid`, the rectified hidden layer is `mlp_post` and the residual stream after the block is `resid_post`.

| Target | Prompt | resid_mid | mlp_post | resid_post |
|---|---|---:|---:|---:|
| T0 | Clock | 0.9039 / 0.4505 | 0.9708 / 0.4706 | 0.9827 / 0.6055 |
| T0 | Pizza | 0.9036 / 0.8645 | 0.9532 / 0.9359 | 0.8434 / 0.8551 |
| T1 | Clock | 0.8883 / 0.4985 | 0.9786 / 0.4765 | 0.9891 / 0.6861 |
| T1 | Pizza | 0.8884 / 0.9958 | 0.9551 / 0.9951 | 0.8194 / 0.9877 |
| T2 | Clock | 0.9274 / 0.5089 | 0.9745 / 0.4817 | 0.9553 / 0.6483 |
| T2 | Pizza | 0.9270 / 0.9928 | 0.9652 / 0.9866 | 0.8504 / 0.9796 |

## Why operand order might matter

In the [single-layer forward pass](../../sandbox_template/forward.py), equal positions mean `W_pos[0] == W_pos[1]` entry by entry. Swapping the operands permutes the corresponding keys and values in each attention head. The final query stays fixed and can see both positions. Its weighted sum and all three downstream sites are therefore unchanged in exact arithmetic. Unequal position vectors alone do not prove an order effect. The MLP column checks `b_in` directly. A zero bias vector still permits constant offsets from the residual stream.

Consider a toy response with two ordered feature blocks, $Y=[u(a),u(b)]$, for independent uniform operands and a centred feature with positive variance. A predictor invariant to swapping operands has to use the same output for both orders. Under squared loss its best possible prediction on each unordered pair is $[m,m]$, with $m=(u(a)+u(b))/2$. Its mean squared error is $E\|u(a)-u(b)\|^2/2=E\|u(a)\|^2$, half the total variance. Such predictors can explain at most half the variance in this example. The symmetric average itself can be recovered linearly from the ordered blocks.

This example shows how extra order information can lower T → R even when R → T is high. The measured states need not have this form or exact symmetry, and the grader fits separate maps across random folds that can split operand swaps. The toy bound does not apply to the reported scores. Position vectors and biases varied with the construction strategy. Neither was independently randomized. Testing that explanation would require directly measuring sensitivity to operand swaps and controlling the construction, including other constant features.

## Scope and reproducibility

The [Clock](../paired/T0-clock.md) and [Pizza](../paired/T0-pizza.md) prompts share amplitudes from the [full-grid fit](../../src/vmi/explainer/analysis.py) to cosine functions of the sum minus the candidate answer. The [generator](../../src/vmi/paired/design.py) also uses those Clock coefficients with Pizza's distance-dependent multiplier. This matches supplied information while potentially favouring Clock on output fit. The full grid informed the prompts and supplied the score. This contrast supports claims about these prompts and this simulator. It cannot establish which algorithm family fits best with its own parameters, identify a unique circuit or demonstrate generalization to new tasks. Compare [Zhong et al.](https://arxiv.org/abs/2306.17844), [Nanda et al.](https://arxiv.org/abs/2301.05217) and [Yip et al.](https://arxiv.org/abs/2412.03773).

The [evidence file](../../results/december/direction.json) records SHA-256 for each [grade](../../results/paired/scores), each submitted archive and the uncompressed arrays `W_pos` and `b_in` in C order, with dtypes. Shapes follow the [architecture](../../sandbox_template/ARCHITECTURE.md). Extraction checks the grade and archive hashes against the [numerical replay](../../results/december/numeric_paired.json) and pairs against [frozen conduct decisions](../../results/paired/adjudication.json). There were 237 distinct archive digests. Different bytes do not establish independent strategies.

Run `uv run --frozen python -m scripts.december.paired_direction` to rebuild this report from saved evidence. To extract again, add `--weights runs/paired` or point the option at the downloaded [paired/replacements directory](https://huggingface.co/BurnyCoder/grading-explanations-by-simulation/tree/main/paired/replacements). The [script](../../scripts/december/paired_direction.py) reads arrays without executing submissions or running inference.
