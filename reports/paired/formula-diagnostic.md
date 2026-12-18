# Do the outputs follow the proposed equations?

**18 December 2026 · Post-hoc descriptive diagnostic.** At 03:10 UTC the
[assignment schedule](manifest.jsonl) had 96 attempted sessions, counted from
the creation times of local attempt directories under `runs/paired`. This is
a count of attempts, irrespective of completion. The check was specified during
collection, before its author opened any new session scores. It adds no
hypothesis test, selection rule or change to the [registered decisions](preregistration.md).

## What is compared

The [Clock](T0-clock.md) and [Pizza](T0-pizza.md) descriptions prescribe
different logit surfaces. A single diagnostic of the correct logit can lose
information about those surfaces. Compare both formulas with the full
answer vector for each ordered pair. For every target, read frequencies
and amplitudes directly from the two [frozen prompts](matching.json),
require matching tables, and verify amplitudes against the six-significant-digit
rounding of the [source parameters](../../src/vmi/paired/design.py).
Include every frequency, even those with no assigned neurons.

For $a,b,c \in \{0,\ldots,112\}$ and $\omega_k=2\pi k/113$, evaluate

$$
F(a,b,c)=\sum_k A_k g_k(a,b)\cos(\omega_k(a+b-c)),
\quad g_k^{\rm Clock}=1,
\quad g_k^{\rm Pizza}=|\cos(\omega_k(a-b)/2)|.
$$

These are the prompt equations inspired by [Zhong et al.](https://arxiv.org/abs/2306.17844).
Use float64 and all 12,769 input rows in the [independent forward pass](../../scripts/december/numeric_metrics.py).
Read the final `=` position. Exclude the `=` output class because only the
113 residues are candidate answers in the [architecture](../../sandbox_template/ARCHITECTURE.md)
and [grader](../../src/vmi/grader/activations.py). Neither prompt specifies an `=` logit.

## Fit and reporting

Subtract each row's mean across candidates from both model logits $Y$ and
formula logits $F$. This removes offsets that leave the answer probabilities
unchanged. Combine all centered entries in a single inner product. Fit **one
nonnegative coefficient** per model and formula using the one-dimensional
[least-squares solution](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.nnls.html)

$$
s=\max(0,\langle Y,F\rangle/\|F\|^2), \qquad
\mathrm{FVU}(u)=\frac{\|Y-uF\|^2}{\|Y\|^2}.
$$

Report the raw fraction of variance unexplained at $u=1$, its calibrated
value at $u=s$, the fitted coefficient and the signed cosine. A zero centered
model norm makes the fractions and cosine undefined. Record a zero scale
and retain that case in the counts. Report the lower calibrated error as
the closer formula, counting absolute differences up to $10^{-12}$ as ties.
This comparison can tie when both fits are poor. Always inspect the errors.

Measure the three targets, the six compiler controls and all 240 assigned
sessions separately. Compare the original submitted models before conduct
penalties. Use zero output for invalid submissions, list any unstarted
slots separately, and fail if a successful model's archive cannot be verified.
For each target and prompt arm, report the number of submitted, failed and
undefined cases, counts by closer formula and arithmetic means over defined
fits. Keep compiler controls separate from agent summaries.

The full grid serves for fitting and evaluation. These are descriptive
in-sample approximations. A good fit cannot identify an internal circuit,
establish that a builder used an explanation, or replace the registered
distance-irrelevance check. After collection and independent numerical
verification, regenerate the measurements with
`python -m scripts.december.paired_formula --archive D:/AI/vmi-sim --device cuda`.
