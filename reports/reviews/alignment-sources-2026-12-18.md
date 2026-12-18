# What the hidden-state comparison can establish

Independent methods review · 18 December 2026

**Verdict.** The ridge equations, linear centered kernel alignment (CKA) and squared orthogonal Procrustes calculation are consistent with their stated computational objectives. The [preregistration, §4](../preregistration.md) overstates the invariance of the primary score. Hidden-state similarity (HS) measures how well two networks' activations predict each other under a particular regression procedure. High HS can coexist with different component effects. Neither cited paper validates HS as a test of causal abstraction or of recovery of a unique algorithm. This limits the interpretation of even a statistically successful HS comparison.

## Sources and scope

I read the full text including appendices of [Kornblith et al., ICML 2019](https://proceedings.mlr.press/v97/kornblith19a.html) in [arXiv v4, pp. 1–20](https://arxiv.org/pdf/1905.00414v4), and [Sutter et al., arXiv v2, pp. 1–42](https://arxiv.org/pdf/2507.08802v2). I checked their relevant methods against the authors' source files linked below, the [grader](../../src/vmi/grader/metrics.py), [aggregation](../../src/vmi/grader/score.py), [sensitivity code](../../src/vmi/sensitivity.py), [reference forward pass](../../sandbox_template/forward.py), [manuscript, §§2–3 and Appendix B](../paper/paper.md) and archived values. This was an equation and source comparison plus checks on saved scores. No model or external training code was run. It does not certify every step of the papers' proofs, replicate their experiments or independently recover activations from weights.

## Which quantity is being compared?

[Activation collection](../../src/vmi/grader/activations.py) uses the final $=$ position for every ordered operand pair. Rows correspond across networks. Features are the residual after attention, the post-ReLU MLP activations and the final residual. These matrices have many more rows than columns. Kornblith et al.'s [Theorem 1 and Appendix A](https://arxiv.org/pdf/1905.00414v4#page=2) require full **row** rank in their degeneracy result for similarities invariant to arbitrary invertible changes of features. Those rank assumptions fail here. The theorem supplies no guarantee that this lower-dimensional comparison is informative.

**Ridge prediction.** Write $X$ for predictors and $Y$ for responses. With subscript $c$ indicating training rows centered by their respective training means, the grader solves

$$
(X_c^\top X_c + \lambda I)W=X_c^\top Y_c,\qquad
\lambda=10^{-6}\operatorname{tr}(X_c^\top X_c)/d_X+10^{-12}.
$$

Differentiating $\lVert Y_c-X_cW\rVert_F^2+\lambda\lVert W\rVert_F^2$ gives this equation. The penalty uses the sum of squared errors convention of [multi-output ridge regression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Ridge.html). The additive stabilizer is an implementation detail beyond the registered relative penalty. The intercept is unpenalized. With $f$ indexing test folds and bars denoting means of their complements, [`ridge_map`, `cv_r2` and `site_score`](../../src/vmi/grader/metrics.py) yield

$$
\widehat Y_f=(X_f-\bar X_{-f})W_{-f}+\bar Y_{-f},\qquad
D=\sum_f\lVert Y_f-\bar Y_{-f}\rVert_F^2,\qquad
r(X,Y)=\operatorname{clip}_{[0,1]}\left(1-\frac{\sum_f\lVert Y_f-\widehat Y_f\rVert_F^2}{D}\right).
$$

For $D\le 10^{-12}n$ the implementation returns zero. Negative raw values collapse to zero. A zero score thus has several possible meanings, including worse prediction than the training mean and negligible response variation. [Ordinary coefficient of determination](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.r2_score.html) permits negative values. The choice of training means as reference resolves an ambiguity in §4. The code pools sums over dimensions and held-out rows before taking the ratio. Averaging fold scores or equally weighting outputs can give different results.

`completeness` predicts the target, `soundness` predicts the replacement. These are operational names for two separate fits. The site score is $2cs/(c+s)$ for directional scores $c,s$ with positive sum and zero otherwise. HS averages sites equally. No inverse or cross-site consistency constraint connects the maps. [Kornblith et al., Table 1, Eq. 5 and Appendix C.1](https://arxiv.org/pdf/1905.00414v4#page=13) instead derive a training-sample ordinary least-squares projection. In our notation its explained fraction is $\lVert Q_X^\top Y_c\rVert_F^2/\lVert Y_c\rVert_F^2$, with $Q_X$ an orthonormal basis for the actual predictor column space. Rank deficiency requires excluding arbitrary orthogonal completions. Their canonical ridge discussion in Appendix D.1 also differs from the two independent prediction problems here.

**Cross-validation.** The default five folds split ordered pairs using seed zero. A held-out row can have its reversed pair among the training rows, and operands recur. Cross-validation separates the rows used to fit each map from its test rows. It cannot certify independent agent development, unseen unordered pairs, transfer to new moduli or causal correspondence. A future validation should group reversed pairs before splitting and separately test held-out operand sets. Folds share training data and do not supply independent simulator runs.

## What is invariant?

- **Residual coordinates.** In the [LayerNorm-free forward pass](../../sandbox_template/forward.py), write weights in row-vector convention. A common invertible change $x\mapsto xG$ can be absorbed by multiplying embeddings, residual outputs and their biases on the right by $G$, and linear reads from the stream on the left by $G^{-1}$. This includes the unembedding. Residual addition requires consistent transformations along the skip path. Allowing an independent affine fit at each site relaxes that constraint.
- **Ridge predictors.** Ordinary least squares on training data depends only on the predictor span. Held-out predictions also require an identifiable extension to the test rows. For $X_c\mapsto X_c A$, preserving coefficients $W$ in original coordinates requires new coefficients $A^{-1}W$. The new penalty is $\lambda(X_cA)\lVert A^{-1}W\rVert_F^2$, generally different from $\lambda(X_c)\lVert W\rVert_F^2$. The trace term compensates for uniform scaling, subject to the additive stabilizer. Orthogonal transformations preserve it exactly in exact arithmetic.
- **Response coordinates.** Under $Y\mapsto YB$ the fitted outputs transform in the same way. Pooled error now uses $\lVert E_f B\rVert_F^2$ and the denominator uses $\lVert (Y_f-\bar Y_{-f})B\rVert_F^2$. Orthogonal changes and common scalar factors cancel in the ratio away from the zero threshold. Unequal coordinate scaling can alter the score in either direction.
- **ReLU neurons.** Permutations and positive per-neuron scaling commute with the activation. General rotations do not. For example, a sign flip applied before ReLU kills a positive scalar, while flipping its activated output gives a negative value. Both ridge and orthogonal alignment can mix neurons. [`matched_neuron_corr`](../../src/vmi/grader/metrics.py) uses a [one-to-one assignment](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.linear_sum_assignment.html) maximizing signed Pearson correlations for varying target neurons. Centering also removes offsets. A constant positive neuron can contribute a constant downstream offset. Exclusion for zero variance alone does not establish that the neuron is inactive.

**A counterexample.** Two networks can both encode $(u,u)$ at a site. Let one downstream readout be $h_1$ and the other $(h_1+h_2)/2$. They agree on every ordinary input. Even a perfect observational alignment of that site cannot distinguish the two readouts. Replacing just $h_1$ with $v\ne u$ produces $v$ versus $(v+u)/2$. This is an algebraic example about a specified intervention, independent of the empirical networks. It illustrates why testing output behavior on the ordinary input grid alongside hidden-state similarity still leaves counterfactual behavior open.

## Secondary and sensitivity calculations

| Quantity | Equation and code check | Scope |
|---|---|---|
| Linear CKA | For matrices centered over all rows, $\lVert X^\top Y\rVert_F^2/(\lVert X^\top X\rVert_F\lVert Y^\top Y\rVert_F)$. This follows by cyclically tracing the product of the two centered Gram matrices. [Kornblith et al., Eqs. 1–4 and 14](https://arxiv.org/pdf/1905.00414v4#page=3) and [the authors' `feature_space_linear_cka` with `debiased=False`](https://github.com/google-research/google-research/blob/49a903f099d140bc4793760b115ded6cc2845e2b/representation_similarity/Demo.ipynb) agree with [`linear_cka`](../../src/vmi/grader/metrics.py) for nonzero denominators. | Uses the conventional biased HSIC form. Orthogonal transforms and isotropic scaling cancel. The code assigns zero to an undefined zero-denominator case. |
| Squared Procrustes distance | Center, normalize each matrix to unit Frobenius norm, then compute $2-2\lVert X^\top Y\rVert_*$ where the nuclear norm sums singular values. With $X^\top Y=U\Sigma V^\top$, $Q=UV^\top$ minimizes $\lVert XQ-Y\rVert_F^2$ for equal widths. [Kornblith et al., Appendix D.2, Eqs. 37–40](https://arxiv.org/pdf/1905.00414v4#page=16) and [SciPy](https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.orthogonal_procrustes.html) support [`procrustes_distance`](../../src/vmi/grader/metrics.py). | No square root. A zero centered matrix gets the local sentinel 2. At nonzero norms the mathematical range is $[0,2]$, subject to floating-point error. |
| Scaled orthogonal prediction | [`cv_r2_orth`](../../src/vmi/sensitivity.py) fits $Q$ on centered training folds without normalizing the matrices. Minimizing over the extra scalar gives $s=\operatorname{tr}(\Sigma)/\lVert X_c\rVert_F^2$ for nonzero $X_c$. | SciPy returns the numerator as `scale`. The local division is needed for the fitted multiplier. The held-out statistic differs from the full-grid squared distance. |
| Whitened soundness | [`cv_r2_whitened` and `hs_variant`](../../src/vmi/sensitivity.py) whiten only retained replacement-response eigenvectors using training means and covariance. They retain the original completeness fit. In-sample unpenalized prediction of a fully whitened response yields $\lVert Q_X^\top Q_Y\rVert_F^2/\operatorname{rank}(Y_c)$, by substituting the whitened basis in the projection above. [Kornblith et al., Eq. 7 and Appendix C](https://arxiv.org/pdf/1905.00414v4#page=4). | This identity does not carry over to held-out ridge prediction. Relative eigenvalue thresholds can change the retained rank under invertible scaling. A fold with no retained direction contributes neither error nor denominator. |

Two archival checks matter for interpretation. [Planted calibration](../../results/controls/planted_calibration_T0.json) gives slightly sub-unit HS at the exact starting copy, consistent with shrinkage. Later snapshots show declining HS while output KL falls after an initial rise. In the [T0 round 2 sensitivity file](../../results/sensitivity/grader_T0_round2.json), the E3 agent mean exceeds E2 under the primary procedure. Both post hoc whitening thresholds reverse that comparison, though the means coincide when rounded to two decimals. The random-initialization group mean exceeds the retrain group mean under every stored setting. Restrict that statement to means. These are saved-score comparisons, with no additional evidence of statistical significance.

Run this check at the repository root to reproduce the comparisons from individual rows.

```python
import json
from pathlib import Path
from statistics import mean

cal = json.loads(Path("results/controls/planted_calibration_T0.json").read_text())
print([(r["step"], r["hs"], r["kl_out"]) for r in cal["rows"]])
data = json.loads(Path("results/sensitivity/grader_T0_round2.json").read_text())
for variant in data["variants"]:
    def average(kind, level):
        return mean(r["hs"][variant] for r in data["rows"]
                    if r["kind"] == kind and r["level"] == level)
    e2, e3 = (average("agent", level) for level in ("E2", "E3"))
    print(variant, e2, e3, e3 - e2)
    assert average("baseline", "random init") > average("baseline", "retrain")
```

## Where the causal-abstraction analogy ends

[Sutter et al., Definition 7, §3.3 and Eqs. 7–8](https://arxiv.org/pdf/2507.08802v2#page=5) consider layerwise bijections, a partition into variables, and agreement under corresponding input-restricted interventions. Distributed alignment search fits a map by intervention cross-entropy, then compares network and algorithm predictions under swaps using interchange intervention accuracy. For a mask $m$, base state $h$ and source $h'$, a single swap produces

$$
\phi^{-1}\left((1-m)\odot\phi(h)+m\odot\phi(h')\right).
$$

The authors' [linear implementation](https://github.com/densutter/non-linear-representation-dilemma/blob/7a8d538bd3015dd6e7dc6fecb8b6bd1c488dd304/das/Rotation_Model.py) enforces square orthogonal matrices and uses the transpose as inverse. Their [MLP intervention hook](https://github.com/densutter/non-linear-representation-dilemma/blob/7a8d538bd3015dd6e7dc6fecb8b6bd1c488dd304/das/DAS_MLP.py) actually inserts selected source coordinates before inversion. HS fits unrestricted affine predictors that can have deficient rank. Even [`stitching_kl`](../../src/vmi/grader/metrics.py) inserts an entire predicted residual for the **same input** into the target suffix. It tests that suffix's compatibility with the mapped state. It supplies no source-to-base variable swap or algorithmic counterfactual labels.

[Sutter et al., Theorem 1 and Appendix F](https://arxiv.org/pdf/2507.08802v2#page=19) state an existence result for unrestricted maps. Assumptions include countable inputs, injectivity of each network prefix on inputs, strict attainability of every output class as unique argmax from each layer, a compatible partial order with one neuron per inner node and at least one unused neuron per hidden layer, and task correctness on every input. Existence gives no guarantee that a finite learned map generalizes. [Appendix G](https://arxiv.org/pdf/2507.08802v2#page=29) analyzes random continuous initialization and whole layers. [Footnote 11](https://arxiv.org/pdf/2507.08802v2#page=19) distinguishes single-position injectivity, which the paper conjectures. Neither result certifies injectivity of these trained final-position states. Imperfect replacements also violate universal task correctness.

The recommendation in [§8](https://arxiv.org/pdf/2507.08802v2#page=10) depends on the plausibility of linear representations. Restricting maps excludes the general nonlinear construction. It provides no converse proof of faithfulness. [Appendix H](https://arxiv.org/pdf/2507.08802v2#page=34) distinguishes capacity and generalization, and [Appendix I.2.3](https://arxiv.org/pdf/2507.08802v2#page=38) reports changed results for a randomly initialized model when names are disjoint across splits. This motivates testing shared input structure here. It cannot quantify the resulting bias in modular addition.

**Recommendation.** Keep the registered numerical endpoint and describe it as bidirectional cross-validated affine ridge prediction, with clipping and variance pooling explicit. Report the two directions and secondary comparisons alongside it. For a future causal claim, preregister the relevant variables, permissible coordinate changes, source and base pairs, competing algorithms with divergent intervention predictions, negative controls and held-out intervention tests. Evaluate the algorithms on those counterfactuals before attributing a causal role to a high-scoring representation.
