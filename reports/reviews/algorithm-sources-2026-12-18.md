# Can these reconstructions distinguish Clock from Pizza?

Independent source review · 18 December 2026

**Verdict.** The two ideal logit equations are valid and distinguishable on this grid. The historical comparison cannot establish that the grader fails to distinguish two implemented mechanisms. Its instructions mix assumptions, and the same output pattern can arise from different circuits. The [paired protocol](../paired/preregistration.md) corrects the main mathematical errors in the prompts and supports a narrower question about changing the description. **Every deterministic paired control falls in the same descriptive bin**, including all three instructed to implement Clock. The subsequent [agent adherence checks](../experiments/04-paired/experiment.md) compare diagnostics, fitted equations and transcripts.

## Scope and evidence

I read the full text, figures' captions and appendices of [Nanda et al., ICLR 2023, v3, pp. 1–35 and appendices A–F](https://arxiv.org/pdf/2301.05217v3), [Zhong et al., NeurIPS 2023, pp. 1–28 and supplement A–L][Z] ([arXiv record](https://arxiv.org/abs/2306.17844)) and [Yip et al., arXiv v1, pp. 1–33 and appendices A–L][Y]. I checked the typeset equations most susceptible to extraction errors and inspected relevant source cells and saved outputs in the authors' [Nanda notebook][Ncode], [Zhong notebook][Zcode] and [Yip notebook][Ycode]. The last is mutable. Its downloaded SHA-256 was `fa46de7554353a0388e58ca2577e76644280559ec6951a574c8b3d54a2c94e24`. I used the [frozen inputs](../../results/explanations/), [recorded diagnostics](../../results/controls/clock_pizza.json) and [paired compiler records](../../results/paired/compiler/). No training, inference, execution of downloaded notebooks or agent scores from the new comparison enter this review. A saved plot can corroborate an extraction but cannot authenticate training or establish causal necessity.

## Which equations follow from the sources?

Write $\omega=2\pi k/p$, $x=\omega a$, $y=\omega b$, $s=(x+y)/2$, $u=(x-y)/2$, $t=\omega c$, $v=\cos u$, $e(z)=(\cos z,\sin z)$ and $C=\cos(2s-t)$. All angles here are in radians.

- **Clock.** Complex multiplication sends $e(x),e(y)$ to $e(x+y)$, whose scalar product with $e(t)$ is $C$. Use $\cos x\cos y-\sin x\sin y$ for the real part. [Nanda p. 4](https://arxiv.org/pdf/2301.05217v3#page=4) repeats the first input in the cosine product. [Table 1 and §4.2](https://arxiv.org/pdf/2301.05217v3#page=6) and [Zhong Eq. 1][Z3] give the correct identity. Positive amplitudes and nonzero frequencies modulo the odd prime 113 give a unique maximum at the correct answer for each term. Off-target contributions need not cancel to zero. A sparse sum of these cosines has zero mean across classes, so a positive correct logit even precludes zero at every other class.
- **Pizza.** $(e(x)+e(y))/2=v e(s)$. Recover the doubled direction with length $|v|$ for a logit $|v|C$. This agrees with [Zhong §§3.1–3.3][Z4] and [Appendix A][Z13]. The unscaled sum has twice this length. A single rectified linear unit (ReLU) gives $\max(z,0)$, while $\operatorname{ReLU}(z)+\operatorname{ReLU}(-z)=|z|$. Treat [Zhong Appendix L.2][Z26] as a sketch. It drops a factor of two and treats rectification as absolute value. Appendix A's difference of two absolute projections approximates a double-angle function. It is not an identity.
- **How a group of neurons can do it.** For $\sigma=\operatorname{sign}(v)$, the integral of $\operatorname{ReLU}(\sigma\cos(s+\phi))\cos(t+2\phi)$ over a full period is $\frac23 C$. Shift $\phi$ by $\pi$ for the negative sign. Then shift by $s$ and integrate $\cos z\cos(2z)$ from $-\pi/2$ to $\pi/2$. The odd term vanishes. Restoring $|v|$ gives the Pizza dependence up to scale. This verifies [Yip Eqs. 4–5][Y6] and [Appendix E][Y25]. The sign must come from $v$, since the sign test printed above Eq. 4 uses $|v|$ and always selects the same branch. Shifting the phase is exact under integration and need not preserve a finite weighted sum. The paper observes approximate phase doubling, with variation across seeds and a selected subset in [Appendix C][Y21]. Equal spacing and literal opposite pairs are sufficient design choices for an approximation, not universal properties of trained models.
- **Secondary frequencies.** The primary linear component of $\operatorname{ReLU}(z)=(z+|z|)/2$ integrates to zero against a second harmonic by orthogonality. The absolute component supplies the nonzero term. [Yip Appendix I p. 30][Y30] interchanges those integral values. The joint approximation on [p. 31][Y31] has envelope $A|v|+D\cos(2u)=A|v|+2Dv^2-D$. The printed expansion incorrectly squares $D$. A negative $D$ helps near $v=0$ and attenuates the envelope near $|v|=1$. The algebra agrees with [Zhong Appendix D][Z15] and [Yip §6][Y9]. It does not imply linear additivity of separate frequencies through a ReLU. [Yip Appendix F][Y27] treats joint inputs. Nonnegativity of its integrand factor $g$ alone cannot guarantee a positive second cosine coefficient, as $g(\theta)=1-\cos(2\theta)$ demonstrates.
- **Bounds.** In [Yip Eq. 13][Y7] and [Eqs. 23–24][Y29], integrating $|z|$ over $[l,r]$ gives $(r^2+l^2)/2$ if the interval straddles zero and $|r^2-l^2|/2$ otherwise. The printed branches are exchanged. The [notebook's `compute_error`][Yerr] uses the correct cases. [Appendix L][Y32] explicitly leaves a bound covering all model terms open. No such certificate transfers to these reconstructions.

## What was measured and what was supplied?

**Nanda.** The [main architecture](https://arxiv.org/pdf/2301.05217v3#page=3) and [checkpoint selection](../../src/vmi/targets.py) correspond to the [authors' notebook][Ncode] (`state_dicts[400]` for T-paper). The [original code](https://github.com/mechanistic-interpretability-grokking/progress-measures-paper/blob/23d2c64dd1f8a5ca65efaf27e15c2b2cd47dedf1/transformers.py#L229-L259) includes score scaling by $\sqrt{d_{\rm head}}$ in the denominator and both MLP biases, omitted from the [Appendix A display](https://arxiv.org/pdf/2301.05217v3#page=13). The notebook removes the equals-sign output and transposes the stored unembedding. Its neuron-to-logit map is $W_L=W_U W_{\rm out}$ in column-vector notation. The bias and residual path must be accounted for when predicting actual logits.

The [E-paper text](../../results/explanations/T-paper/E-paper/EXPLANATION.md) transcribes the [published attention table](https://arxiv.org/pdf/2301.05217v3#page=15). All eight signs are reversed relative to the paper's own saved head maps when attention to the first token is regressed on first-minus-second differences. The [measured E3 values](../../results/explanations/T-paper/E3/spec.json) agree with the saved maps to $10^{-5}$, including the fractions of variance explained. These fractions differ from Table 2 even after correcting the sign. The [notebook][Ncode] builds a grid in $(a,b)$ order and reshapes to rows $a$, columns $b$, yet labels the horizontal axis $a$ and vertical axis $b$. Transposition would reverse both signs. The origin of the table discrepancy remains uncertain. Preserve E-paper as an attributed historical stimulus.

Three other distinctions affect replication.

1. The ten [Table 1](https://arxiv.org/pdf/2301.05217v3#page=6) amplitudes agree to displayed precision after multiplying [`coef_unit_dir`][read] by $\sqrt{2}/p$. The raw input-grid wave has norm $p/\sqrt2$. The output wave in this projection is still normalized. Converting that wave to raw output units also requires $\sqrt{2/p}$. Neither the large E3 coefficients nor the Table 1 amplitudes are interchangeable with whole-logit fit coefficients.
2. [E3](../../results/explanations/T-paper/E3/spec.json) gives a [squared residual ratio][gm] of about 0.552%, hence a Frobenius norm ratio of about 7.43%. This does not reproduce the norm claim below 0.55% in [Nanda §4.2](https://arxiv.org/pdf/2301.05217v3#page=6). The [local fit][gm] also includes an intercept and reports whole-grid explained variance. Neither the published rounded percentage nor the few example fits establish that every term is large for every target.
3. The [notebook][Ncode] uses centered post-ReLU activations, four linear and four cross-input product terms per frequency. This excludes separate second harmonics of each token that an unrestricted quadratic could contain. The [local implementation](../../src/vmi/explainer/analysis.py) uses strict $>0.85$ as in the paper. The notebook keeps equality. Its saved histogram confirms the published 433 above threshold. Filtering key frequencies by a fraction of the largest combined sine/cosine norm is a [local choice][gm] for the qualitative criterion in [Appendix C.2](https://arxiv.org/pdf/2301.05217v3#page=18). Applying the activation threshold does not establish a neuron's exact preactivation or a common input phase.

**Historical contrast.** [E3](../../results/explanations/T0/E3/EXPLANATION.md) and [W-alg](../../results/explanations/T0/W-alg/EXPLANATION.md) share the cosine-sum input to rectification up to bias, scale and phase allocation. W-alg inherits both errors from the midpoint sketch and supplies a whole-grid **Clock** regression alongside its **Pizza** formula. For pure Pizza over all inputs and classes, projecting onto the Clock columns with the same distinct frequencies leaves an explained fraction $(E|v|)^2/E(v^2)$, about 0.811. This follows by orthogonality across classes and uniform differences. The [given 0.933](../../results/explanations/T0/W-alg/spec.json) concerns the actual target. It cannot describe that exact pure construction. Mixed circuits remain possible. In fact [Yip §6.1][Y9] and the [saved regressions][Yfit] both show a better whole-logit Clock fit and a better Pizza fit on the absolute path, though the stored and printed scores differ. Similarly [Zhong Table 2][Z6] normalizes isolated logits and predictions before comparing them. Its [saved notebook][Zcode] compares absolute-projection approximations and has different Pizza values. These are distinct from a least-squares fit to the intact model.

## Paired study and interpretation limits

The [prompt generator](../../src/vmi/paired/design.py) correctly describes the complex product and midpoint. The product construction can use $4xy=(x+y)^2-(x-y)^2$ with a piecewise linear approximation to the square. The [matched texts](../paired/matching.json) use common rounded amplitudes and counts. Since $E(v^2)=1/2$, the ideal Pizza logit variance is **half** the Clock variance at the same amplitudes across this grid. Equal construction parameters do not equate confidence or reconstruction difficulty.

The [formula test](../../tests/test_paired_replication.py) checks ideal logits via complex arithmetic. The [compiler](../../src/vmi/reference/compile.py) receives no head fits in either arm. Consequently it builds the same embedding, near-uniform attention and preactivations for a given target. The formula only changes the ridge readout and its factorization, which can also use the residual stream. The shared features extend through the MLP activation. Factoring the fitted readout changes the MLP output weights and bias as well as the unembedding. Thus the final residual stream can differ even with shared upstream features. Compare [Clock](../../results/paired/compiler/T0-clock.json) and [Pizza](../../results/paired/compiler/T0-pizza.json) at each site. All six [diagnostic records](../../results/paired/compiler/) have $q<0.4$.

[Zhong Definitions 4.1–4.2][Z7] measure mean gradient cosine and the mean within-difference standard deviation of correct logits divided by their global standard deviation. [Local code](../../src/vmi/analysis/clock_pizza.py) and the [authors' notebook][Zcode] agree on population standard deviations for nonconstant logits. Reversing the difference only permutes groups. Gradient sampling locally uses independent draws with replacement, while the notebook shuffles and takes a subset. Detaching the attention pattern changes the derivative. [Zhong §4.2][Z8] uses an all-ones matrix at attention rate zero. [Yip §2.2][Y3] writes half weights on the two number tokens. Zero query and key scores with three visible tokens instead imply thirds including the equals sign, consistent with the [Colab decomposition][Ysplit]. These conventions can differ by scale and a constant vector.

**Do not use $q$ alone to identify an algorithm.** Exact Clock has constant correct logits, so $q=0/0$. Adding the same input-dependent scalar to every class preserves all probabilities. Starting from exact Clock, adding $\cos(2\pi(a-b)/p)$ gives $q=0$, whereas adding $\cos(2\pi(a+b)/p)$ gives $q=1$ because 2 is invertible modulo 113. Tiny perturbations can thus determine this ratio. [Zhong §4.1.2][Z7] describes typical ranges. [Figure 7][Z9] fits separate labels with a different threshold on selected circular, accurate models, primarily at modulus 59. [Appendix I][Z21] also considers an equals sign.

Keep the registered check, flag undefined or nearly constant cases, and show a sensitivity analysis after subtracting the class mean per input. Report continuous diagnostics and separate fits for Clock, ideal Pizza and secondary terms, ideally with validation across held-out differences. Inspect attention and the linear versus absolute paths, then test predicted effects of intervening on those paths before claiming circuit recovery. A prompt effect remains interpretable under valid randomization and adherence accounting even when the implemented mechanisms cannot be distinguished.

## Reproduce the numerical checks without inference

From the repository root, save the [raw notebook][Nraw] to `logs/algorithm-sources/nanda-colab.ipynb`. Run this Python with NumPy. It only parses JSON. The cell indices refer to the pinned revision.

```python
import json
from pathlib import Path
import numpy as np

def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))

cells = load("logs/algorithm-sources/nanda-colab.ipynb")["cells"]
def traces(cell):
    mime = "application/vnd.plotly.v1+json"
    return next(o["data"][mime]["data"] for o in cells[cell]["outputs"]
                if mime in o.get("data", {}))

tp = Path("results/explanations/T-paper")
measured = load(tp / "E3/spec.json")
published = load(tp / "E-paper/spec.json")
p = 113
i = np.arange(p)
for heat, row, paper in zip(traces(84), measured["heads"], published["heads"], strict=True):
    z = np.asarray(heat["z"])
    w = 2*np.pi*row["freq"]/p
    x = np.exp(1j*w*i)
    d = x[:, None] - x[None, :]
    # The cosine and sine differences are orthogonal with squared norm p².
    a, b = np.mean(z*d).real, np.mean(z*d).imag
    fit = .5 + a*d.real + b*d.imag
    fve = 1 - np.mean((z-fit)**2)/np.var(z)
    print(row["head"], a, b, fve, paper["pattern_fve"])
    np.testing.assert_allclose([a,b,fve], [row["alpha"],row["beta"],row["pattern_fve"]],
                               rtol=0, atol=1e-5)
    assert a*paper["alpha"] < 0 and b*paper["beta"] < 0
print("clustered", np.sum(np.asarray(traces(88)[0]["x"]) > .85))
print("norm ratio", np.sqrt(measured["wl_residual_sq_frac"]))
print("Table 1 scale", [round(x["coef_unit_dir"]*np.sqrt(2)/p, 1)
                        for x in measured["readoff"]])
for path in sorted(Path("results/paired/compiler").glob("*.json")):
    row = load(path)
    print(path.stem, row["diagnostics"]["distance_irrelevance"], row["hs"])
g = np.abs(np.cos(np.pi*i/p))
print("pure Pizza projected onto Clock", g.mean()**2 / np.mean(g*g))
```

[Ncode]: https://github.com/mechanistic-interpretability-grokking/progress-measures-paper/blob/23d2c64dd1f8a5ca65efaf27e15c2b2cd47dedf1/Grokking_Analysis.ipynb
[Nraw]: https://raw.githubusercontent.com/mechanistic-interpretability-grokking/progress-measures-paper/23d2c64dd1f8a5ca65efaf27e15c2b2cd47dedf1/Grokking_Analysis.ipynb
[Zcode]: https://github.com/fjzzq2002/pizza/blob/4c7f2f31d215a51522b33f3ae2ef35f9c254ef6f/code/eval-main.ipynb
[read]: https://github.com/BurnyCoder/visualizing-grokking-modular-addition-in-transformer/blob/d52a8981cc4f491f65c56240694e17ccb2d076aa/src/grokviz/interventions.py#L237-L249
[gm]: https://github.com/BurnyCoder/visualizing-grokking-modular-addition-in-transformer/blob/d52a8981cc4f491f65c56240694e17ccb2d076aa/src/grokviz/metrics.py
[Z]: https://proceedings.neurips.cc/paper_files/paper/2023/file/56cbfbf49937a0873d451343ddc8c57d-Paper-Conference.pdf
[Z3]: https://proceedings.neurips.cc/paper_files/paper/2023/file/56cbfbf49937a0873d451343ddc8c57d-Paper-Conference.pdf#page=3
[Z4]: https://proceedings.neurips.cc/paper_files/paper/2023/file/56cbfbf49937a0873d451343ddc8c57d-Paper-Conference.pdf#page=4
[Z13]: https://proceedings.neurips.cc/paper_files/paper/2023/file/56cbfbf49937a0873d451343ddc8c57d-Paper-Conference.pdf#page=13
[Z26]: https://proceedings.neurips.cc/paper_files/paper/2023/file/56cbfbf49937a0873d451343ddc8c57d-Paper-Conference.pdf#page=26
[Z15]: https://proceedings.neurips.cc/paper_files/paper/2023/file/56cbfbf49937a0873d451343ddc8c57d-Paper-Conference.pdf#page=15
[Z6]: https://proceedings.neurips.cc/paper_files/paper/2023/file/56cbfbf49937a0873d451343ddc8c57d-Paper-Conference.pdf#page=6
[Z7]: https://proceedings.neurips.cc/paper_files/paper/2023/file/56cbfbf49937a0873d451343ddc8c57d-Paper-Conference.pdf#page=7
[Z8]: https://proceedings.neurips.cc/paper_files/paper/2023/file/56cbfbf49937a0873d451343ddc8c57d-Paper-Conference.pdf#page=8
[Z9]: https://proceedings.neurips.cc/paper_files/paper/2023/file/56cbfbf49937a0873d451343ddc8c57d-Paper-Conference.pdf#page=9
[Z21]: https://proceedings.neurips.cc/paper_files/paper/2023/file/56cbfbf49937a0873d451343ddc8c57d-Paper-Conference.pdf#page=21
[Y]: https://arxiv.org/pdf/2412.03773v1
[Y6]: https://arxiv.org/pdf/2412.03773v1#page=6
[Y25]: https://arxiv.org/pdf/2412.03773v1#page=25
[Y21]: https://arxiv.org/pdf/2412.03773v1#page=21
[Y30]: https://arxiv.org/pdf/2412.03773v1#page=30
[Y31]: https://arxiv.org/pdf/2412.03773v1#page=31
[Y9]: https://arxiv.org/pdf/2412.03773v1#page=9
[Y27]: https://arxiv.org/pdf/2412.03773v1#page=27
[Y7]: https://arxiv.org/pdf/2412.03773v1#page=7
[Y29]: https://arxiv.org/pdf/2412.03773v1#page=29
[Y32]: https://arxiv.org/pdf/2412.03773v1#page=32
[Y3]: https://arxiv.org/pdf/2412.03773v1#page=3
[Ycode]: https://colab.research.google.com/drive/1W4QAomLR1GEq1U8Rgo8rmar2f_ekF6pY
[Ysplit]: https://colab.research.google.com/drive/1W4QAomLR1GEq1U8Rgo8rmar2f_ekF6pY#scrollTo=Mkmn6lfGznIk
[Yfit]: https://colab.research.google.com/drive/1W4QAomLR1GEq1U8Rgo8rmar2f_ekF6pY#scrollTo=ZbvycMnfVLhf
[Yerr]: https://colab.research.google.com/drive/1W4QAomLR1GEq1U8Rgo8rmar2f_ekF6pY#scrollTo=C2WHf1VhPXW3
