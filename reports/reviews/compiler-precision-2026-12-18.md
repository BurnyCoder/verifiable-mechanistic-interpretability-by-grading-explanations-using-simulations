# Does extra numerical precision affect the compiler?

Independent post hoc sensitivity analysis · 18 December 2026

Using the rounded inputs changed hidden-state similarity (HS) by at most 0.00393 and mean output KL by at most 1.41e-05 nats in the tested cases. The largest absolute changes in task accuracy and target argmax agreement were 0 and 0 respectively. These results concern one deterministic construction on fixed inputs. They cannot establish equivalence of the agent's and compiler's information or predict what an agent would do with additional precision.

[Saved scores, file hashes, omitted fields and site breakdowns](../../results/december/compiler_precision.json) · [Calculation](../../scripts/december/compiler_precision.py) · [Original stimuli](https://github.com/BurnyCoder/verifiable-mechanistic-interpretability-by-grading-explanations-using-simulations/tree/9400965cce4dbb2e251f43b2faff1026c7b9878c/results/explanations)

## Paired arithmetic differences

Full uses the archived JSON. Rendered uses the archived Markdown and, for E4, the original CSV. Every difference is rendered minus full. Higher HS and lower KL are better. Accuracy is a fraction. The [grader](../../src/vmi/grader/score.py) uses the entire ordered input grid, the original five folds and no secondary metrics. The largest absolute discrepancies between full precision and the [historical compiler grades](../../results/compiler) were 1.26e-08 HS and 5.42e-11 nats. There is one construction per input and no sampling model for a population of targets, so these comparisons carry no sampling intervals or hypothesis tests.

| Target | Level | Full HS | Rendered HS | ΔHS | Full KL | Rendered KL | ΔKL | Δaccuracy |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| T0 | E3 | 0.92662292 | 0.93031704 | +0.00369 | 0.0004248562 | 0.0004290238 | +4.17e-06 | +0 |
| T0 | E4 | 0.95181006 | 0.95174764 | -6.24e-05 | 0.009897819 | 0.009883709 | -1.41e-05 | +0 |
| T1 | E3 | 0.98392622 | 0.98391608 | -1.01e-05 | 1.254997e-06 | 1.27106e-06 | +1.61e-08 | +0 |
| T1 | E4 | 0.99237504 | 0.99237333 | -1.71e-06 | 2.192769e-07 | 2.180794e-07 | -1.2e-09 | +0 |
| T2 | E3 | 0.78298504 | 0.78691204 | +0.00393 | 4.573511e-06 | 4.620637e-06 | +4.71e-08 | +0 |
| T2 | E4 | 0.91040611 | 0.91349138 | +0.00309 | 6.97843e-05 | 5.915316e-05 | -1.06e-05 | +0 |
| T-new | E3 | 0.96952425 | 0.96954607 | +2.18e-05 | 8.335795e-06 | 8.443865e-06 | +1.08e-07 | +0 |
| T-new | E4 | 0.98262780 | 0.98298913 | +0.000361 | 2.537562e-05 | 2.387974e-05 | -1.5e-06 | +0 |
| T-paper | E3 | 0.86684342 | 0.86676273 | -8.07e-05 | 6.190599e-06 | 6.13535e-06 | -5.52e-08 | +0 |
| T-paper | E4 | 0.98338739 | 0.98346564 | +7.82e-05 | 7.575675e-05 | 7.503023e-05 | -7.27e-07 | +0 |

## Information available to this construction

The [renderer](../../src/vmi/explainer/render.py) prints three significant digits for logit amplitudes and the two attention coefficients per head. The E4 file uses four significant digits for each finite floating-point column, including phase angles in degrees. Frequencies, counts and indices are integers. I checked the archived files against the renderer, then read the rounded coefficients from the original files. The printed figures cannot uniquely recover their unrounded values. No additional precision was inferred. The standard E3 and E4 prompts contain all numerical fields used on these compiler paths at the stated precision. Other format ablations, false explanations, development runs and the separate paired experiment fall outside this comparison.

The [compiler](../../src/vmi/reference/compile.py) uses head order, frequency and two attention coefficients, plus the key frequencies and logit amplitudes. Supplied amplitudes disable the loss-based scale search. The compiler ignores embedding norms, head fit diagnostics, attention to the equals token, readout regression summaries and E4 head-output norms. Extra E4 head diagnostics in JSON such as `linear_E` have no identical text field. The compiler also omits those diagnostics. Removing unused fields together left all compiled arrays exactly equal on these inputs.

E3 uses cluster sizes and a deterministic phase grid. E4 replaces that step with a ridge fit to preactivation functions from the neuron table. It uses neuron index, frequency, bias and four amplitude–phase pairs. For frequencies absent from the key set the desired preactivation is just the bias. The affected neuron indices were T1 [99, 171, 199, 209, 237, 349]. The compiler ignores `pre_fit_fve`, `out_amp`, `out_phase` and `out_fit_fve`. It refits the output mapping by ridge regression and a truncated singular value decomposition. Even a small rounding effect would leave open whether those discarded details could improve a different construction. This test isolates input precision within the compiler, including its fixed design choices.

## Reproduction

Run `uv run --frozen python -m scripts.december.compiler_precision --archive PATH` from the repository root with [the local checkpoint layout](../../scripts/december/numeric_inputs.py) under PATH. The input revision must be present in Git history. Run `uv run --frozen python -m scripts.december.compiler_precision --report` to rebuild this report from saved evidence alone. The comparison never replaces a historical prompt, submission or grade.
