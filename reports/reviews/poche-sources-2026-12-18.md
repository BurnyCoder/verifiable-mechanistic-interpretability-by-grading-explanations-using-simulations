# Can a simulator bypass an explanation?

Independent source and data check · 18 December 2026

**Finding.** [Poché et al. (2026)](https://arxiv.org/abs/2609.08585v2) provide evidence that a simulator can do well by exploiting knowledge of a familiar text classification task. They explicitly leave open how much the simulator uses the explanations. This distinction matters for the [README](../../README.md), [paper](../paper/paper.md), [literature review](../literature-review.md) and [state-of-the-art review](../state-of-the-art-review.md). Here the simulator knows the arithmetic rule and can use all task labels for feedback. The external study motivates a control for that route. It cannot determine which strategy any reconstruction agent actually used.

## Coverage and source discrepancy

I read the full [v2 paper, including appendices A–M](https://arxiv.org/pdf/2609.08585v2), inspected the authors' [published implementation](https://github.com/AntoninPoche/simulatability_shortcut/tree/8050e7a2fb687a9be72432e3f24b963548bd1a9a) at the branch linked in §3.2 and independently replayed Figure 18 from all four released score files. This was a conditional analysis of reported counts. I did not generate prompts, execute models or verify the upstream raw responses. The [release notes](https://github.com/AntoninPoche/simulatability_shortcut/blob/8050e7a2fb687a9be72432e3f24b963548bd1a9a/README.md) identify missing caches and raw generations.

**Use [Figure 18](https://arxiv.org/pdf/2609.08585v2#page=26) for the four-simulator comparison.** The accompanying Appendix K prose calls Gemma's C2 comparison nonsignificant. Panel (b) marks it significant, consistent with the recomputation below. The reference to Figure 17 in that paragraph points to distributions. Figure 18 plots the actual paired differences. These corrections matter when interpreting the selected concept method.

- With visible class names, the selected Vanilla SAE concept prompts C1–C3 improve agreement under the paper's tests for Qwen, Gemma and Phi. Llama has negative mean differences for all three and significant decreases for C2 and C3. C1 adds global concepts without examples. C2 adds them alongside labeled examples. C3 also includes local explanations for those examples.
- Among the four simulators, only Qwen shows a significant gain with the selected LIME attributions. Llama performs significantly worse with both LIME and the selected Qwen-generated rationales. The other simulators have no significant rationale gain. Generalizing from these representatives to all attribution or rationale methods would overstate [Appendices I–K](https://arxiv.org/pdf/2609.08585v2#page=22).
- The shortcut interpretation in [§4.3–4.4](https://arxiv.org/pdf/2609.08585v2#page=4) is a hypothesis. Agreement with the correct sentiment label can exceed agreement with the classifier by a large margin, especially for IMDB B1 and C1 in [Figures 20–23](https://arxiv.org/pdf/2609.08585v2#page=28). The generalization to near-perfect gold agreement across **all** IMDB prompt types in §4.4 is too broad. See Llama C2 in Figure 22. Small gains can also arise from uninformative explanations. The authors flag familiar tasks, simulator scale and prior exposure in [Limitations](https://arxiv.org/pdf/2609.08585v2#page=7).
- [Anonymized classes](https://arxiv.org/pdf/2609.08585v2#page=32) create a separate failure mode. The authors' [classes-as-concepts code](https://github.com/AntoninPoche/simulatability_shortcut/blob/8050e7a2fb687a9be72432e3f24b963548bd1a9a/utils/concepts.py#L634-L670) assigns class names to concepts and identity matrices to importances. [The prompt code](https://github.com/AntoninPoche/simulatability_shortcut/blob/8050e7a2fb687a9be72432e3f24b963548bd1a9a/utils/consim.py#L428-L450) replaces class names while retaining concept descriptors. This reveals the hidden label mapping. The local arithmetic task has public class identities and a known task rule.

## Numerical replay

[Appendix E.4](https://arxiv.org/pdf/2609.08585v2#page=15) and [scoring code](https://github.com/AntoninPoche/simulatability_shortcut/blob/8050e7a2fb687a9be72432e3f24b963548bd1a9a/utils/scoring.py) use agreement with task-model predictions among valid responses. A prompt group needs at least 14 of 20 valid outputs. [Preprocessing](https://github.com/AntoninPoche/simulatability_shortcut/blob/8050e7a2fb687a9be72432e3f24b963548bd1a9a/utils/analysis.py) restricts GoEmotions to three-class subsets, averages duplicate keys and averages five consecutive seeds per group. [The family notebook](https://github.com/AntoninPoche/simulatability_shortcut/blob/8050e7a2fb687a9be72432e3f24b963548bd1a9a/notebooks/5_compare_families.ipynb) uses [selected methods](https://github.com/AntoninPoche/simulatability_shortcut/blob/8050e7a2fb687a9be72432e3f24b963548bd1a9a/scripts/extract_best_prompts.py#L43-L46), averaging baseline copies first within each family, then across families. C1 uses the task-only B1 baseline. All other contrasts use B2, which also supplies example inputs and predictions.

Each row below gives the mean and sample standard deviation of 100 paired differences in agreement fractions, with [two-sided one-sample t-tests of the differences](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.ttest_1samp.html) and [Holm adjustment](https://stat.ethz.ch/R-manual/R-devel/library/stats/html/p.adjust.html) over five tests per simulator, as in the [plotting code](https://github.com/AntoninPoche/simulatability_shortcut/blob/8050e7a2fb687a9be72432e3f24b963548bd1a9a/utils/plot.py). The error bars in Figure 18 show a standard deviation. They cannot be read as confidence intervals. A1 denotes LIME and R1 denotes Qwen3.5-2B rationales. The final column is a post hoc sensitivity check that assigns equal weight to each dataset.

| Simulator | Prompt | Mean difference | SD | Holm p | Equal dataset weights |
|---|---|---:|---:|---:|---:|
| gemma-4-12B-it | A1 | 0.00405 | 0.03055 | 0.3764 | 0.00554 |
| gemma-4-12B-it | C1 | 0.02285 | 0.04382 | 0.000005056 | 0.02319 |
| gemma-4-12B-it | C2 | 0.00992 | 0.03486 | 0.02156 | 0.01170 |
| gemma-4-12B-it | C3 | 0.01106 | 0.04194 | 0.02911 | 0.01190 |
| gemma-4-12B-it | R1 | -0.00127 | 0.02322 | 0.5848 | -0.00200 |
| Llama-3.1-8B-Instruct | A1 | -0.09241 | 0.07362 | 1.723e-21 | -0.09299 |
| Llama-3.1-8B-Instruct | C1 | -0.02073 | 0.10855 | 0.05908 | -0.04826 |
| Llama-3.1-8B-Instruct | C2 | -0.04981 | 0.06520 | 2.827e-11 | -0.05679 |
| Llama-3.1-8B-Instruct | C3 | -0.09955 | 0.10102 | 6.813e-16 | -0.11427 |
| Llama-3.1-8B-Instruct | R1 | -0.05352 | 0.04449 | 1.774e-20 | -0.05761 |
| phi-4 | A1 | 0.00342 | 0.02768 | 0.2190 | 0.00367 |
| phi-4 | C1 | 0.02529 | 0.07339 | 0.002540 | 0.01591 |
| phi-4 | C2 | 0.01573 | 0.04458 | 0.002540 | 0.01155 |
| phi-4 | C3 | 0.02103 | 0.05340 | 0.0007635 | 0.01455 |
| phi-4 | R1 | 0.00491 | 0.02442 | 0.09392 | 0.00270 |
| Qwen3.5-9B | A1 | 0.00846 | 0.02654 | 0.003864 | 0.00977 |
| Qwen3.5-9B | C1 | 0.02184 | 0.06463 | 0.003120 | 0.02192 |
| Qwen3.5-9B | C2 | 0.01626 | 0.03192 | 0.000008443 | 0.01531 |
| Qwen3.5-9B | C3 | 0.02036 | 0.04014 | 0.000008443 | 0.01981 |
| Qwen3.5-9B | R1 | -0.00564 | 0.02950 | 0.05862 | -0.00540 |

Equal weighting at the dataset level leaves the directions unchanged here. Each mean in the primary comparison weights four BIOS subsets, two GoEmotions subsets and one setting per other dataset. The 100 paired cells share datasets, task models and evaluation protocols. Disjoint groups of seed labels do not imply disjoint samples. The calculations reproduce the authors' test under their assumptions. They do not establish population-level significance across independent tasks. Prompt and method selection on Qwen results introduces further uncertainty beyond the within-simulator Holm adjustment.

## Implication for this study

The [historical task](../../sandbox_template/TASK.md) asks for high task accuracy during development. [The self-test](../../sandbox_template/selftest.py) evaluates every pair, prints accuracy, mean correct-class probability and example errors. [The reference code](../../sandbox_template/forward.py) makes the arithmetic labels directly computable. Optimizing to those public labels is a potential shortcut to the answer, even when the target's private scores and activations remain hidden. Use task accuracy as an in-domain diagnostic. Report the no-explanation and wrong-algorithm controls alongside target-specific KL and hidden-state comparisons. The [matched prompt design](../paired/preregistration.md) targets a contrast between descriptions conditional on shared feedback. Identifying reliance on feedback itself would require a distinct randomized manipulation, such as a factorial control with and without task-label self-testing and explicit attention to whether agents can reconstruct labels independently.

## Reproduction code

Download the four `consim_*.csv` files from the [pinned data directory](https://github.com/AntoninPoche/simulatability_shortcut/tree/8050e7a2fb687a9be72432e3f24b963548bd1a9a/data) into `logs/alignment-sources/` and run this Python snippet in the project environment at the repository root. It uses only the score CSVs, the standard library and SciPy. It prints the file, prompt, paired mean, paired SD, adjusted p-value and dataset-weighted mean in order of raw p-value within each file.

```python
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev
import csv
import json
from scipy.stats import ttest_1samp

def collapse(values, key):
    groups = defaultdict(list)
    for k, x in values.items():
        groups[key(k)].append(x)
    return {k: mean(v) for k, v in groups.items()}

methods = {"A1": "lime", "R1": "Qwen/Qwen3.5-2B",
           "C1": "VanillaSAE", "C2": "VanillaSAE", "C3": "VanillaSAE",
           "B1": "baseline", "B2": "baseline"}
sources = sorted(Path("logs/alignment-sources").glob("consim_*.csv"))
assert len(sources) == 4
for path in sources:
    groups = defaultdict(list)
    with path.open(encoding="utf-8") as file:
        for r in csv.DictReader(file):
            ds, sub, p = r["dataset"], r["classes_subset"], r["prompt_type"]
            spec, interp = r["specification"], r["interpretation"]
            if spec not in {"new_consim", "rationales", "attributions"}:
                continue
            if ds == "GE" and len(json.loads(sub)) != 3:
                continue
            if methods.get(p) != r["method"] or (p.startswith("C") and interp != "topk"):
                continue
            n, v, c = (int(r[k]) for k in ("num_expected", "num_valid", "num_correct"))
            assert n == 20 and 0 <= c <= v <= n
            if v < 14:
                assert not r["score"]
                continue
            assert abs(float(r["score"]) - c/v) < 1e-12
            key = (ds, r["model"], sub, p, spec, interp, int(r["seed"]))
            groups[key].append(c/v)
    seeds = {k: mean(v) for k, v in groups.items()}
    buckets = collapse(seeds, lambda k: k[:-1] + (k[-1]//5,))
    families = collapse(buckets, lambda k: k[:5] + k[-1:])
    scores = collapse(families, lambda k: k[:4] + k[-1:])
    effects = {}
    for p in ("C1", "C2", "C3", "A1", "R1"):
        b = "B1" if p == "C1" else "B2"
        diff = {(d,m,s,g): v - scores[d,m,s,b,g]
                for (d,m,s,t,g),v in scores.items() if t == p}
        assert len(diff) == 100
        effects[p] = (ttest_1samp(list(diff.values()), 0).pvalue,
                      mean(diff.values()), stdev(diff.values()),
                      mean(collapse(diff, lambda k: k[0]).values()))
    adjusted = 0
    for i, (p, (raw, effect, sd, balanced)) in enumerate(sorted(effects.items(), key=lambda x:x[1][0])):
        adjusted = min(1, max(adjusted, (5-i)*raw))
        print(path.name, p, *(f"{x:.7g}" for x in (effect, sd, adjusted, balanced)))
```
