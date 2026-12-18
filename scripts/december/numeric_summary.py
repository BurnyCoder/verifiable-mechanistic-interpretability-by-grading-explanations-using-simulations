"""Rebuild the numerical referee report from the replay outputs alone. No model execution."""

from collections import defaultdict
import json
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/december"
REVIEW = ROOT / "reports/reviews/numerics-2026-12-18.md"
LEVELS = ("E0", "E1", "E2", "E3", "E4", "W-freq", "W-role", "W-alg", "W-scramble")


def read(name):
    """Prevent accidentally calculating summary values from partial progress."""
    return json.loads((OUT/f"numeric_{name}.json").read_bytes())


def summarize():
    """Compute every displayed difference from the archived checks, including explicit nulls."""
    p, c, t, info, sources = map(read, ("panel", "controls", "trajectory", "provenance", "sources"))
    links = [f"[{family}](https://huggingface.co/{repo}/tree/{pin})" for family, (repo, pin) in sources["pins"].items()]
    agents = [r for r in p["rows"] if r["kind"] == "agent"]
    live = [r for r in agents if r["target"] != "dev"]
    compilers = [r for r in p["rows"] if r["kind"] == "compiler"]
    refs = [r for r in p["rows"] if r["kind"] not in ("agent", "compiler")]
    groups = {"Reported builds": live, "Development builds": [r for r in agents if r["target"] == "dev"],
              "Compiler builds": compilers, "Other references": refs, "Planted mechanism": c["planted"]}
    table, diagnostics = [], defaultdict(list)
    for label, rows in groups.items():
        table.append(f"| {label} | {len(rows)} | {max(r['errors']['hs'] for r in rows):.3g} | "
                     f"{max(r['errors']['kl_out'] for r in rows):.3g} |")
    for r in p["rows"]+list(p["targets"].values()):
        for field, difference in r["errors"].items():
            diagnostics[field].append(difference)
    checks = []
    for field, differences in sorted(diagnostics.items()):
        valid = [x for x in differences if x is not None]
        checks.append(f"| {field} | {len(valid)} | {len(differences)-len(valid)} | "
                      f"{max(valid):.3g} | {sum(x>info['absolute_tolerance'] for x in valid)} |")
    wrong = [v for r in c["wrong"] for v in r["errors"].values()]
    panel = [r for r in live if r["name"].startswith(("main__", "controls__")) and r["target"]=="T0"]
    rows = []
    for lv in LEVELS:
        cohort = [r for r in panel if r["name"].split("__")[2]==lv]
        hs, grouped, kl, grouped_kl = [mean(values) for values in zip(*[
            (r["scores"]["hs"], r["unordered_hs"], r["scores"]["stitching_kl"], r["unordered_stitching_kl"])
            for r in cohort])]
        rows.append(f"| {lv} | {len(cohort)} | {hs:.6f} | {grouped:.6f} | {grouped-hs:+.6f} | {kl:.6g} | {grouped_kl:.6g} |")
    primary = [r["rho"] for k, r in t["summary"].items() if k.startswith(("main__T0__E3__", "main__T0__E4__"))]
    other = [r["rho"] for k, r in t["summary"].items() if not k.startswith(("main__T0__E3__", "main__T0__E4__"))]
    case = p["ridge_counterexample"]
    n = len(t["rows"])
    fourier = []
    for label, target in p["targets"].items():
        fit = target["explainer"]
        rows_used = fit["neurons"]
        fourier.append(f"| {label} | {rows_used['dominant_frequency_matches']} / {rows_used['rows']} | "
                       f"{'yes' if fit['counts_match'] else 'no'} | "
                       f"{max(rows_used['max_complex_coefficient_error'].values()):.3g} | "
                       f"{fit['max_logit_amplitude_error']:.3g} | "
                       f"{max(r['coefficient_error'] for r in fit['heads']):.3g} | "
                       f"{max(r['coef_relative_error'] for r in fit['readout']):.3g} |")
    all_grouped = [r for r in p["rows"] if "unordered_hs" in r]
    max_cal_error = max(r["errors"].get("calibrated_kl", 0) for r in p["rows"])
    prefix = f"https://github.com/BurnyCoder/verifiable-mechanistic-interpretability-by-grading-explanations-using-simulations/tree/{info['config']['base']}/results"
    return f"""# Independent numerical review · 18 December 2026

## What survives regrading

The replay compares [frozen grades]({prefix}) with a separate implementation of the
[network](../../sandbox_template/ARCHITECTURE.md) and [protocol](../preregistration.md).
The table gives maximum absolute differences over all {len(p["rows"])} panel comparisons
and {len(c["planted"])} planted snapshots. Each comparison uses all 113² ordered inputs.
Development runs stay separate from the reported cohort. A documented missing development
submission receives the protocol zero model. A missing successful archive stops the replay.
The [source check](../../results/december/numeric_sources.json) matched {sources["matched"]} of
{sources["checked"]} input files to pinned public LFS hashes or Git blob identifiers
({", ".join(links)}). This supports reproduction from specific checkpoints. It does
not guarantee the same weights after retraining. The earlier training attempt with the same
initialization and split seeds yielded a different T0 frequency set
([reproduction check](../../results/training/reproduction_check.json)).

| Comparison | n | HS error | KL error in nats |
|---|---:|---:|---:|
{chr(10).join(table)}

## Explanation fidelity

The [Fourier cross-check](../../scripts/december/numeric_fourier.py) uses complex transforms of the
unrounded float64 recomputation. For neuron fits, compare complex coefficients including
amplitude and phase to avoid angle discontinuities at a full turn. The original explainer
loaded single-precision checkpoints before computing the activation statistics. Differences
include forward precision and the precision of angle arithmetic. The cluster column checks
the reported neuron counts per key frequency. Readout errors are relative to the archived
coefficient, while the other errors are absolute. Each column gives the maximum per target.

| Target | Dominant frequencies matched | Counts matched | Neuron coefficients | Logit amplitudes | Attention coefficients | Readout relative error |
|---|---:|---|---:|---:|---:|---:|
{chr(10).join(fourier)}

The check evaluates fidelity to the measured summaries. Calling every stage of a model a
literal implementation of the stated frequency set goes beyond these data.
The compiler fits its own readout to an aggregate logit formula and omits the per-neuron
output phases and gains supplied in the E4 table. At E2 it also uses the supplied cross-entropy
to choose a logit scale. Thus E1 and E2 differ in multiple inputs to reconstruction
([compiler](../../src/vmi/reference/compile.py), [E2 prompt](../../results/explanations/T0/E2/EXPLANATION.md)).

## Contrasts against other targets and checkpoints

H7 covers {len(wrong)} comparisons with other targets. The maximum HS discrepancy was
{max(wrong):.3g}. H8 includes {len(primary)} E3/E4 builds and {len(other)} negative controls over all
{n} checkpoints. The largest HS discrepancy was {max(v["max_hs_error"] for v in t["summary"].values()):.3g}
and the maximum difference in Spearman correlation was {max(v["rho_error"] for v in t["summary"].values()):.3g}.
The E3/E4 correlations had minimum {min(primary):.6f} and median {median(primary):.6f}.
Control correlations ranged from {min(other):.6f} to {max(other):.6f}.
These comparisons concern a single training trajectory. Its adjacent checkpoints provide
dependent observations, and the final network defines the frequency set used in restricted loss.

## Leakage and interpretation

The registered five folds split ordered rows. A post-hoc check assigns each unordered pair
and both of its orders to a single fold, keeping all diagonal pairs once. It uses NumPy
default_rng(0) on upper-triangle pair IDs. The table gives means across the {len(panel)}
main and control builds for T0. The largest change in individual HS was
{max(abs(r['unordered_hs']-r['scores']['hs']) for r in panel):.6g}.
Across the broader set of {len(all_grouped)} T0 comparisons including reference models
and ablations it was {max(abs(r['unordered_hs']-r['scores']['hs']) for r in all_grouped):.6g}.
The holdout concerns **alignment fitting only**. Explainer statistics and agent self-tests
used the entire grid. This check provides no evidence of transfer to unseen tasks or moduli.

| Prompt | Builds | Ordered HS | Grouped HS | Change | Ordered stitching KL | Grouped stitching KL |
|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(rows)}

HS measures linear predictability. Similar scores can occur for different
computations. To test whether identical column spaces imply identical stitching predictions,
we shrank one of two orthogonal predictors by a factor of 10,000. The column space stayed
fixed. The signal multiplier changed from {case['ordinary_shrinkage_factor']:.9g} to
{case['rescaled_shrinkage_factor']:.9g} under the registered relative ridge penalty.
The KL between the resulting two-class predictions was {case['kl_between_predictions']:.6g} nats
in this synthetic example. This refutes the exact invariance claim for ridge regression.
Ordinary least squares has different invariances, as discussed by
[Kornblith et al., §4](https://proceedings.mlr.press/v97/kornblith19a/kornblith19a.pdf).

## Precision and secondary measurements

The [pinned iterator](https://github.com/BurnyCoder/visualizing-grokking-modular-addition-in-transformer/blob/d52a8981cc4f491f65c56240694e17ccb2d076aa/src/grokviz/runstore.py#L101-L108)
reuses one model object. The first historical restricted loss was evaluated before grading
promoted that object to float64. Its saved value was {t["first_loss_saved"]:.15g}, versus
{t["first_loss_fp32"]:.15g} with an independent float32 forward pass and
{t["rows"][0]["restricted_loss"]:.15g} with float64. The maximum absolute discrepancy for
the full loss sequence was {t["max_loss_error"]:.3g}. Loading the first, midpoint and last
checkpoints in reverse order changed float64 losses by at most {t["order_error"]:.3g}.
[The production path](../../src/vmi/nonagent.py) now casts before measuring any checkpoint.

The following inventory includes targets, builds and references where a saved field exists.
Absolute discrepancies over {info["absolute_tolerance"]:g} are flagged for inspection.
A missing finite reference is counted separately. Numerical scale parameters can vary
when many scales give practically indistinguishable KL. The largest error in minimized KL
itself was {max_cal_error:.3g} nats. The bounded scalar optimizer and the stored golden-section
search need not select the same scale, especially on an exactly constant objective.
Matched-neuron scores use maximum
weight one-to-one assignment among live target neurons. Clock/Pizza diagnostics use
the raw correct logit and analytic gradients through the attention and value paths
following [Zhong et al., §4](https://arxiv.org/abs/2306.17844). Treat the typical ranges
as descriptive, particularly for nearly constant or inaccurate outputs.

| Field | Compared | Nonfinite historical | Max absolute error | Above tolerance |
|---|---:|---:|---:|---:|
{chr(10).join(checks)}

## Reproduction

Use the project's locked environment and a full Git checkout containing
`{info["config"]["base"]}`. The [input loader](../../scripts/december/numeric_inputs.py)
accepts local archives in the documented directory layout or a downloaded model export in
`hf_export` alongside `data`. The latter contains the original target runs and the pinned
paper checkpoint. Development-only and compiler artifacts are required for full coverage.
The [calculation](../../scripts/december/numeric_metrics.py) uses a final-token-only
forward pass, real Fourier transforms on weights and a projection by sum residue equivalent
to retaining the paired sum frequencies of [Nanda et al., §5.1](https://arxiv.org/pdf/2301.05217).
It aggregates training-fold scatter and solves positive-definite systems by Cholesky
factorization. [Unit tests](../../tests/test_december_numeric.py) cross-check against an
augmented least-squares system. The numerical replay performs no training or API calls.
Only the separate provenance check queries public model metadata.

```powershell
uv run --frozen python -m scripts.december.numeric_regrade --archive D:/AI/vmi-sim --device cuda
uv run --frozen python -m scripts.december.numeric_sources --archive D:/AI/vmi-sim
uv run --frozen python -m scripts.december.numeric_summary
```

The first command resumes from a progress file after interruption and also supports
`--device cpu`. [Provenance](../../results/december/numeric_provenance.json) records
{info["archive_files"]} file digests and the execution environment.
[Panel](../../results/december/numeric_panel.json) · [Controls](../../results/december/numeric_controls.json)
· [Trajectories](../../results/december/numeric_trajectory.json).
"""


if __name__ == "__main__":
    REVIEW.write_text(summarize(), encoding="utf-8", newline="\n")
