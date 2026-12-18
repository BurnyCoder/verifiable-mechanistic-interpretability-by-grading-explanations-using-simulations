"""Hold the compiler fixed and compare JSON precision with archived E3 and E4 inputs.

Run with `python -m scripts.december.compiler_precision --archive PATH`. The
`--report` path needs only saved scores. No agent or network client is used.
"""

import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import re
import subprocess
import tarfile

from vmi.config import D_MLP, N_HEADS, REPO_ROOT
from vmi.explainer.render import NEURON_COLUMNS, render

REVISION = "9400965cce4dbb2e251f43b2faff1026c7b9878c"
TARGETS = ("T0", "T1", "T2", "T-new", "T-paper")
RESULTS = REPO_ROOT / "results/december/compiler_precision.json"
REPORT = REPO_ROOT / "reports/reviews/compiler-precision-2026-12-18.md"
HEAD = ("freq", "alpha", "beta")
NEURON = ("neuron", "freq", "bias", "a_amp", "a_phase", "b_amp", "b_phase",
          "sum_amp", "sum_phase", "diff_amp", "diff_phase")
METRICS = ("hs", "kl_out", "accuracy", "argmax_agreement")


def frozen_inputs():
    """Use published files together from one immutable commit, including the actual stimuli."""
    data = subprocess.check_output(
        ["git", "archive", "--format=tar", REVISION, "results/explanations", "results/compiler"], cwd=REPO_ROOT)
    cases = {}
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:") as archive:
        def read(name):
            return archive.extractfile("results/" + name).read().decode("utf-8").replace("\r\n", "\n")

        for target in TARGETS:
            for level in ("E3", "E4"):
                base = f"explanations/{target}/{level}/"
                cases[target, level] = (
                    json.loads(read(base + "spec.json")), read(base + "EXPLANATION.md"),
                    read(base + "neurons.csv") if level == "E4" else "",
                    json.loads(read(f"compiler/{target}/{level}.json")),
                )
    return cases


def consumed(spec):
    """Project onto fields used by compile_spec's Clock path with supplied amplitudes."""
    out = {k: spec[k] for k in ("algorithm", "embed_freqs", "mlp_freqs", "logit_amplitudes")}
    out["heads"] = [{k: row[k] for k in HEAD} for row in spec["heads"]]
    if spec.get("neurons"):
        out["neurons"] = [{k: row[k] for k in NEURON} for row in spec["neurons"]]
    else:
        out["neuron_clusters"] = spec["neuron_clusters"]
    return out


def constant_rows(spec):
    """For these rows the compiler targets bias alone because the frequency is outside the key set."""
    return [r["neuron"] for r in spec.get("neurons", []) if r["freq"] not in spec["mlp_freqs"]]


def visible_spec(spec, prose, csv_text):
    """Recover every used input directly from archived bytes, with no silent JSON fallback."""
    # The renderer is only a check. Build the alternative from the original Markdown and CSV below.
    expected, extras = render(spec)
    if prose != expected or csv_text != extras.get("neurons.csv", ""):
        raise ValueError("Archived explanation, table and JSON disagree")
    if '## Algorithm ("Fourier multiplication")' not in prose:
        raise ValueError("Expected the historical Clock description")
    freqs = [int(x) for x in re.search(r"Key frequencies: k ∈ \{([^}]+)\}", prose)[1].split(", ")]
    amps = re.findall(r"^\| (\d+) \| ([^ |]+) \|$", prose, re.M)
    heads = re.findall(r"^\| (\d+) \| (\d+) \| (\S+) \| (\S+) \| \S+ \| \S+ \|$", prose, re.M)
    if [int(a[0]) for a in amps] != freqs or [int(h[0]) for h in heads] != list(range(N_HEADS)):
        raise ValueError("Incomplete amplitude or head table")
    out = {
        "algorithm": "clock", "embed_freqs": freqs, "mlp_freqs": freqs,
        "logit_amplitudes": {k: float(a) for k, a in amps},
        "heads": [{"freq": int(k), "alpha": float(a), "beta": float(b)} for _, k, a, b in heads],
    }
    if csv_text:
        table = csv.DictReader(io.StringIO(csv_text))
        if table.fieldnames != NEURON_COLUMNS:
            raise ValueError("Wrong E4 columns")
        out["neurons"] = [{k: int(r[k]) if k in ("neuron", "freq") else float(r[k]) for k in NEURON}
                          for r in table]
        if [r["neuron"] for r in out["neurons"]] != list(range(D_MLP)):
            raise ValueError("Incomplete or duplicated E4 neuron table")
    else:
        clusters = re.search(r"Neurons per frequency: ([^;]+);", prose)[1]
        out["neuron_clusters"] = {k: int(n) for k, n in re.findall(r"k=(\d+): (\d+)", clusters)}
        if list(map(int, out["neuron_clusters"])) != freqs:
            raise ValueError("Incomplete neuron counts")
    return out


def evaluate(archive_root):
    """Run the same grade_models code on both deterministic constructions, serially."""
    # https://docs.pytorch.org/docs/stable/notes/randomness.html
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    os.environ["OPENBLAS_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = "1"
    import numpy as np
    import torch

    from vmi import weights
    from vmi.grader.score import device, grade_models
    from vmi.reference.compile import compile_spec
    from .numeric_inputs import Archive

    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    archive = Archive(archive_root)
    cases = frozen_inputs()
    visible = {key: visible_spec(*case[:3]) for key, case in cases.items()}
    rows = []
    for name in TARGETS:
        target = weights.to_model(weights.validate(archive.target(name)))
        for level in ("E3", "E4"):
            print(f"Comparing {name}/{level}", flush=True)
            spec, text, table, historical = cases[name, level]
            rounded = visible[name, level]
            exact_arrays = compile_spec(spec)
            # Dropping unused fields should leave every compiled tensor unchanged.
            reduced_arrays = compile_spec(consumed(spec))
            if not all(np.array_equal(a, reduced_arrays[k]) for k, a in exact_arrays.items()):
                raise ValueError(f"Unaccounted compiler inputs for {name}/{level}")

            def grade(arrays):
                return grade_models(target, weights.to_model(weights.validate(arrays)), secondary=False)

            full = grade(exact_arrays)
            public = grade(compile_spec(rounded))
            rows.append({
                "target": name, "level": level, "full": full, "rendered": public,
                "delta_rendered_minus_full": {m: public[m] - full[m] for m in METRICS},
                "delta_full_minus_archived": {m: full[m] - historical[m] for m in METRICS},
                "omitted_fields_exact_array_equality": True,
                "ignored_top_level": sorted(spec.keys() - rounded.keys()),
                "ignored_head_fields": sorted(spec["heads"][0].keys() - set(HEAD)),
                "ignored_neuron_fields": sorted(set(NEURON_COLUMNS) - set(NEURON)) if table else [],
                "bias_only_rows": constant_rows(rounded),
                "markdown_sha256_lf": hashlib.sha256(text.encode()).hexdigest(),
                "csv_sha256_lf": hashlib.sha256(table.encode()).hexdigest() if table else None,
            })
    return {"revision": REVISION, "target_hashes": archive.sha, "device": str(device()),
            "numpy": np.__version__, "torch": torch.__version__, "rows": rows}


def write_report():
    """Regenerate just the report from saved evidence without loading a model."""
    data = json.loads(RESULTS.read_text(encoding="utf-8"))
    rows = data["rows"]
    if [(r["target"], r["level"]) for r in rows] != [(n, l) for n in TARGETS for l in ("E3", "E4")]:
        raise ValueError("Incomplete or duplicate compiler panel")
    lines = []
    for r in rows:
        a, b, d = r["full"], r["rendered"], r["delta_rendered_minus_full"]
        lines.append(f"| {r['target']} | {r['level']} | {a['hs']:.8f} | {b['hs']:.8f} | {d['hs']:+.3g} | "
                     f"{a['kl_out']:.7g} | {b['kl_out']:.7g} | {d['kl_out']:+.3g} | {d['accuracy']:+.3g} |")
    table = "\n".join(lines)
    maximum = {k: max(abs(r["delta_rendered_minus_full"][k]) for r in rows) for k in METRICS}
    replay = {k: max(abs(r["delta_full_minus_archived"][k]) for r in rows) for k in METRICS}
    exceptions = ", ".join(f"{r['target']} {r['bias_only_rows']}" for r in rows if r["bias_only_rows"])
    report = f"""# Does extra numerical precision affect the compiler?

Independent post hoc sensitivity analysis · 18 December 2026

Using the rounded inputs changed hidden-state similarity (HS) by at most {maximum['hs']:.3g} and mean output KL by at most {maximum['kl_out']:.3g} nats in the tested cases. The largest absolute changes in task accuracy and target argmax agreement were {maximum['accuracy']:.3g} and {maximum['argmax_agreement']:.3g} respectively. These results concern one deterministic construction on fixed inputs. They cannot establish equivalence of the agent's and compiler's information or predict what an agent would do with additional precision.

[Saved scores, file hashes, omitted fields and site breakdowns](../../results/december/compiler_precision.json) · [Calculation](../../scripts/december/compiler_precision.py) · [Original stimuli](https://github.com/BurnyCoder/verifiable-mechanistic-interpretability-by-grading-explanations-using-simulations/tree/{data['revision']}/results/explanations)

## Paired arithmetic differences

Full uses the archived JSON. Rendered uses the archived Markdown and, for E4, the original CSV. Every difference is rendered minus full. Higher HS and lower KL are better. Accuracy is a fraction. The [grader](../../src/vmi/grader/score.py) uses the entire ordered input grid, the original five folds and no secondary metrics. The largest absolute discrepancies between full precision and the [historical compiler grades](../../results/compiler) were {replay['hs']:.3g} HS and {replay['kl_out']:.3g} nats. There is one construction per input and no sampling model for a population of targets, so these comparisons carry no sampling intervals or hypothesis tests.

| Target | Level | Full HS | Rendered HS | ΔHS | Full KL | Rendered KL | ΔKL | Δaccuracy |
|---|---|---:|---:|---:|---:|---:|---:|---:|
{table}

## Information available to this construction

The [renderer](../../src/vmi/explainer/render.py) prints three significant digits for logit amplitudes and the two attention coefficients per head. The E4 file uses four significant digits for each finite floating-point column, including phase angles in degrees. Frequencies, counts and indices are integers. I checked the archived files against the renderer, then read the rounded coefficients from the original files. The printed figures cannot uniquely recover their unrounded values. No additional precision was inferred. The standard E3 and E4 prompts contain all numerical fields used on these compiler paths at the stated precision. Other format ablations, false explanations, development runs and the separate paired experiment fall outside this comparison.

The [compiler](../../src/vmi/reference/compile.py) uses head order, frequency and two attention coefficients, plus the key frequencies and logit amplitudes. Supplied amplitudes disable the loss-based scale search. The compiler ignores embedding norms, head fit diagnostics, attention to the equals token, readout regression summaries and E4 head-output norms. Extra E4 head diagnostics in JSON such as `linear_E` have no identical text field. The compiler also omits those diagnostics. Removing unused fields together left all compiled arrays exactly equal on these inputs.

E3 uses cluster sizes and a deterministic phase grid. E4 replaces that step with a ridge fit to preactivation functions from the neuron table. It uses neuron index, frequency, bias and four amplitude–phase pairs. For frequencies absent from the key set the desired preactivation is just the bias. The affected neuron indices were {exceptions or "none"}. The compiler ignores `pre_fit_fve`, `out_amp`, `out_phase` and `out_fit_fve`. It refits the output mapping by ridge regression and a truncated singular value decomposition. Even a small rounding effect would leave open whether those discarded details could improve a different construction. This test isolates input precision within the compiler, including its fixed design choices.

## Reproduction

Run `uv run --frozen python -m scripts.december.compiler_precision --archive PATH` from the repository root with [the local checkpoint layout](../../scripts/december/numeric_inputs.py) under PATH. The input revision must be present in Git history. Run `uv run --frozen python -m scripts.december.compiler_precision --report` to rebuild this report from saved evidence alone. The comparison never replaces a historical prompt, submission or grade.
"""
    REPORT.write_text(report, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--archive", type=Path)
    mode.add_argument("--report", action="store_true")
    args = parser.parse_args()
    if args.archive is not None:
        result = evaluate(args.archive)
        RESULTS.parent.mkdir(parents=True, exist_ok=True)
        RESULTS.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
    write_report()
