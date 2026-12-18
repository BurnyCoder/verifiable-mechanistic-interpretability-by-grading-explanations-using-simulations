"""Rebuild the postcollection verification note without running any models or tests."""
import json
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/"results/december"


def report():
    """Report unrounded comparisons from all submissions before any conduct penalty."""
    data = (OUT/"numeric_paired.json").read_bytes()
    checked = json.loads(data)
    control, formula = (json.loads((OUT/f"numeric_{name}.json").read_bytes())
                        for name in ("gradients","formula"))
    if any(r["replay_sha256"]!=sha256(data).hexdigest() for r in (control,formula)):
        raise ValueError("Mismatched paired replay")
    rows = checked["errors_by_id"]
    threshold = checked["absolute_tolerance"]
    agents = sum(k.startswith("pair") for k in rows)
    failed = sum(r["failed"] for r in rows.values())
    margins, scales = [], []
    for k,r in rows.items():
        family = "scores" if k.startswith("pair") else "compiler"
        data = (ROOT/f"results/paired/{family}/{k}.json").read_bytes()
        if sha256(data).hexdigest()!=r["record_sha256"]:
            raise ValueError(f"Stale replay for {k}")
        grade = json.loads(data)
        if not grade["failed"]:
            margins.append(abs(grade["diagnostics"]["distance_irrelevance"]-.4))
        if grade["calibration_scale"]:
            scales.append(r["errors"]["calibration_scale"]/abs(grade["calibration_scale"]))
    undefined = sum(r["closer"]=="undefined" for r in formula["builds"].values())
    fields = sorted(set().union(*(r["errors"] for r in rows.values())))
    table = []
    for k in fields:
        errors = [r["errors"][k] for r in rows.values() if r["errors"].get(k) is not None]
        table.append(f"| `{k}` | {len(errors)} | {max(errors):.4g} | {sum(v>threshold for v in errors)} |")
    flagged = control["rows"]
    flips = [v for v in flagged.values() if v["changed_gates"]]
    largest = max(v["max_abs_at_changed_gates"] for v in flips)
    residual = max(max(v["with_cpu_mask"].values()) for v in flagged.values())
    return f"""# Independent paired numerical checks · 18 December 2026

The [verification](../../scripts/december/paired_numeric.py) covered {agents} agent
records and {len(rows)-agents} compiler controls, with {len(checked["missing"])} missing
slots. It checks the original grades before any conduct penalties. Each valid submission
must match the recorded SHA-256. The {failed} original failures use the zero model.
This tests the scoring of those failures. [Transcript review](../../results/paired/adjudication.json)
addresses their causes and other conduct issues separately.

The [replay](../../results/december/numeric_paired.json) uses every ordered input,
the {formula["answer_classes"]} answer logits and an independent
[float64 implementation](../../scripts/december/numeric_metrics.py). Values below
are maximum absolute differences from saved grades. The last column counts differences
above {threshold:g}. The fitted scale and the minimized KL are separate measurements.
Different numerical optimizers can select different scales for nearly flat objectives.
The maximum relative discrepancy among nonzero saved scales was {max(scales):.4g}.
The closest recorded distance-irrelevance value was {min(margins):.4g} from the
registered threshold of 0.4, well outside the numerical uncertainty measured here.

| Field | Compared | Maximum difference | Above tolerance |
|---|---:|---:|---:|
{chr(10).join(table)}

## Sensitivity near zero

The [additional control](../../scripts/december/paired_gradients.py) examined the
{len(flagged)} submissions above tolerance for either gradient diagnostic.
For each, it compared ReLU derivative masks at the {control["sampled_triples"]} sampled
triples used by the [original diagnostic](../../src/vmi/analysis/clock_pizza.py).
The CPU and CUDA programs differ in evaluation order and batch structure.
[PyTorch documents](https://docs.pytorch.org/docs/2.12/notes/numerical_accuracy.html)
why mathematically equivalent programs may round differently. Tiny changes at
zero can switch a ReLU derivative between zero and one.

[Mask comparison](../../results/december/numeric_gradients.json) found changes
in {len(flips)} of {len(flagged)} cases. The maximum absolute preactivation
at a changed gate was {largest:.4g}. Using the CPU masks in the independent
chain rule reduced the largest discrepancy in these flagged cases to {residual:.4g}.
These secondary gradients are sensitive to implementation details. Neither
gradient enters HS, KL or the registered distance-irrelevance condition.

The [descriptive formula comparison](../../results/december/numeric_formula.json)
covered the same {len(formula["builds"])} submissions and {len(formula["targets"])} targets,
with {undefined} undefined submission fits. See the [fit rules](../paired/formula-diagnostic.md)
and [protocol](../paired/preregistration.md) for the distinction between output
agreement and evidence about a mechanism.

## Reproduction

Using the locked environment, the complete local submission archive in
`runs/paired` and the target and compiler archive below, run in order

```powershell
python -m scripts.december.paired_numeric --archive D:/AI/vmi-sim --device cuda
python -m scripts.december.paired_formula --archive D:/AI/vmi-sim --device cuda
python -m scripts.december.paired_gradients
python -m scripts.december.paired_numerics_report
```
"""


if __name__=="__main__":
    (ROOT/"reports/reviews/paired-numerics-2026-12-18.md").write_text(report(),encoding="utf-8",newline="\n")
