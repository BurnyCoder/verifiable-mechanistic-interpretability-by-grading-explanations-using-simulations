"""Post-hoc equal-parameter target fits for the two paired prompt equations.

Use --archive D:/AI/vmi-sim --device cuda to replay. With no arguments this
module only regenerates the note from saved evidence. No agent data enter the fit.
"""
import argparse
import json
import math
from pathlib import Path

import torch

from .numeric_inputs import Archive, ROOT, digest
from .numeric_metrics import P, forward
from .paired_formula import ARMS, centered, compare, equations, prompt_amplitudes

OUT = ROOT/"results/december"
RESULT = OUT/"refit.json"
REPORT = ROOT/"reports/reviews/refit-2026-12-18.md"


def refit(logits, frequencies):
    """Project onto orthogonal columns, independently checked against numpy.linalg.lstsq."""
    p = logits.size(1)
    if (logits.shape!=(p*p,p) or logits.dtype!=torch.float64 or not frequencies
            or len(set(frequencies))!=len(frequencies) or any(not 0<2*k<p for k in frequencies)):
        raise ValueError("Expected complete grid and distinct positive, non-aliased frequencies")
    y = centered(logits)
    total = y.dot(y)
    if not torch.isfinite(total) or total<=0:
        raise ValueError("Undefined centered target variance")
    terms = [equations({k:1.},logits.device,p) for k in frequencies]
    fitted = {}
    for arm in ARMS:
        # Distinct candidate harmonics are orthogonal within each row. Neither
        # multiplier depends on c, so the common row centering preserves this.
        design = torch.stack([centered(term[arm]) for term in terms],dim=1)
        gram = design.T@design
        diag = gram.diagonal()
        corr = gram/torch.sqrt(torch.outer(diag,diag))
        off = float((corr-torch.eye(len(terms),device=y.device)).abs().max())
        if not math.isfinite(off) or off>1e-12:
            raise ValueError("Basis lost orthogonality")
        coefs = (design.T@y)/diag
        fvu = (y-design@coefs).square().sum()/total
        fitted[arm] = dict(fvu=float(fvu), coefficients=dict(zip(map(str,frequencies),coefs.tolist())),
                           orthogonality_error=off)
    return fitted


@torch.no_grad()
def replay(path, device):
    """Verify local checkpoint hashes against the prior replay and pinned public metadata."""
    archive = Archive(path)
    def read(name):
        return json.loads((OUT/f"numeric_{name}.json").read_bytes())
    sources = read("sources")
    public = {r["archive"]:r["expected"] for r in sources["artifacts"] if r["method"]=="LFS SHA-256"}
    hashes, original = read("provenance")["sha"], read("formula")["targets"]
    results = {}
    for t in ("T0","T1","T2"):
        amps = prompt_amplitudes(t)
        weights = archive.target(t)
        file = archive.checkpoint_path(t).relative_to(path).as_posix()
        if archive.sha[file]!=public[file] or any(hashes[k]!=v for k,v in archive.sha.items()):
            raise ValueError(f"{t} archive hash mismatch")
        logits = forward(weights,device)["logits"]
        fixed = compare(logits,equations(amps,device))
        estimates = refit(logits,list(amps))
        for arm in ARMS:
            previous = original[t][arm]["calibrated_fvu"]
            if (abs(fixed[arm]["calibrated_fvu"]-previous)>1e-10
                    or estimates[arm]["fvu"]>previous+1e-10):
                raise ValueError(f"Non-replicating or non-nested fits for {t} {arm}")
            estimates[arm].update(scaled_fvu=previous, raw_fvu=original[t][arm]["raw_fvu"])
        results[t] = dict(frequencies=list(amps), **estimates)
    evidence = dict(sha256=archive.sha, checkpoint_source=sources["pins"]["runs"],
                    formula_sha256=digest(OUT/"numeric_formula.json"), answer_classes=P, targets=results)
    RESULT.write_text(json.dumps(evidence,indent=2,allow_nan=False)+"\n",encoding="utf-8",newline="\n")


def write_report():
    """Rebuild the comparison using only checked-in result files."""
    evidence = json.loads(RESULT.read_bytes())
    if evidence["formula_sha256"]!=digest(OUT/"numeric_formula.json"):
        raise ValueError("Stale comparison with the single-scale fit")
    repo, revision = evidence["checkpoint_source"]
    rows = []
    for name,r in evidence["targets"].items():
        clock, pizza = r["clock"], r["pizza"]
        rows.append(f"| {name} | {len(r['frequencies'])} | {clock['scaled_fvu']:.6f} | {pizza['scaled_fvu']:.6f} | "
                    f"{clock['fvu']:.6f} | {pizza['fvu']:.6f} | {pizza['fvu']-clock['fvu']:+.6f} |")
    count = sum(x["clock"]["fvu"]<x["pizza"]["fvu"] for x in evidence["targets"].values())
    REPORT.write_text(rf"""# Sensitivity to amplitude fitting · 18 December 2026

The [explainer](../../src/vmi/explainer/analysis.py) estimates amplitudes on the
target's full output grid using the cosine terms in the Clock equation. Both
[prompts](../../src/vmi/paired/design.py) share those amplitudes. Calibrating
only one global scale preserves their ratios, which can favor Clock.
This post-hoc check gives both equations the same number of free parameters.
Each gets one real coefficient per supplied frequency, allowing either sign.

The table gives fractions of centered target logit variance unexplained.
Lower is better. The last column subtracts the Clock refit error from the
Pizza refit error. The [single-scale comparison](../paired/formula-diagnostic.md)
allows one nonnegative multiplier per equation.

| Target | Frequencies | Clock scaled | Pizza scaled | Clock refit | Pizza refit | Refit difference |
|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(rows)}

Clock has lower refit error on {count} of {len(rows)} targets. This comparison
addresses the amplitude constraint only. Both equations use frequencies
selected from these same targets. Fitting and scoring use the same domain.
The comparison supplies no out-of-sample, causal or statistical test. It
changes neither the agent prompts nor the [registered decisions](../paired/preregistration.md).

## Computation and checks

For each target, subtract each input row's mean over the {evidence["answer_classes"]}
candidate classes. Use all ordered inputs. Stack the centered unit-amplitude
terms of one equation as columns of $X$ and flatten the centered target
logits into $y$. For distinct supplied frequencies the candidate cosines
are orthogonal over the complete residue set. The Pizza multiplier depends
only on the inputs, so it preserves this property. Thus ordinary least
squares gives $b_k=(X_k^T y)/(X_k^T X_k)$. The reported error is
$\|y-Xb\|^2/\|y\|^2$. The [implementation](../../scripts/december/paired_refit.py)
checks orthogonality numerically. The [synthetic tests](../../tests/test_paired_refit.py)
compare with a joint [least-squares solver](https://numpy.org/doc/stable/reference/generated/numpy.linalg.lstsq.html)
and verify signed coefficient recovery.

[Results and coefficients](../../results/december/refit.json) include the
checkpoint hashes verified against [public metadata](../../results/december/numeric_sources.json)
for the [pinned archive](https://huggingface.co/{repo}/tree/{revision}).
Recompute with `python -m scripts.december.paired_refit --archive D:/AI/vmi-sim --device cuda`.
Omit arguments to rebuild this note from saved results alone.
""", encoding="utf-8",newline="\n")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive",type=Path)
    parser.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    args = parser.parse_args()
    if args.archive:
        replay(args.archive,args.device)
    write_report()
