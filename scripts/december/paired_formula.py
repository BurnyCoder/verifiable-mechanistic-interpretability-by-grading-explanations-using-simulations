"""Post-hoc descriptive fits of both prompt equations, after paired_numeric.

See reports/paired/formula-diagnostic.md. No hypothesis tests, use of q or
adjustment of registered outcomes. Only the 113 graded answers enter the fit.
"""
import argparse
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import mean

import torch

from .numeric_inputs import Archive, ROOT, digest
from .numeric_metrics import P, forward
from .numeric_regrade import OUT, log, save
from .paired_numeric import read_submission, submissions

ARMS = ("clock", "pizza")
FIELDS = ("scale", "raw_fvu", "calibrated_fvu", "cosine")


def prompt_amplitudes(target):
    """Read both displayed tables, verifying their hashes, weak terms and rounding."""
    folder = ROOT/"reports/paired"
    hashes = json.loads((folder/"matching.json").read_bytes())
    spec = json.loads((ROOT/f"results/explanations/{target}/E3/spec.json").read_bytes())
    expected = [(k, float(format(spec["logit_amplitudes"][str(k)], ".6g")), spec["neuron_clusters"][str(k)])
                for k in spec["mlp_freqs"]]
    for arm in ARMS:
        key = f"{target}-{arm}"
        text = (folder/f"{key}.md").read_text(encoding="utf-8")
        table = text.split("k   A   count\n")[1].split("\n\n")[0]
        rows = [(int(k),float(a),int(n)) for k,a,n in map(str.split,table.splitlines())]
        if sha256(text.encode()).hexdigest()!=hashes[key]["sha256"] or rows!=expected:
            raise ValueError(f"Unverified prompt or coefficients in {key}")
    return {k:a for k,a,_ in rows}


def equations(amplitudes, device, p=P):
    """Construct the two literal prompt equations over all ordered inputs and residue classes."""
    t = torch.arange(p, dtype=torch.float64, device=device)
    a, b = t.repeat_interleave(p), t.repeat(p)
    residue = (a[:,None]+b[:,None]-t) % p
    clock = torch.zeros_like(residue)
    pizza = torch.zeros_like(residue)
    for k, amplitude in amplitudes.items():
        w = math.tau*k/p
        term = amplitude*torch.cos(w*residue)
        clock += term
        pizza += term*torch.cos(w*(a-b)/2).abs()[:,None]
    return dict(clock=clock, pizza=pizza)


def centered(x):
    """Subtract a reference class first so even nonbinary constants center to exactly zero."""
    relative = x-x[:,:1]
    return (relative-relative.mean(1,keepdim=True)).flatten()


def compare(logits, ideal):
    """Scalar NNLS per equation. https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.nnls.html"""
    if logits.dtype != torch.float64 or not torch.isfinite(logits).all():
        raise ValueError("Expected finite float64 logits")
    y = centered(logits)
    norm = y.dot(y).item()
    if norm == 0:
        return dict(closer="undefined", **{a:dict(scale=0., raw_fvu=None, calibrated_fvu=None, cosine=None)
                                         for a in ARMS})
    fits = {}
    for arm, formula in ideal.items():
        f = centered(formula)
        denom, dot = f.dot(f).item(), f.dot(y).item()
        scale = max(dot/denom,0.)
        fits[arm] = dict(scale=scale, raw_fvu=(y-f).square().sum().item()/norm,
                         calibrated_fvu=(y-scale*f).square().sum().item()/norm,
                         cosine=dot/math.sqrt(norm*denom))
    diff = fits["clock"]["calibrated_fvu"]-fits["pizza"]["calibrated_fvu"]
    return dict(closer="tie" if abs(diff)<=1e-12 else "clock" if diff<0 else "pizza", **fits)


def summarize(rows):
    """Keep failures in the counts and report fit means only for defined cases."""
    defined = [x for x in rows if x["closer"]!="undefined"]
    means = {a:{k:mean(x[a][k] for x in defined) if defined else None for k in FIELDS} for a in ARMS}
    return dict(n=len(rows), failed=sum(x["failed"] for x in rows), undefined=len(rows)-len(defined),
                closer=Counter(x["closer"] for x in rows), means=means)


@torch.no_grad()
def main():
    """Require the same assignment, grade files and model digests as the completed replay."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--live-root", type=Path, default=ROOT)
    parser.add_argument("--device", required=True, choices=["cpu","cuda"])
    args = parser.parse_args()
    verified = json.loads((OUT/"numeric_paired.json").read_bytes())
    tasks, missing, manifest = submissions()
    if (missing!=verified["missing"] or manifest!=verified["manifest_sha256"]
            or {k:digest(path) for k,_,path,_ in tasks} !=
               {k:v["record_sha256"] for k,v in verified["errors_by_id"].items()}):
        raise ValueError("Changed submissions")
    archive, live = Archive(args.archive), Archive(args.live_root)
    targets, builds, groups = {}, {}, {}
    for target in ("T0","T1","T2"):
        coefficients = prompt_amplitudes(target)
        ideal = equations(coefficients, args.device)
        scores = compare(forward(archive.target(target),args.device)["logits"], ideal)
        targets[target] = dict(amplitudes=coefficients, **scores)
        for key, source, _, row in tasks:
            if row["target"]!=target:
                continue
            compiler = source.startswith("compiler/")
            weights = read_submission(archive if compiler else live, source, row)
            fit = compare(forward(weights,args.device)["logits"],ideal)
            builds[key] = dict(target=target, arm=row["arm"], failed=row["failed"],
                               kind="compiler" if compiler else "agent", **fit)
        for arm in ARMS:
            groups[f"{target}-{arm}"] = summarize([x for x in builds.values()
                if (x["target"],x["arm"],x["kind"])==(target,arm,"agent")])
        log("Descriptive formula fits complete for", target)
    if (archive.sha | live.sha)!=verified["weight_files"] or len(builds)!=len(tasks):
        raise ValueError("Changed model archive or skipped submission")
    save("formula", dict(manifest_sha256=manifest, replay_sha256=digest(OUT/"numeric_paired.json"),
                         answer_classes=P, missing=missing, targets=targets, builds=builds, agents=groups))


if __name__ == "__main__":
    main()
