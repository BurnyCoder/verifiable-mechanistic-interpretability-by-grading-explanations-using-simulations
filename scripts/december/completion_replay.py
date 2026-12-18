"""Supplemental sensitivity checks from archived weights. No changes to registered tests."""
import argparse
import json
from pathlib import Path
from statistics import mean, stdev

import numpy as np
from scipy.stats import spearmanr
import torch

from .numeric_inputs import Archive, ROOT, digest, fourier_reference
from .numeric_metrics import blocks, forward, hidden, spectrum
from .numeric_regrade import OUT, log, save
from .paired_numeric import submissions, read_submission


def phases(loss, curves):
    """Include the first point after which loss stays within 20% of its minimum in the early segment."""
    y = np.asarray(loss)
    if not np.all(np.isfinite(y) & (y > 0)):
        raise ValueError("Invalid restricted loss")
    split = int(np.flatnonzero(np.maximum.accumulate(y[::-1])[::-1] <= 1.2*y.min())[0])
    if not 1 <= split < len(y)-2:
        raise ValueError("Insufficient checkpoints for phase comparison")
    windows = dict(full=slice(None), early=slice(split+1), late=slice(split+1, None))
    # https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.spearmanr.html
    result = {}
    for label, scores in curves.items():
        if len(scores) != len(y) or not np.isfinite(scores).all():
            raise ValueError("Invalid reference trajectory")
        result[label] = {k: float(spearmanr(scores[s], -np.log(y[s])).statistic) for k,s in windows.items()}
    return split, result


def references(archive, device):
    """Evaluate the four descriptive comparisons in paper §4.3 without prior review code or scores."""
    path = OUT/"numeric_trajectory.json"
    rows = json.loads(path.read_bytes())["rows"]
    steps = [r["step"] for r in rows]
    if steps != list(range(0,40001,100)):
        raise ValueError("Incomplete checkpoint history")
    final = archive.target("T0")
    key = spectrum(forward(final, device))[0]
    weights = dict(final=final, fourier=fourier_reference(final,key),
                   compiler=archive.weights("runs/_compiler/T0/E3.npz", "compiler/T0/E3.npz"),
                   retrain=archive.target("wd1_s0"))
    cached = {k: blocks(forward(w,device)) for k,w in weights.items()}
    curves = {k: [] for k in cached}
    for i,step in enumerate(steps):
        x = blocks(forward(archive.target("T0",i),device))
        for label, reference in cached.items():
            curves[label].append(hidden(x,reference)[0]["hs"])
        if i%50 == 0:
            log("Reference checkpoint",step)
    builds = [k for k in rows[0]["hs"] if k.startswith(("main__T0__E3__", "main__T0__E4__"))]
    if len(builds) != 6:
        raise ValueError("Missing explanation group")
    all_curves = curves | {k: [r["hs"][k] for r in rows] for k in builds}
    split, rho = phases([r["restricted_loss"] for r in rows], all_curves)
    return dict(steps=steps, hs=curves, last_early_step=steps[split], rho=rho, input_sha256=digest(path))


def paired(rows):
    """Describe the grouped-fold scores with and without pairs containing failed submissions."""
    data = {(r["pair"],r["arm"]):r for r in rows}
    keys = {(i,a) for i in range(1,41) for a in ("clock","pizza")}
    if len(rows)!=len(keys) or set(data)!=keys or any(not 0 <= r["hs"] <= 1 for r in rows):
        raise ValueError("Invalid paired panel")
    diffs, intact = [], []
    for i in range(1,41):
        c,p = data[i,"clock"],data[i,"pizza"]
        diffs.append(c["hs"]-p["hs"])
        if not (c["failed"] or p["failed"]):
            intact.append(diffs[-1])
    return dict(delta=mean(diffs), intact_delta=mean(intact), intact_n=len(intact),
                intact_pizza_higher=sum(d<0 for d in intact))


def grouped(archive, live, device):
    """Block both operand orders in the same fold for each new agent and compiler grade."""
    tasks, missing, sha = submissions()
    if missing or sha != json.loads((OUT/"numeric_paired.json").read_bytes())["manifest_sha256"]:
        raise ValueError("Missing or altered assignments")
    results = {}
    for target in ("T0","T1","T2"):
        x = blocks(forward(archive.target(target),device),grouped=True)
        rows, compiler = [], {}
        for rid,source,_,r in tasks:
            if r["target"] != target:
                continue
            ref = source.startswith("compiler/")
            w = read_submission(archive if ref else live,source,r)
            hs = hidden(x,blocks(forward(w,device),grouped=True))[0]["hs"]
            if ref:
                compiler[r["arm"]] = hs
            else:
                if r["failed"] and hs != 0:
                    raise ValueError("Failure score changed")
                rows.append(dict(run_id=rid,pair=r["pair"],arm=r["arm"],failed=r["failed"],hs=hs))
        results[target] = dict(rows=rows, compiler=compiler, **paired(rows))
        log("Grouped", target, results[target]["delta"])
    return dict(manifest_sha256=sha,targets=results)


def summary():
    """Generate the supplemental report from saved evidence without rebuilding any model."""
    record = json.loads((OUT/"numeric_completion.json").read_bytes())
    refs = record["references"]
    path = OUT/"numeric_trajectory.json"
    if refs["input_sha256"] != digest(path) or record["grouped"]["manifest_sha256"] != digest(ROOT/"reports/paired/manifest.jsonl"):
        raise ValueError("Supplemental results no longer match their source records")
    history = json.loads(path.read_bytes())["rows"]
    if refs["steps"] != [r["step"] for r in history] or set(refs["hs"]) != {"final","fourier","compiler","retrain"}:
        raise ValueError("Reference panel changed")
    split, rho = phases([r["restricted_loss"] for r in history], refs["hs"])
    if refs["steps"][split] != refs["last_early_step"] or any(
        abs(value-refs["rho"][k][period]) > 1e-12
        for k,r in rho.items() for period,value in r.items()
    ):
        raise ValueError("Reference summaries disagree with checkpoint scores")
    coefficients = ", ".join(f"{k} {refs['rho'][k]['full']:+.4f}" for k in refs["hs"])
    design = json.loads((ROOT/"reports/paired/power.json").read_bytes())
    ordered = json.loads((ROOT/"results/paired/summary.json").read_bytes())["targets"]
    lines = [f"The four additional H8 references gave full-trajectory Spearman correlations of {coefficients}. "
             f"The early segment ends at step {refs['last_early_step']:,}. The split uses the entire loss curve "
             "and these correlations are descriptive. The retrain is wd1_s0 and the compiler uses T0 E3. "
             "[Checkpoint scores and paired scores](../../results/december/numeric_completion.json)",
             f"The pilot standard deviation for the within-pair difference was {design['sd_difference']:.4f}. "
             "The last two columns compare observed standard deviations for the registered ordered folds. "
             "The first cycle included one interrupted session per target. These are retrospective checks of "
             "variability. They do not measure achieved power.",
             "| Target | Grouped HS difference | Grouped difference in intact pairs | Intact pairs favoring Pizza | Ordered SD | Ordered SD excluding first cycle |\n"
             "|---|---:|---:|---:|---:|---:|"]
    if set(record["grouped"]["targets"]) != {"T0","T1","T2"}:
        raise ValueError("Incomplete grouped study")
    for t,r in record["grouped"]["targets"].items():
        if any(r[k] != v for k,v in paired(r["rows"]).items()):
            raise ValueError("Grouped summaries disagree with individual scores")
        d = ordered[t]["paired"]["differences"]
        lines[-1] += (f"\n| {t} | {r['delta']:+.4f} | {r['intact_delta']:+.4f} | "
                      f"{r['intact_pizza_higher']}/{r['intact_n']} | {stdev(d.values()):.4f} | "
                      f"{stdev(v for k,v in d.items() if k!='1'):.4f} |")
    return "\n\n".join(lines)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive",required=True,type=Path)
    parser.add_argument("--live-root",default=ROOT,type=Path)
    parser.add_argument("--device",required=True,choices=["cpu","cuda"])
    args = parser.parse_args()
    if args.device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
    archive, live = Archive(args.archive), Archive(args.live_root)
    refs = references(archive,args.device)
    result = grouped(archive,live,args.device)
    known = set(json.loads((OUT/"numeric_provenance.json").read_bytes())["sha"].values())
    if any(v not in known for k,v in archive.sha.items() if not k.startswith("runs/paired/")):
        raise ValueError("Unknown historical weights")
    save("completion",dict(references=refs,grouped=result,sha=archive.sha | live.sha))
    print(summary())


if __name__ == "__main__":
    main()
