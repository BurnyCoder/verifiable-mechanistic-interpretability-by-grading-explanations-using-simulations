"""Post hoc paired HS decomposition, from raw grades and submitted arrays only.

The archive reader never runs the submitted builders or any forward pass.
Use --weights runs/paired to extract, or no arguments to report from saved evidence.
"""

import argparse
import hashlib
import io
import json
import math
from pathlib import Path
from statistics import fmean

import numpy as np

from vmi.config import REPO_ROOT
from vmi.paired.design import ARMS, FREEZE, ROOT, TARGETS, schedule
from .order import recorded

DEST = ROOT.parent / "december" / "direction.json"
REPORT = FREEZE.parent / "reviews" / "direction-2026-12-18.md"
SITES = ("resid_mid", "mlp_post", "resid_post")
OUTPUT = ("kl_out", "calibrated_kl", "centred_logit_fvu")
MAPS = {"replacement_to_target": "completeness", "target_to_replacement": "soundness"}


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def components(raw, expected_sha):
    """Check the exact submission before extracting both components without pickle."""
    if sha(raw) != expected_sha:
        raise ValueError("archive differs from graded submission")
    with np.load(io.BytesIO(raw), allow_pickle=False) as archive:
        result = {"weight_sha256": expected_sha}
        for key, shape in (("W_pos", (3, 128)), ("b_in", (512,))):
            array = archive[key]
            if array.shape != shape or array.dtype.kind != "f" or not np.isfinite(array).all():
                raise ValueError(f"invalid {key}")
            result[key + "_sha256"] = sha(array.tobytes(order="C"))
            result[key + "_dtype"] = array.dtype.str
            if key == "W_pos":
                result["equal_positions"] = np.array_equal(array[0], array[1])
            else:
                result["zero_bias"] = not np.count_nonzero(array)
    return result


def directions(row):
    """Check the registered harmonic mean at each site before averaging sites."""
    sites = row["sites"]
    if set(sites) != set(SITES):
        raise ValueError("unexpected HS sites")
    for site in sites.values():
        a, b = (site[key] for key in MAPS.values())
        harmonic = 2*a*b/(a+b) if a+b else 0.
        if not (0 <= a <= 1 and 0 <= b <= 1) or abs(harmonic-site["harmonic"]) > 1e-12:
            raise ValueError("invalid directional or harmonic score")
    hs = fmean(site["harmonic"] for site in sites.values())
    if not math.isclose(hs, row["hs"], abs_tol=1e-12, rel_tol=0):
        raise ValueError("invalid HS")
    return {key: fmean(site[direction] for site in sites.values()) for key, direction in MAPS.items()}


def extract(weights):
    """Tie the randomized assignment, actual request order, decisions and grade files together."""
    sources = {}

    def source(path):
        data = path.read_bytes()
        sources[path.relative_to(REPO_ROOT).as_posix()] = sha(data)
        return data

    manifest = source(FREEZE / "manifest.jsonl")
    trials = [json.loads(line) for line in manifest.splitlines()]
    journal = source(ROOT / "charges.jsonl")
    decisions = source(ROOT / "adjudication.json")
    conduct = json.loads(decisions)
    study = json.loads(source(ROOT / "summary.json"))
    verified = json.loads(source(DEST.with_name("numeric_paired.json")))
    if (trials != schedule() or verified["manifest_sha256"] != sha(manifest)
            or study["n"] != len(trials) or study["adjudication_sha256"] != sha(decisions)
            or study["closure"] != "complete" or conduct["closure"] != "complete"
            or conduct["ledger_sha256"] != sha(journal) or verified["missing"]
            or conduct["decisions"] != {trial["run_id"]: "retain" for trial in trials}):
        raise ValueError("unverified cohort")
    order = recorded(trials, [json.loads(line) for line in journal.splitlines()])
    rows = []
    for trial in trials:
        key = trial["run_id"]
        raw = (ROOT / "scores" / f"{key}.json").read_bytes()
        grade = json.loads(raw)
        record = verified["errors_by_id"][key]
        if (any(grade[k] != v for k, v in trial.items()) or sha(raw) != record["record_sha256"]
                or grade["failed"] != record["failed"] or grade["attempt"] != 1):
            raise ValueError(f"grade mismatch {key}")
        row = dict(trial, record_sha256=sha(raw), **directions(grade))
        row.update({name: grade[name] for name in ("failed", "hs", "accuracy", "sites", *OUTPUT)})
        if grade["failed"]:
            if grade.get("weight_sha256") or grade["error"] != "no weights.npz produced" or grade["hs"]:
                raise ValueError(f"unexpected failure {key}")
        else:
            path = f"{key}/{key}-a1/work_out/weights.npz"
            digest = verified["weight_files"]["runs/paired/"+path]
            if digest != grade["weight_sha256"]:
                raise ValueError(f"submission mismatch {key}")
            row.update(components((weights / path).read_bytes(), digest), archive=path)
        rows.append(row)
    targets = aggregate(rows)
    for t, target in targets.items():
        for field, subset in (("paired", "all"), ("omit_first_cycle", "successful")):
            if (study["targets"][t][field]["differences"] != target[subset]["differences"]
                    or not math.isclose(target[subset]["delta"], study["targets"][t][field]["delta"],
                                        rel_tol=0, abs_tol=1e-12)):
                raise ValueError(f"HS mismatch {t} {field}")
        if order["clock_first"][t] != target["all"]["clock"]["n"]:
            raise ValueError(f"order mismatch {t}")
    return dict(sources=sources, order=order, targets=targets, rows=rows)


def compare(pairs):
    """Retain pair IDs and order within each target for both choices of denominator."""
    diffs = {str(p["clock"]["pair"]): p["clock"]["hs"]-p["pizza"]["hs"] for p in pairs}
    out = dict(n=len(pairs), delta=fmean(diffs.values()), differences=diffs)
    for arm in ARMS:
        values = [diffs[str(p[arm]["pair"])] for p in pairs if next(iter(p)) == arm]
        out[arm] = dict(n=len(values), delta=fmean(values))
    return out


def profile(group):
    """Equally weight successful submissions and, separately, their three sites."""
    counts = {name: sum(r[name] for r in group) for name in ("equal_positions", "zero_bias")}
    averages = {name: fmean(r[name] for r in group) for name in ("hs", "accuracy", *OUTPUT, *MAPS)}
    by_site = {s: {k: fmean(r["sites"][s][k] for r in group)
                   for k in (*MAPS.values(), "harmonic")} for s in SITES}
    return dict(**counts, **averages, sites=by_site, distinct_files=len({r["weight_sha256"] for r in group}))


def aggregate(rows):
    """Exclude the whole incident cycle only in the descriptive sensitivity comparison."""
    if [{k: r[k] for k in ("run_id", "pair", "target", "arm")} for r in rows] != schedule():
        raise ValueError("incomplete or reordered panel")
    targets = {}
    for t in TARGETS:
        group = [r for r in rows if r["target"] == t]
        for r in group:
            expected_failure = r["pair"] == 1 and r["arm"] == "pizza"
            if r["failed"] != expected_failure or any(r[k] != v for k, v in directions(r).items()):
                raise ValueError("failure pattern or directional score changed")
        # Dictionary insertion order preserves the session that ran first in this pair.
        pairs = [{r["arm"]: r for r in group[i:i+2]} for i in range(0, len(group), 2)]
        valid = [p for p in pairs if not any(r["failed"] for r in p.values())]
        wins = [{"pizza_hs": p["hs"] > c["hs"], **{k: c[k] < p[k] for k in OUTPUT}}
                for c, p in ((pair["clock"], pair["pizza"]) for pair in valid)]
        counts = {k: sum(w[k] for w in wins) for k in wins[0]}
        counts["joint"] = sum(all(w.values()) for w in wins)
        targets[t] = dict(all=compare(pairs), successful=compare(valid), counts=counts,
                          arms={a: profile([p[a] for p in valid]) for a in ARMS})
    return targets


def saved():
    """Rebuild the tabulated statistics from the archived rows without any model access."""
    data = json.loads(DEST.read_bytes())
    if aggregate(data["rows"]) != data["targets"]:
        raise ValueError("stale direction table")
    return data


def summary():
    """Short text for publication. The parent document supplies its own link."""
    data = saved()
    targets = data["targets"]
    counts = {(t["counts"]["joint"], t["successful"]["n"]) for t in targets.values()}
    if len(counts) != 1:
        raise ValueError("update summary for heterogeneous counts")
    m, n = counts.pop()
    for t in targets.values():
        clock, pizza = (t["arms"][arm] for arm in ARMS)
        if (clock["replacement_to_target"] <= pizza["replacement_to_target"]
                or clock["target_to_replacement"] >= pizza["target_to_replacement"]):
            raise ValueError("check interpretation of the directional contrast")
    return (f"On each target, in {m} of {n} pairs with two successful builds, Pizza had higher hidden-state "
            "similarity while Clock had lower output KL, lower calibrated KL and lower "
            "centred-logit error. A post hoc breakdown shows why the direction of prediction "
            "matters. Clock states predicted target states better on average. "
            "Target states predicted Pizza states better on average.")


def write_report():
    """Report the original cohort beside a descriptive comparison of successful pairs."""
    data = saved()
    targets = data["targets"]
    valid = [r for r in data["rows"] if not r["failed"]]
    if any(r["accuracy"] != 1 for r in valid):
        raise ValueError("update interpretation for imperfect submissions")
    incident = [r["run_id"] for r in data["rows"] if r["failed"]]
    order, signs, scores, sites = [], [], [], []
    for t, target in targets.items():
        n = target["successful"]["n"]
        counts = target["counts"]
        signs.append(f"| {t} | {n} | {counts['pizza_hs']} | {counts['kl_out']} | "
                     f"{counts['calibrated_kl']} | {counts['centred_logit_fvu']} | {counts['joint']} |")
        for sample in ("all", "successful"):
            group = target[sample]
            c, p = (group[a] for a in ARMS)
            order.append(f"| {t} | {sample} | {group['n']} | {group['delta']:+.4f} | "
                         f"{c['n']} | {c['delta']:+.4f} | {p['n']} | {p['delta']:+.4f} |")
        for a, record in target["arms"].items():
            scores.append(f"| {t} | {a.title()} | {record['replacement_to_target']:.4f} | "
                          f"{record['target_to_replacement']:.4f} | {record['hs']:.4f} | "
                          f"{record['equal_positions']}/{n} | {record['zero_bias']}/{n} |")
            directions_by_site = [f"{s['completeness']:.4f} / {s['soundness']:.4f}"
                                  for s in record["sites"].values()]
            sites.append(f"| {t} | {a.title()} | " + " | ".join(directions_by_site) + " |")
    report = f"""# Why do hidden-state and output scores rank the builds differently?

18 December 2026 · Post hoc descriptive analysis of [the paired comparison](../paired/preregistration.md)

{summary()} Correct answers alone cannot distinguish these builds. All {len(valid)} submitted models across all cycles answered every addition correctly.

## What survives the collection incident?

The [registered analysis](../../results/paired/summary.json) retains all assigned sessions. A [proxy failure](../paired/incident.md) affected {", ".join(incident)}. All were Pizza sessions scheduled first. Their missing submissions received the zero model. The successful subset omits each affected pair, including its Clock session. The table gives mean paired differences in hidden-state similarity (HS), Clock minus Pizza, split by which session ran first. The [request journal](../../results/paired/charges.jsonl) confirms the [scheduled order](../paired/manifest.jsonl) within pairs.

| Target | Pairs | n | Mean difference | Clock first n | Difference | Pizza first n | Difference |
|---|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(order)}

The sign persists in both orders. This check cannot exclude shared provider conditions, dependence between sessions or an interaction with order. It adds no hypothesis test. The negative estimates contradict the registered positive prediction. The one-sided tests do not test a Pizza advantage.

### Strict pairwise comparisons after omitting the incident cycle

| Target | Pairs | Higher HS for Pizza | Lower KL for Clock | Lower calibrated KL for Clock | Lower centred-logit FVU for Clock | All four together |
|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(signs)}

KL is the average target-to-replacement Kullback–Leibler divergence in nats. Calibration fits one positive scale for replacement logits on the same grid. FVU divides squared logit error by the target's squared norm after centring each output vector. These [related measures](../../src/vmi/grader/metrics.py) use the same predictions. The counts summarize repeated sessions on fixed prompts and checkpoints.

## Which states are predictable?

R denotes the replacement and T the target. Each arrow gives the mean cross-validated R² of an affine ridge regression, pooled over held-out examples and response dimensions within a site, then averaged over sites and builds. The [grader](../../src/vmi/grader/metrics.py) clips each R² to [0, 1] and calls R → T completeness and T → R soundness. HS averages **site-wise harmonic means** of these directions, so a weak direction lowers HS. Response variance determines the weight of each dimension. Scaling channels or changing the regression penalty can affect this score.

| Target | Prompt | R → T | T → R | HS | Equal operand position vectors | All input biases zero in MLP |
|---|---|---:|---:|---:|---:|---:|
{chr(10).join(scores)}

Each cell below shows R → T / T → R at the final token. The residual stream before the feed-forward block is `resid_mid`, the rectified hidden layer is `mlp_post` and the residual stream after the block is `resid_post`.

| Target | Prompt | resid_mid | mlp_post | resid_post |
|---|---|---:|---:|---:|
{chr(10).join(sites)}

## Why operand order might matter

In the [single-layer forward pass](../../sandbox_template/forward.py), equal positions mean `W_pos[0] == W_pos[1]` entry by entry. Swapping the operands permutes the corresponding keys and values in each attention head. The final query stays fixed and can see both positions. Its weighted sum and all three downstream sites are therefore unchanged in exact arithmetic. Unequal position vectors alone do not prove an order effect. The MLP column checks `b_in` directly. A zero bias vector still permits constant offsets from the residual stream.

Consider a toy response with two ordered feature blocks, $Y=[u(a),u(b)]$, for independent uniform operands and a centred feature with positive variance. A predictor invariant to swapping operands has to use the same output for both orders. Under squared loss its best possible prediction on each unordered pair is $[m,m]$, with $m=(u(a)+u(b))/2$. Its mean squared error is $E\\|u(a)-u(b)\\|^2/2=E\\|u(a)\\|^2$, half the total variance. Such predictors can explain at most half the variance in this example. The symmetric average itself can be recovered linearly from the ordered blocks.

This example shows how extra order information can lower T → R even when R → T is high. The measured states need not have this form or exact symmetry, and the grader fits separate maps across random folds that can split operand swaps. The toy bound does not apply to the reported scores. Position vectors and biases varied with the construction strategy. Neither was independently randomized. Testing that explanation would require directly measuring sensitivity to operand swaps and controlling the construction, including other constant features.

## Scope and reproducibility

The [Clock](../paired/T0-clock.md) and [Pizza](../paired/T0-pizza.md) prompts share amplitudes from the [full-grid fit](../../src/vmi/explainer/analysis.py) to cosine functions of the sum minus the candidate answer. The [generator](../../src/vmi/paired/design.py) also uses those Clock coefficients with Pizza's distance-dependent multiplier. This matches supplied information while potentially favouring Clock on output fit. The full grid informed the prompts and supplied the score. This contrast supports claims about these prompts and this simulator. It cannot establish which algorithm family fits best with its own parameters, identify a unique circuit or demonstrate generalization to new tasks. Compare [Zhong et al.](https://arxiv.org/abs/2306.17844), [Nanda et al.](https://arxiv.org/abs/2301.05217) and [Yip et al.](https://arxiv.org/abs/2412.03773).

The [evidence file](../../results/december/direction.json) records SHA-256 for each [grade](../../results/paired/scores), each submitted archive and the uncompressed arrays `W_pos` and `b_in` in C order, with dtypes. Shapes follow the [architecture](../../sandbox_template/ARCHITECTURE.md). Extraction checks the grade and archive hashes against the [numerical replay](../../results/december/numeric_paired.json) and pairs against [frozen conduct decisions](../../results/paired/adjudication.json). There were {len({r['weight_sha256'] for r in valid})} distinct archive digests. Different bytes do not establish independent strategies.

Run `uv run --frozen python -m scripts.december.paired_direction` to rebuild this report from saved evidence. To extract again, add `--weights runs/paired` or point the option at the downloaded [paired/replacements directory](https://huggingface.co/BurnyCoder/grading-explanations-by-simulation/tree/main/paired/replacements). The [script](../../scripts/december/paired_direction.py) reads arrays without executing submissions or running inference.
"""
    REPORT.write_text(report, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, help="directory containing pair001, pair002, ...")
    options = parser.parse_args()
    if options.weights:
        evidence = json.dumps(extract(options.weights), indent=2, allow_nan=False)
        DEST.write_text(evidence + "\n", encoding="utf-8", newline="\n")
    write_report()
