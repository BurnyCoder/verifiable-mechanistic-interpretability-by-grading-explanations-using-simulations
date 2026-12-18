"""Report the matched study from a closed, independently verified and adjudicated panel only."""
import subprocess
import sys

from vmi.paired.design import ARMS, ROOT, TARGETS
from vmi.paired.decision import clean_panel, read, reviewed_results
from vmi.paired.run import write
from vmi.publish import GITHUB

BASE = GITHUB+"/blob/main"
DETAIL = BASE+"/reports/experiments/04-paired/experiment.md"
EVIDENCE = BASE+"/results/paired/summary.json"


def verdict(x):
    """Use the direction and threshold agreed before the first session."""
    if x["supported"] is None:
        raise ValueError("incomplete cohort requires a descriptive report")
    return "supported" if x["supported"] else "nonpositive" if x["delta"]<=0 else "inconclusive"


def describe(targets):
    text = [
        "Positive differences favor Clock. The table gives mean hidden-state similarity (HS), "
        "Clock minus Pizza, with a paired percentile bootstrap interval. Each one-sided p uses "
        "99,999 within-pair random sign changes and the plus-one correction. The decision uses the "
        "raw p for T0 and Holm adjustment over T1 and T2. The intervals are marginal and approximate.",
        "",
        "| Target | Pairs | Clock | Pizza | Difference | 95% CI | Raw p | Decision p | Prediction |",
        "|---|---:|---:|---:|---:|---|---:|---:|---|"]
    for t,x in targets.items():
        left,right = [x["arms"][a]["metrics"]["hs"]["mean"] for a in ARMS]
        lo,hi = x["ci"]
        text.append(f"| {t} | {x['n_pairs']} | {left:.4f} | {right:.4f} | {x['delta']:+.4f} | "
                    f"[{lo:+.4f}, {hi:+.4f}] | {x['p']:.5f} | {x['adjusted_p']:.5f} | {verdict(x)} |")
    text += ["", "The three first-cycle interruptions all affected Pizza. The registered comparison keeps "
             "their zero scores. Removing the entire first cycle gives mean differences of "
             +", ".join(f"{t} {x['omit_first_cycle']['delta']:+.4f}" for t,x in targets.items())
             +". This sensitivity is descriptive. Even with randomized assignment, a shared operational "
             "failure can materially affect the observed difference. The bootstrap assumes independent cycles.",
             "", f"[Full results and conduct sensitivity]({DETAIL}) · [All computed comparisons]({EVIDENCE})"]
    return "\n".join(text)


def chart_data(targets,rows):
    """Keep assignment identity in the browser. The UI never performs a hypothesis test."""
    panel = {(x["target"],x["pair"],x["arm"]):x for x in rows}
    out = {}
    for t,x in targets.items():
        block = {k:x[k] for k in ("delta","p","adjusted_p","ci","manipulation_passed","arms")}
        block["verdict"] = verdict(x)
        block["pairs"] = []
        for i in range(1,x["n_pairs"]+1):
            values = {}
            for arm in ARMS:
                r = panel[t,i,arm]
                values[arm] = dict(id=r["run_id"],hs=r["hs"],failed=r["failed"],kl=r["kl_out"],
                                   accuracy=r["accuracy"],q=(r.get("diagnostics") or {}).get("distance_irrelevance"))
            block["pairs"].append(dict(number=i,**values,delta=values["clock"]["hs"]-values["pizza"]["hs"]))
        out[t] = block
    return out


def detailed(targets,review,rows):
    """Secondary metrics are descriptive and retain the registered denominator for failures."""
    data = ["### Output scores and implementation checks","",
            "| Target | Arm | Fail | KL | Accuracy | Neuron r | FVU | q | Gradient | q in bin | USD |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for t,x in targets.items():
        for arm,a in x["arms"].items():
            values = []
            for name in ("kl_out","accuracy","matched_neuron_corr","centred_logit_fvu",
                         "distance_irrelevance","gradient_symmetricity"):
                v = a["metrics"][name]
                values.append("NA" if not v["n"] else f"{v['mean']:.5g}"+(f" ({v['n']})" if v["n"]!=a["n"] else ""))
            usd = sum(r["cost_usd"] for r in rows if r["target"]==t and r["arm"]==arm)
            data.append(f"| {t} | {arm} | {a['failures']} | "+" | ".join(values)
                        +f" | {a['expected_side']}/{a['n']} | {usd:.5f} |")
    data += ["", "Means include zero models for failures. KL is target-to-replacement divergence in nats. "
             "Neuron r averages optimally matched activation correlations. FVU measures unexplained variance "
             "in centered logits. q measures distance irrelevance. Gradient denotes gradient symmetricity. "
             "Parentheses give the number defined when smaller than the full arm. The diagnostic count includes "
             "only defined values on the predicted side, q ≥ 0.4 for Clock or q < 0.4 for Pizza. "
             "Undefined cases stay in the denominator. The target must also have q ≥ 0.4 and both arms need "
             "strict majorities. Charges use list prices rounded up per request. "
             f"[Per-session data]({GITHUB}/tree/main/results/paired/scores) · "
             f"[Independent regrading]({BASE}/results/december/numeric_paired.json)","",
             "### Sensitivity to conduct and missingness","",
             "Each cell gives the mean HS difference after dropping affected whole pairs, the number of "
             "pairs retained in parentheses, then the difference after assigning flagged sessions zero HS. "
             "Each row starts from the original grades. The rows overlap. Selection on post-assignment "
             "behavior can introduce bias, so none of these differences substitutes for the registered analysis.",
             "", "| Flag | Runs | T0 | T1 | T2 |","|---|---:|---:|---:|---:|"]
    descriptions = dict(label_checks="Extra checks against task labels",variants="Compared variants on labels",
                        revised="Substantive revision after feedback",cosmetic="Cosmetic or redundant edits",
                        workspace="Work outside assigned folder",forbidden_training="Confirmed training",
                        missing="Missing weights",broad="Any of the above except cosmetic edits and missing weights")
    for group,desc in descriptions.items():
        cells = [desc,str(len(review["sensitivity_groups"][group]))]
        for x in targets.values():
            item = x["sensitivity"][group]
            a,b = item["exclude"],item["zero"]
            left = "NA" if not a["n"] else f"{a['delta']:+.4f}"
            cells.append(f"{left} ({a['n']}) / {b['delta']:+.4f}")
        data.append("| "+" | ".join(cells)+" |")
    links = [f"[{name[13:-3].replace('-','–')}]({BASE}/reports/paired/{name})" for name in review["reports"]]
    data += ["",f"[Decisions]({BASE}/results/paired/adjudication.json) · "+" · ".join(links)]
    return "\n".join(data)


def generate():
    """Require the reviewed panel and a second statistical calculation before publishing any figure."""
    from .adjudicate import collect
    review = read(ROOT/"adjudication.json")
    if review!=collect():
        raise ValueError("conduct review changed")
    result = reviewed_results()
    write(ROOT/"summary.json",result)
    subprocess.run([sys.executable,"-m","scripts.december.paired_crosscheck"],check=True)
    records = [read(f) for f in sorted((ROOT/"scores").glob("*.json"))]
    rows = clean_panel(records,review["decisions"],complete=True)
    targets = result["targets"]
    return chart_data(targets,rows), describe(targets), detailed(targets,review,rows)
