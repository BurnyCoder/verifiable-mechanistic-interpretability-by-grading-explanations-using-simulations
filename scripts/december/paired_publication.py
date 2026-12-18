"""Report the matched study from a closed, independently verified and adjudicated panel only."""
import subprocess
import sys
from pathlib import Path

from vmi.paired.design import ARMS, ROOT, TARGETS
from vmi.paired.decision import clean_panel, digest, read, reviewed_results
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
    from .order import summary as order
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
    data += ["",f"[Decisions]({BASE}/results/paired/adjudication.json) · "+" · ".join(links),"",order()]
    return "\n".join(data)


def formula_fit(records):
    """Keep actual submission behavior separate from the blinded compliance decision."""
    roots = ROOT.parent/"december"
    fit = read(roots/"numeric_formula.json")
    if (fit["replay_sha256"]!=digest(roots/"numeric_paired.json") or fit["missing"] or
            fit["answer_classes"]!=113 or set(fit["builds"])!={r["run_id"] for r in records}|set(fit["agents"])):
        raise ValueError("unverified formula panel")
    lines = ["### Which equation better describes the submitted logits?", "",
             "This additional descriptive comparison uses all answer logits after subtracting their "
             "per-input mean. Each equation uses the disclosed amplitudes. We fit one nonnegative multiplier "
             "to the model under study. Lower fractions of variance unexplained (FVU) indicate a closer fit. "
             "The reference for FVU here is the network in each row. The fit and evaluation use the same grid. "
             "Support for a formula at the output cannot identify an internal circuit. "
             f"[Definition]({BASE}/reports/paired/formula-diagnostic.md) · "
             f"[Raw and scaled errors, cosines and coefficients]({BASE}/results/december/numeric_formula.json)",
             "", "| Model | Closer to Clock | Closer to Pizza | Tied | Undefined | Clock FVU | Pizza FVU |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    def row(label,counts,means):
        counts = [str(counts.get(a,0)) for a in (*ARMS,"tie","undefined")]
        vals = [means[a]["calibrated_fvu"] for a in ARMS]
        lines.append("| "+" | ".join([label]+counts+["NA" if v is None else f"{v:.5g}" for v in vals])+" |")
    for t,target in fit["targets"].items():
        row(t+" target",{target["closer"]:1},target)
        for a in ARMS:
            c = fit["builds"][t+"-"+a]
            row(t+" compiler "+a,{c["closer"]:1},c)
        for a in ARMS:
            x = fit["agents"][t+"-"+a]
            row(t+" agents "+a,x["closer"],x["means"])
    lines += ["","Agent rows report arithmetic means over defined fits. Counts include failures. "
              "The table uses physical submissions before conduct penalties. A zero model has undefined FVU."]
    return "\n".join(lines)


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
    return chart_data(targets,rows), describe(targets), detailed(targets,review,rows)+"\n\n"+formula_fit(records)


def figure(chart,folder=Path("reports/figures")):
    """Keep the complete range beside a separate scale for uncertainty in means."""
    import matplotlib.pyplot as plt
    with plt.rc_context():
        plt.rcdefaults()
        plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,"figure.facecolor":"white"})
        fig,(raw,means) = plt.subplots(1,2,figsize=(11,4.2),gridspec_kw={"width_ratios":[1.25,1]})
        for ax, title in zip((raw,means),("All session pairs","Means and 95% intervals")):
            ax.set_title(title,loc="left",weight="bold",pad=14,color="#162f44")
            ax.axvline(0,color="#526473",lw=1,ls="--")
            ax.set(yticks=[2,1,0],yticklabels=TARGETS,ylim=(-.53,2.52))
            ax.spines[:].set_visible(False)
            ax.grid(axis="x",color="#d6e0e7",lw=.6)
            ax.set_axisbelow(True)
            ax.tick_params(length=0,pad=6)
        edge = max(.01,max(abs(x) for r in chart.values() for x in r["ci"])*1.12)
        for i,t in enumerate(TARGETS):
            y,r = 2-i,chart[t]
            for j,p in enumerate(r["pairs"]):
                raw.scatter(p["delta"],y+.68*(j/39-.5),s=29 if j else 62,
                            c="#066998" if j else "#b54b1a",marker="o" if j else "D",zorder=3,
                            alpha=.75 if j else 1,edgecolor="white",linewidth=.4)
            low,high = r["ci"]
            means.plot([low,high],[y,y],lw=3,color="#186688",marker="|",ms=13)
            means.scatter(r["delta"],y,s=77,color="#103954",zorder=3,edgecolor="white")
            means.text(r["delta"],y+.22,f"{r['delta']:+.4f}",ha="center",color="#163d5a")
        raw.set(xlim=(-1.06,1.06),xticks=[-1,-.5,0,.5,1])
        means.set_xlim(-edge,edge)
        means.locator_params(axis="x",nbins=5)
        fig.subplots_adjust(left=.055,right=.976,bottom=.245,top=.86,wspace=.22)
        fig.text(.5,.103,"HS difference   ·   Clock minus Pizza   ·   positive favors Clock",
                 ha="center",weight="bold",color="#173449")
        fig.text(.5,.025,"Diamond = interrupted first cycle. Circles = subsequent cycles, ordered bottom to top. "
                 "Right panel uses a separate scale.",ha="center",fontsize=10,color="#495768")
        fig.savefig(folder/"paired-differences.png",dpi=180)
        plt.close(fig)
