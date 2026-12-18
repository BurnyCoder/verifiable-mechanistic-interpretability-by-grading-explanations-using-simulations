"""Verify the realized order of requests independently of the manifest's ordering claims."""
from collections import Counter
import json
from vmi.paired.design import ROOT, schedule


def recorded(trials,events):
    """Use event indices because the UTC timestamps only have one-second resolution."""
    held,first,last = {},{},{}
    paid, peak = 0,0
    for i,e in enumerate(events):
        name, ticket = e["run_id"],e["ticket"]
        if e["event"]=="reserve":
            if ticket in held or e["amount"]!=1500000:
                raise ValueError("unexpected hold")
            held[ticket] = name
            first.setdefault(name,i)
        elif e["event"]=="settle" and held.pop(ticket,None)==name:
            paid += e["amount"]
            last[name] = i
        else:
            raise ValueError("mismatched receipt")
        peak = max(peak,paid+len(held)*1500000)
    if held or set(first)!={r["run_id"] for r in trials} or peak>10000000:
        raise ValueError("incomplete or over-budget evidence")
    counts = Counter()
    end = -1
    for block in range(0,len(trials),6):
        group = trials[block:block+6]
        if min(first[r["run_id"]] for r in group)<=end:
            raise ValueError("overlapping cycles")
        for a,b in zip(group[::2],group[1::2],strict=True):
            if last[a["run_id"]]>=first[b["run_id"]]:
                raise ValueError("order reversal or overlap")
            counts[a["target"]] += int(a["arm"]=="clock")
        end = max(last[r["run_id"]] for r in group)
    return dict(clock_first=dict(counts),calls=len(events)//2,peak_exposure=peak/1e6,
                paid=paid/1e6,first_time=events[0]["time"],last_time=events[-1]["time"])


def summary():
    """Summarize the retrospective order and accounting checks."""
    data = recorded(schedule(),[json.loads(s) for s in (ROOT/"charges.jsonl").read_bytes().splitlines()])
    return ("The [request journal](../../../results/paired/charges.jsonl) preserves the registered order "
            "within every pair and shows no request overlap between cycles. Clock went first in "
            +", ".join(f"{n} pairs on {t}" for t,n in sorted(data["clock_first"].items()))+". "
            f"The ledger contains {data['calls']} settled requests. Charges plus open reservations "
            f"peaked at USD {data['peak_exposure']:.6f}. "
            "[Order check](../../../scripts/december/order.py) · "
            "[Registration commit](https://github.com/BurnyCoder/verifiable-mechanistic-interpretability-by-grading-explanations-using-simulations/commit/ece45951cdcb63cb5815c324bc106d35abb0b784) · "
            "[Conduct decisions before analysis](https://github.com/BurnyCoder/verifiable-mechanistic-interpretability-by-grading-explanations-using-simulations/commit/234949b930b0b83f5b5994992f2e577e021e98ca)")
