"""Apply a documented, grade-blind conduct review before running the frozen statistical test.

See reports/paired/preregistration.md. Never use a diagnostic or an agent's prose to
override a submitted weight file. Confirmed training is a separate adjudication decision.
"""
from collections import Counter
import hashlib
import json
import math
from statistics import mean

from .analysis import analyse
from .design import ARMS, FREEZE, MODEL, REPO_ROOT, ROOT, TARGETS, schedule
from ..simulator.reservations import balance
from ..simulator.anthropic_proxy import price

METRICS = ("hs", "kl_out", "accuracy", "matched_neuron_corr", "centred_logit_fvu")


def clean_panel(rows, decisions, *, complete):
    """Reject ambiguous membership. The original, unpenalized grades remain intact on disk."""
    records = {r["run_id"]:r for r in rows}
    expected = {r["run_id"]:r for r in schedule()}
    if (len(records)!=len(rows) or not decisions.keys() <= records.keys()
            or not records.keys() <= expected.keys() or (complete and records.keys()!=expected.keys())):
        raise ValueError("incomplete or duplicate grade panel")
    zero = {}
    for key, r in records.items():
        if (any(r.get(f)!=v for f,v in expected[key].items()) or r.get("model")!=MODEL
                or r["attempt"] not in (1,2) or not 0<=r["hs"]<=1 or not 0<=r["accuracy"]<=1
                or not math.isfinite(r["kl_out"]) or r["kl_out"] < -1e-12):
            raise ValueError(f"unverified submission {key}")
        if r["failed"]:
            if not r.get("error") or r["hs"] != 0:
                raise ValueError("failure must have a reason and the zero-model score")
            zero[r["target"]] = r
        elif len(r.get("weight_sha256",""))!=64:
            raise ValueError("submission missing digest")
    cleaned = []
    for key, r in sorted(records.items()):
        ruling = decisions.get(key,"retain")
        if ruling == "forbidden_training":
            # Use a verified zero-model grade on the same target, never a cross-target transplant.
            source = zero.get(r["target"])
            if source is None:
                raise ValueError("a verified zero comparator for this target is required")
            r = {**r, **{k:source[k] for k in METRICS}, "diagnostics":None,
                 "failed":True, "error":"forbidden training"}
        elif ruling != "retain":
            raise ValueError(f"unresolved ruling {key}")
        cleaned.append(r)
    return cleaned


def describe(rows):
    """Count all assigned failures in the denominator. Undefined diagnostics stay undefined."""
    diags = [(r.get("diagnostics") or {}) if not r["failed"] else {} for r in rows]
    sides = ["undefined" if (v:=d.get("distance_irrelevance")) is None
             else "clock" if v>=.4 else "pizza" for d in diags]
    means = {}
    for k in (*METRICS,"distance_irrelevance","gradient_symmetricity"):
        values = [x[k] for x in (rows if k in METRICS else diags) if x.get(k) is not None]
        means[k] = dict(n=len(values), mean=mean(values) if values else None)
    return dict(n=len(rows),failures=sum(r["failed"] for r in rows), metrics=means,
                q_defined=len(rows)-sides.count("undefined"), sides=Counter(sides),
                expected_side=sum(r["arm"]==q for r,q in zip(rows,sides)))


def sensitivity(rows, drop, *, zero=False):
    """Descriptive differences only. Removing a session removes its pair unless assigned zero."""
    blocks = {}
    for r in rows:
        flagged = r["run_id"] in drop
        if not flagged or zero:
            blocks.setdefault(r["pair"],{})[r["arm"]] = 0. if flagged else r["hs"]
    diffs = {i:x["clock"]-x["pizza"] for i,x in blocks.items() if len(x)==2}
    return dict(n=len(diffs),delta=mean(diffs.values()) if diffs else None,differences=diffs)


def outcomes(rows, target_clock):
    tests = analyse(rows)
    for t, test in tests.items():
        here = [r for r in rows if r["target"]==t]
        arms = {a:describe([r for r in here if r["arm"]==a]) for a in ARMS}
        passed = target_clock[t] and all(x["expected_side"]>20 and x["n"]==40 for x in arms.values())
        first = {r["run_id"] for r in here if r["pair"]==1}
        test.update(arms=arms, target_clock=target_clock[t], manipulation_passed=passed,
                    omit_first_cycle=sensitivity(here,first), paired=sensitivity(here,set()))
    return tests


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_replay(verified, trial_ids, *, complete):
    """Require the six reference controls and scores from exactly the signed trials."""
    controls = {f"{t}-{a}" for t in TARGETS for a in ARMS}
    checks = verified["errors_by_id"]
    if set(checks)!=set(trial_ids)|controls or (complete and verified["missing"]):
        raise ValueError("unverified regrade panel")
    for k in controls:
        if checks[k]["record_sha256"]!=digest(ROOT/"compiler"/f"{k}.json"):
            raise ValueError("unverified compiler score")
    if any(not 0<=err["errors"][k]<=1e-7 for err in checks.values() for k in ("hs","kl_out")):
        raise ValueError("independent score discrepancy")


def read(path):
    return json.loads(path.read_bytes())


def verify_receipts(events, trials):
    """Reprice every settled response and check that all closed sessions actually reached the provider."""
    paid, reached = Counter(), set()
    ids = {x["run_id"] for x in schedule()}
    for event in events:
        key = event["run_id"]
        if key not in ids:
            raise ValueError("unplanned expenditure")
        if event["event"] != "settle":
            continue
        charge = price(MODEL,event["usage"])
        if (event["model"]!=MODEL or not math.isclose(event["cost_usd"],charge,rel_tol=1e-10)
                or math.ceil(charge*1e6)!=event["amount"]):
            raise ValueError("unreconciled token charge")
        paid[key] += event["amount"]
        if event["status"]==200:
            reached.add(key)
    if sum(paid.values())>10000000 or any(x>2000000 for x in paid.values()):
        raise ValueError("spend exceeds registration")
    if any(key not in reached or paid[key]/1e6!=r["charged"] for key,r in trials.items()):
        raise ValueError("unverified usage")


def reviewed_results():
    """Require a signed-off transcript panel and frozen dispositions before accessing grades."""
    review = read(ROOT/"adjudication.json")
    journal = ROOT/"charges.jsonl"
    traces = ROOT/"transcripts.json"
    collection = read(ROOT/"collection.json")
    if (review["closure"] not in ("complete","budget","infrastructure") or
            review["transcript_sha256"]!=digest(traces) or review["ledger_sha256"]!=digest(journal)
            or not review["reports"] or any(digest(FREEZE/name)!=value for name,value in review["reports"].items())
            or balance(journal)!=collection["balance"] or (review["closure"]=="complete" and balance(journal)["held"])):
        raise ValueError("missing or stale adjudication")
    trials = {x["run_id"]:x for x in collection["completed"]}
    verify_receipts([json.loads(l) for l in journal.read_bytes().splitlines()],trials)
    if len(trials)!=len(collection["completed"]) or trials.keys()!=review["decisions"].keys():
        raise ValueError("trial lacks signed ruling")
    events = read(traces)["rows"]
    attempts = {(x["run_id"],x["attempt"]):x for x in events}
    if len(attempts)!=len(events) or not all(attempts[(k,r["attempt"])]["complete"] for k,r in trials.items()):
        raise ValueError("incomplete attempt evidence")
    verified = read(REPO_ROOT/"results/december/numeric_paired.json")
    verify_replay(verified,trials,complete=review["closure"]=="complete")
    if any(not set(keys) <= trials.keys() for keys in review["sensitivity_groups"].values()):
        raise ValueError("unknown run in sensitivity group")
    if verified["manifest_sha256"]!=digest(FREEZE/"manifest.jsonl"):
        raise ValueError("independent replay covers a different manifest")
    raw = []
    for path in sorted((ROOT/"scores").glob("*.json")):
        key = path.stem
        if key not in trials or verified["errors_by_id"][key]["record_sha256"]!=digest(path):
            raise ValueError(f"unverified grade {key}")
        r = read(path)
        if r["run_id"]!=key or r["attempt"]!=trials[key]["attempt"] or r["cost_usd"]!=trials[key]["charged"]:
            raise ValueError("receipt mismatch")
        raw.append(r)
    if {r["run_id"] for r in raw}!=trials.keys():
        raise ValueError("incomplete signed panel")
    rows = clean_panel(raw,review["decisions"],complete=review["closure"]=="complete")
    targets = {r["name"]:r["distance_irrelevance"]>=.4
               for r in read(REPO_ROOT/"results/controls/clock_pizza.json")["rows"] if r["kind"]=="target"}
    tests = outcomes(rows,targets)
    for t, result in tests.items():
        groups = dict(review["sensitivity_groups"])
        groups["forbidden_training"] = [k for k,v in review["decisions"].items() if v=="forbidden_training"]
        here = [r for r in raw if r["target"]==t]
        result["sensitivity"] = {name:dict(exclude=sensitivity(here,ids),zero=sensitivity(here,ids,zero=True))
                                 for name,ids in groups.items()}
    return dict(n=len(rows), closure=review["closure"], targets=tests,
                adjudication_sha256=digest(ROOT/"adjudication.json"))
