"""Verify the frozen paired decisions after adjudication and unblinding.

Run python -m scripts.december.paired_crosscheck after summary.json exists.
Independent of the study's scoring, schedule and analysis modules. See
reports/paired/preregistration.md for the two seeds, direction and thresholds.
"""
from collections import Counter
from hashlib import sha256
from itertools import product
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import bootstrap

TARGETS, ARMS = ("T0", "T1", "T2"), ("clock", "pizza")


def inference(clock, pizza):
    """Test via sums of swapped differences. Resample paired arm scores with SciPy."""
    # A swap subtracts 2*d/n from the observed mean. Include upper-tail ties to 1e-14.
    # https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.permutation_test.html
    d = clock - pizza
    swap = np.random.default_rng(20261218).integers(2, size=(99_999, len(d)), dtype=np.int8) == 0
    hits = np.count_nonzero(np.where(swap, d, 0.).sum(axis=1) <= len(d)*5e-15)
    # https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html
    result = bootstrap((clock, pizza), lambda x, y, axis: np.mean(x-y, axis=axis),
                       paired=True, n_resamples=10_000, method="percentile", rng=20261219)
    return (int(hits)+1)/100_000, list(result.confidence_interval)


def holm(p):
    """Step-down adjustment in original order, as in R's stats::p.adjust."""
    # https://github.com/wch/r-source/blob/trunk/src/library/stats/R/p.adjust.R
    ranked = np.sort(p)*np.arange(len(p), 0, -1)
    return np.minimum(1., np.maximum.accumulate(ranked))[np.argsort(np.argsort(p))].tolist()


def check(record, **fields):
    """Validate recorded scalars, intervals and discrete counts without rounding for display."""
    for key, value in fields.items():
        if key not in record:
            raise ValueError(f"Missing {key}")
        saved = record[key]
        if isinstance(value, (float, list)):
            ok = np.shape(saved) == np.shape(value) and np.allclose(saved, value, atol=1e-13, rtol=0.)
        else:
            ok = type(saved) is type(value) and saved == value
        if not ok:
            raise ValueError(f"Disagreement on {key}: {saved} vs {value}")


def crosscheck(manifest, raw, target_q, rulings, summary):
    """Reconstruct paired estimates from assignment IDs, retaining all zero submissions."""
    expected = {r["run_id"]:r for r in manifest}
    blocks = {(r["target"], r["arm"], r["pair"]) for r in manifest}
    if len(expected)!=240 or len(manifest)!=240 or blocks != set(product(TARGETS, ARMS, range(1,41))):
        raise ValueError("Invalid manifest")
    keys = {r["run_id"] for r in raw}
    if (keys!=rulings.keys() or len(raw)!=len(keys) or not keys<=expected.keys()
            or summary["closure"] not in ("complete","budget","infrastructure")
            or (summary["closure"]=="complete" and len(raw)!=240)):
        raise ValueError("Unverified membership")
    check(summary, n=len(raw))
    panel, tests, p, delta = {}, summary["targets"], {}, {}
    for r in raw:
        rid, hs = r["run_id"], r["hs"]
        check(r, **expected[rid])
        if rulings[rid] not in ("retain","forbidden_training") or not 0<=hs<=1 or (r["failed"] and hs):
            raise ValueError(f"Invalid grade or ruling for {rid}")
        failed = r["failed"] or rulings[rid]=="forbidden_training"
        q = None if failed else r["diagnostics"]["distance_irrelevance"]
        if q is not None and not math.isfinite(q):
            raise ValueError(f"Nonfinite q for {rid}")
        side = "undefined" if q is None else ("pizza" if q < .4 else "clock")
        panel[r["target"], r["arm"], r["pair"]] = (0. if failed else hs, side, failed)
    for t in TARGETS:
        test = tests[t]
        passed = target_q[t] >= .4
        ids = [i for i in range(1,41) if all((t,a,i) in panel for a in ARMS)]
        for a in ARMS:
            rows = [v for (u,b,_),v in panel.items() if (u,b)==(t,a)]
            sides = Counter(x[1] for x in rows)
            check(test["arms"][a], n=len(rows), failures=sum(x[2] for x in rows), sides=dict(sides),
                  q_defined=len(rows)-sides["undefined"], expected_side=sides[a])
            passed = passed and len(rows)==40 and sides[a] > 20
        check(test, target_clock=target_q[t]>=.4, manipulation_passed=passed, n_pairs=len(ids))
        c, z = (np.array([panel[t,a,i][0] for i in ids]) for a in ARMS)
        for key in ("paired", "omit_first_cycle"):
            diff = {str(i):float(d) for i,d in zip(ids,c-z) if key=="paired" or i!=1}
            mean = math.fsum(diff.values())/len(diff) if diff else None
            check(test[key], differences=diff, delta=mean, n=len(diff))
        p[t] = None
        if len(ids)==40:
            p[t], ci = inference(c,z)
            delta[t] = math.fsum(c-z)/40
            check(test, ci=ci, delta=delta[t])
        elif "ci" in test or "delta" in test:
            raise ValueError("Inference for incomplete cohort")
    secondary = [p["T1"], p["T2"]]
    corrected = [p["T0"]] + (holm(secondary) if None not in secondary else [None,None])
    for t, adj in zip(TARGETS, corrected):
        decision = None if adj is None else adj < .05 and delta[t] > 0
        check(tests[t], p=p[t], adjusted_p=adj, supported=decision)


def main():
    """Require a signed-off summary tied to the independently verified grade files."""
    root = Path(__file__).resolve().parents[2]
    paired, replay = root/"results/paired", root/"results/december"
    summary = json.loads((paired/"summary.json").read_bytes())
    review = (paired/"adjudication.json").read_bytes()
    ruling = json.loads(review)
    check(summary, adjudication_sha256=sha256(review).hexdigest(), closure=ruling["closure"])
    manifest = (root/"reports/paired/manifest.jsonl").read_bytes()
    verified = json.loads((replay/"numeric_paired.json").read_bytes())
    check(verified, manifest_sha256=sha256(manifest).hexdigest())
    scores = []
    for path in (paired/"scores").glob("*.json"):
        data = path.read_bytes()
        check(verified["errors_by_id"][path.stem], record_sha256=sha256(data).hexdigest())
        scores.append(json.loads(data))
        check(scores[-1], run_id=path.stem)
    targets = json.loads((replay/"numeric_panel.json").read_bytes())["targets"]
    q = {t:targets[t]["diagnostics"]["distance_irrelevance"] for t in TARGETS}
    crosscheck(list(map(json.loads,manifest.splitlines())), scores, q, ruling["decisions"], summary)
    print(f"Verified {len(scores)} submissions, paired effects, intervals, tests, q and cycle 1 sensitivity")


if __name__ == "__main__":
    main()
