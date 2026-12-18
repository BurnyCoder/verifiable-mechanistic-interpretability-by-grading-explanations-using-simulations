"""Frozen paired comparison, separate from the historical analysis.

Randomize signs within adjacent pairs. For Monte Carlo permutation p-values
use the plus-one rule of https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.permutation_test.html
"""
import json
from statistics import NormalDist

import numpy as np

from .design import FREEZE, REPO_ROOT, SEED, TARGETS, schedule


def _test(d):
    """Fixed random streams for the sharp-null test and paired percentile interval."""
    observed = d.mean()
    rng = np.random.default_rng(SEED)
    signs = rng.integers(0, 2, (99999, len(d)), dtype=np.int8) * 2 - 1
    null = (signs * d).mean(axis=1)
    p = (1 + int((null >= observed - 1e-14).sum())) / 100000
    boot = np.random.default_rng(SEED + 1).choice(d, (10000, len(d))).mean(axis=1)
    return dict(delta=float(observed), p=p, ci=np.quantile(boot, [.025, .975]).tolist())


def analyse(rows):
    """Validate identities against the manifest. No interim tests or imputing absent runs."""
    expected = {r["run_id"]: r for r in schedule()}
    data = {t: {} for t in TARGETS}
    for r in rows:
        meta = expected.pop(r["run_id"], None)
        if not meta or any(r.get(k) != v for k, v in meta.items()):
            raise ValueError(f"duplicate or invalid assignment {r['run_id']}")
        if not 0 <= r["hs"] <= 1 or (r.get("failed") and r["hs"] != 0):
            raise ValueError("invalid HS or failure score")
        data[r["target"]].setdefault(r["pair"], {})[r["arm"]] = r["hs"]
    out = {}
    for t, pairs in data.items():
        d = np.array([s["clock"]-s["pizza"] for _, s in sorted(pairs.items()) if len(s) == 2])
        out[t] = dict(n_pairs=len(d), p=None, adjusted_p=None, supported=None)
        if len(d) == 40:
            out[t].update(_test(d))
    out["T0"]["adjusted_p"] = out["T0"]["p"]
    if all(out[t]["p"] is not None for t in TARGETS[1:]):
        a, b = sorted(TARGETS[1:], key=lambda t: out[t]["p"])
        out[a]["adjusted_p"] = min(1., 2 * out[a]["p"])
        out[b]["adjusted_p"] = max(out[a]["adjusted_p"], out[b]["p"])
    for row in out.values():
        if row["adjusted_p"] is not None:
            row["supported"] = row["delta"] > 0 and row["adjusted_p"] < .05
    return out


def planning():
    """Approximate power under independent Gaussian draws, estimated from historical arms only."""
    saved = REPO_ROOT / "results"
    groups = [[json.loads(p.read_text(encoding="utf-8")) for p in sorted((saved/"runs").glob(pattern))]
              for pattern in ("main__T0__E3__*.json", "controls__T0__W-alg__*.json")]
    if [len(g) for g in groups] != [3, 3]:
        raise ValueError("planning observations changed")
    sd = float(np.sqrt(sum(np.var([r["hs"] for r in g], ddof=1) for g in groups)))
    normal = NormalDist()
    runs = groups[0] + groups[1]
    ids = {r["run_id"] for r in runs}
    ledger = [json.loads(l) for l in (saved/"claude/ledger.jsonl").read_text().splitlines()]
    stats = dict(pilot_ids=sorted(ids), sd_difference=sd,
                 projected_hours=sum(r["agent"]["seconds"] for r in runs)*40/3600,
                 projected_usd=sum(r["cost_usd"] for r in ledger if r["run_id"] in ids)*40, scenarios=[])
    for factor in (1, 2, 4):
        for alpha in (.05, .025):
            se = sd * factor / np.sqrt(40)
            z = normal.inv_cdf(1-alpha)
            stats["scenarios"].append(dict(sd_factor=factor, alpha=alpha,
                mde80=(z+normal.inv_cdf(.8))*se,
                power={str(x):normal.cdf(x/se-z) for x in (0., .005, .01, .02, .05)}))
    return stats


if __name__ == "__main__":
    (FREEZE/"power.json").write_text(json.dumps(planning(),indent=2)+"\n", newline="\n")
