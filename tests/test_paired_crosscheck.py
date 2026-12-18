"""Entirely synthetic inputs. Never look for files from the live study."""

import json

import numpy as np
import pytest

from scripts.december.paired_crosscheck import crosscheck, holm, inference
from vmi.paired.decision import outcomes
from vmi.paired.design import schedule


def test_extreme_effects_ties_and_holm():
    zero, one = np.zeros(40), np.ones(40)
    assert inference(one, zero) == (1e-5, [1., 1.])
    assert inference(zero, one) == (1., [-1., -1.])
    assert inference(zero, zero) == (1., [0., 0.])
    assert inference(one*1e-15, zero)[0] == 1.
    assert holm([.04, .023]) == [.046, .046]
    assert holm([.009, .049]) == [.018, .049]
    assert holm([.7, .7]) == [1., 1.]


def synthetic(*, interrupted=False):
    """Include strict majority, q=0.4 boundary, unknown q and one zeroed submission."""
    manifest = schedule()
    rng = np.random.default_rng(99)
    raw = []
    for r in manifest:
        arm, pair = r["arm"], r["pair"]
        if interrupted and r["target"]=="T1" and pair==40 and arm=="pizza":
            continue
        q = (.4 if arm == "clock" else .39) if pair <= 21 else None
        raw.append(dict(r, failed=False, hs=rng.random(), kl_out=0., accuracy=1.,
                        matched_neuron_corr=.5, centred_logit_fvu=.5,
                        diagnostics=dict(distance_irrelevance=q)))
    key = next(x["run_id"] for x in raw if x["target"]=="T1" and x["pair"]==1 and x["arm"]=="clock")
    rulings = {x["run_id"]: "forbidden_training" if x["run_id"]==key else "retain" for x in raw}
    cleaned = [dict(x, failed=True, hs=0., diagnostics=None) if x["run_id"]==key else x for x in raw]
    q = {"T0": .4, "T1": .5, "T2": .39}
    targets = outcomes(cleaned, {k:v >= .4 for k,v in q.items()})
    closure = "budget" if interrupted else "complete"
    summary = json.loads(json.dumps(dict(targets=targets, n=len(raw), closure=closure)))
    return manifest, raw[::-1], q, rulings, summary


def test_reproduction_and_detect_tampering():
    manifest, raw, q, rulings, summary = synthetic()
    crosscheck(manifest, raw, q, rulings, summary)
    assert [r["manipulation_passed"] for r in summary["targets"].values()] == [True, False, False]
    t = summary["targets"]["T1"]
    for record, field, value in [(t, "p", .111111), (t, "adjusted_p", -1.),
                                 (t, "ci", [0., 0.]), (t, "manipulation_passed", True),
                                 (t["omit_first_cycle"], "delta", 2.)]:
        correct, record[field] = record[field], value
        with pytest.raises(ValueError, match=field):
            crosscheck(manifest, raw, q, rulings, summary)
        record[field] = correct
    with pytest.raises(ValueError):
        crosscheck(manifest, raw[:-1]+raw[:1], q, rulings, summary)


def test_incomplete_secondary_keeps_primary_and_blocks_adjusted_decisions():
    manifest, raw, q, rulings, summary = synthetic(interrupted=True)
    crosscheck(manifest, raw, q, rulings, summary)
    t = summary["targets"]
    assert t["T0"]["supported"] is not None
    assert t["T1"]["p"] is None and t["T2"]["supported"] is None
    t["T2"]["supported"] = True
    with pytest.raises(ValueError, match="supported"):
        crosscheck(manifest, raw, q, rulings, summary)
