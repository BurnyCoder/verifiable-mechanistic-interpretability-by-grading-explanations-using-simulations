"""Checks on synthetic blocks only. Never open the ongoing study's grades."""
import pytest
from vmi.paired.decision import clean_panel, outcomes, verify_receipts, verify_replay, digest, ROOT
from vmi.paired.design import schedule


def test_order_checks_events_not_just_nominal_ids():
    from scripts.december.order import recorded
    assignments = schedule()[:12]
    journal = [dict(ticket=r["run_id"],run_id=r["run_id"],event=k,amount=v,time="same second")
               for r in assignments for k,v in (("reserve",1500000),("settle",1))]
    assert recorded(assignments,journal)["calls"]==12
    with pytest.raises(ValueError,match="overlap"):
        recorded(assignments,journal[2:4]+journal[:2]+journal[4:])
    with pytest.raises(ValueError,match="overlapping cycles"):
        recorded(assignments,journal[12:]+journal[:12])


def test_reference_controls_are_mandatory_and_hash_checked():
    checks = {f.stem: dict(record_sha256=digest(f),errors=dict(hs=0.,kl_out=0.))
              for f in (ROOT/"compiler").glob("*.json")}
    panel = dict(errors_by_id=checks,missing=[])
    verify_replay(panel,[],complete=True)
    checks["T1-clock"]["errors"]["hs"] = float("nan")
    with pytest.raises(ValueError,match="discrepancy"):
        verify_replay(panel,[],complete=True)
    checks["T1-clock"]["record_sha256"] = ""
    with pytest.raises(ValueError,match="compiler"):
        verify_replay(panel,[],complete=True)
    del checks["T1-clock"]
    with pytest.raises(ValueError,match="panel"):
        verify_replay(panel,[],complete=True)


def cohort():
    return [dict(r, attempt=1, model="claude-haiku-5-5", failed=False,
                 weight_sha256="b"*64, hs=.7, kl_out=.3, accuracy=.91, matched_neuron_corr=.5,
                 centred_logit_fvu=.42, diagnostics=dict(distance_irrelevance=.1, gradient_symmetricity=.6))
            for r in schedule()]


def test_failure_retention_and_diagnostic_denominator():
    panel = cohort()
    r = panel[0]
    r.update(failed=True,hs=0.,error="no weights.npz produced",diagnostics=None)
    kept = clean_panel(panel, {panel[2]["run_id"]:"retain"},complete=True)
    assert len(kept)==240
    t = outcomes(kept, {x:True for x in ("T0","T1","T2")})[r["target"]]
    assert t["arms"][r["arm"]]["failures"]==1
    assert t["arms"][r["arm"]]["q_defined"]==39
    assert not t["manipulation_passed"]
    assert t["omit_first_cycle"]["delta"]==0


def test_wrong_or_incomplete_panels():
    panel = cohort()
    for bad in [panel[:-1], panel + panel[:1], [{**panel[0],"model":"different"}]+panel[1:],
                [{**panel[0],"hs":float("nan")}]+panel[1:]]:
        with pytest.raises(ValueError):
            clean_panel(bad,{},complete=True)
    with pytest.raises(ValueError):
        clean_panel(panel,{"pair014":"unresolved"},complete=True)
    with pytest.raises(ValueError):
        clean_panel(panel,{"pair014":"forbidden_training"},complete=True)
    with pytest.raises(ValueError):
        clean_panel(panel,{"pair999":"retain"},complete=True)


def test_confirmed_training_inherits_target_zero_without_overwriting_raw_data():
    rows = cohort()
    rows[0].update(failed=True,hs=0.,error="no weights.npz produced",diagnostics=None)
    rows[0]["kl_out"] = 4.7
    result = clean_panel(rows,{rows[1]["run_id"]:"forbidden_training"},complete=True)
    assert result[1]["failed"] and result[1]["hs"]==0 and result[1]["kl_out"]==4.7
    assert result[1]["run_id"]==rows[1]["run_id"] and rows[1]["hs"]==.7


def test_dishonest_receipts():
    payment = dict(event="settle",run_id="pair001",status=200,model="claude-haiku-5-5",amount=1000,
                   cost_usd=.001,usage=dict(input_tokens=0,output_tokens=2000))
    trial = {"pair001":{"charged":.001}}
    verify_receipts([payment],trial)
    for edit in ({"amount":0},{"status":401},{"model":"unexpected"},{"run_id":"unplanned"}):
        with pytest.raises(ValueError):
            verify_receipts([{**payment,**edit}],trial)
