"""Deliberately damage a design, interrupt a request, or stop midway through a pair."""
import json

import pytest

from vmi.paired.design import schedule, prompt, TARGETS
from vmi.paired.analysis import analyse
from vmi.simulator.reservations import reserve, settle, balance


def test_assignment_and_matching():
    rows = schedule()
    assert rows == schedule() and len(rows) == 240
    for i in range(0, 240, 6):
        assert {r["target"] for r in rows[i:i+6]} == set(TARGETS)
        for j in range(i, i+6, 2):
            x, y = rows[j:j+2]
            assert (x["target"], x["pair"]) == (y["target"], y["pair"])
            assert {x["arm"], y["arm"]} == {"clock", "pizza"}
            a, b = [prompt(r["target"], r["arm"]) for r in (x, y)]
            assert abs(len(a)-len(b)) <= min(len(a), len(b)) * .01
            assert a != b and "cross-entropy" not in a


def test_randomization_and_missingness():
    rows = [dict(r, hs=.9 if r["arm"] == "clock" else .7) for r in schedule()]
    assert all(t["supported"] for t in analyse(rows).values())
    assert analyse(rows[:-1])[rows[-1]["target"]]["p"] is None
    with pytest.raises(ValueError):
        analyse(rows + rows[:1])
    with pytest.raises(ValueError):
        analyse([{**rows[0], "arm": "invalid"}])
    assert all(t["p"] == 1 for t in analyse([dict(r, hs=.4) for r in rows]).values())


def test_pending_spend_survives_restart(tmp_path):
    path = str(tmp_path / "ledger.jsonl")
    cfg = dict(ledger=path, run_id="a", cap_usd=10, run_cap_usd=2)
    ticket = reserve(cfg)
    assert ticket and reserve(cfg) is None
    assert balance(path)["held"] >= 1.32
    settle(cfg, ticket, dict(status=200, cost_usd=.01, usage={"output_tokens": 20000}))
    assert balance(path)["held"] == 0
    for i in range(6):
        assert reserve({**cfg, "run_id": str(i)})
    assert reserve({**cfg, "run_id": "last"}) is None
    with open(path, "a") as f:
        f.write("{")
    with pytest.raises(json.JSONDecodeError):
        balance(path)
