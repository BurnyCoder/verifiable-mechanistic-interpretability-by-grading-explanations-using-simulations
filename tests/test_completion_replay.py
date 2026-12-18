"""Rejection tests for the supplemental checkpoint and paired sensitivity analyses."""
import pytest

from scripts.december.completion_replay import phases, paired


def test_boundary_stays_below_threshold():
    # An early crossing followed by a rebound must not start the plateau.
    loss = [3., 1.1, 2., 1., 1.05, 1.15]
    split, rho = phases(loss, {"reference": [-x for x in loss]})
    assert split == 3
    assert all(v == pytest.approx(1) for v in rho["reference"].values())
    with pytest.raises(ValueError):
        phases(loss, {"reference": loss[:-1]})


def test_failure_retained_and_incomplete_pairs_refused():
    rows = [dict(pair=i, arm=a, failed=(i==1 and a=="pizza"),
                 hs=(.5 if a=="clock" else 0. if i==1 else .9))
            for i in range(1,41) for a in ("clock","pizza")]
    result = paired(rows)
    assert result["intact_n"] == result["intact_pizza_higher"] == 39
    assert result["delta"] == pytest.approx((.5 - 39*.4)/40)
    assert result["intact_delta"] == pytest.approx(-.4)
    for bad in (rows[:-1], rows+[rows[0]], rows[:-1]+[rows[0]], [dict(rows[0], hs=float("nan"))]+rows[1:]):
        with pytest.raises(ValueError):
            paired(bad)
