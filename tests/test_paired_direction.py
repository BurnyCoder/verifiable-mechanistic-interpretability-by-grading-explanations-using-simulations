"""Model-free checks for the post hoc paired direction diagnostic."""

import hashlib
import io
import json

import numpy as np
import pytest

from scripts.december import paired_direction as diagnostic


def test_hash_and_equal_positions():
    buffer = io.BytesIO()
    pos = np.zeros((3, 128))
    pos[2] = 2.
    np.savez(buffer, W_pos=pos, b_in=np.ones(512))
    raw = buffer.getvalue()
    with pytest.raises(ValueError):
        diagnostic.components(raw, "0"*64)
    result = diagnostic.components(raw, hashlib.sha256(raw).hexdigest())
    assert result["equal_positions"] and not result["zero_bias"]
    assert result["W_pos_sha256"] == hashlib.sha256(pos.tobytes()).hexdigest()
    assert result["b_in_sha256"] == hashlib.sha256(np.ones(512).tobytes()).hexdigest()


def test_direction_uses_site_means_before_comparing_arms():
    site = dict(completeness=.2, soundness=.8, harmonic=.32)
    row = {"sites": dict.fromkeys(diagnostic.SITES, site), "hs": .32}
    out = diagnostic.directions(row)
    assert out["replacement_to_target"] == pytest.approx(.2)
    assert out["target_to_replacement"] == pytest.approx(.8)
    with pytest.raises(ValueError):
        diagnostic.directions({**row, "hs": .31})
    site["harmonic"] = .5
    with pytest.raises(ValueError):
        diagnostic.directions({**row, "hs": .5})


def test_reject_partial_or_reordered_panel():
    rows = diagnostic.saved()["rows"]
    for tampered in [rows[:-1], [rows[1], rows[0], *rows[2:]]]:
        with pytest.raises(ValueError):
            diagnostic.aggregate(tampered)


def test_archived_observations_and_order_groups():
    data = diagnostic.saved()
    for r in data["rows"]:
        raw = (diagnostic.ROOT / "scores" / f"{r['run_id']}.json").read_bytes()
        assert r["record_sha256"] == hashlib.sha256(raw).hexdigest()
        grade = json.loads(raw)
        assert r.get("weight_sha256") == grade.get("weight_sha256")
        for key in ("sites", "hs", "accuracy", "failed", *diagnostic.OUTPUT):
            assert r[key] == grade[key]
    for target, result in data["targets"].items():
        assert result["counts"]["joint"] == result["successful"]["n"] == 39
        n = data["order"]["clock_first"][target]
        assert result["all"]["clock"]["n"] == result["successful"]["clock"]["n"] == n
        assert result["all"]["pizza"]["n"] == 40 - n
        assert result["successful"]["pizza"]["n"] == 39 - n


def test_joint_count_requires_every_strict_inequality():
    rows = diagnostic.saved()["rows"]
    a, b = rows[6:8]
    b["kl_out"] = a["kl_out"]
    counts = diagnostic.aggregate(rows)[a["target"]]["counts"]
    assert counts["joint"] == counts["kl_out"] == 38
    assert counts["pizza_hs"] == 39


def test_symmetric_projection_bound_needs_independent_draws():
    # Centered, equiprobable features with both orders and self-pairs represented.
    feature = np.array([[-1., 0.], [2., 3.], [-1., -3.]])
    ordered = np.array([[x, y] for x in feature for y in feature])
    predicted = ordered.mean(1, keepdims=True)
    assert 1-((ordered-predicted)**2).sum()/(ordered**2).sum() == pytest.approx(.5)
