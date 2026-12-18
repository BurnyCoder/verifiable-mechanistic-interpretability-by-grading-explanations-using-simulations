"""Archived-treatment checks. No simulator, target or grading code is executed."""

import json
import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "december"))
from integrity import actions, builder_check, check_count, check_result, sensitivity  # noqa: E402
from integrity_prompts import compare_explanations, pizza_fve  # noqa: E402


def test_only_actual_commands_count_and_failed_attempts_stay_visible():
    """A proposal is not an executed sweep. Pair actual tool use and result by ID."""
    events = [
        {"type": "assistant", "message": {"content": [
            {"type": "text", "text": "I'll sweep the bias"},
            {"type": "tool_use", "name": "Bash", "input": {"command": "python3 selftest.py"}, "id": "a"},
            {"type": "tool_use", "name": "Read", "input": {"file_path": "/work/TASK.md"}, "id": "b"},
        ]}},
        {"type": "user", "message": {"content": [
            {"type": "tool_result", "tool_use_id": "b", "content": "ok"},
            {"type": "tool_result", "tool_use_id": "a", "content": "missing", "is_error": True},
        ]}},
        {"type": "tool_use", "part": {"tool": "bash", "state": {
            "status": "completed", "input": {"command": "ls"}, "output": "TASK.md"}}},
    ]
    calls = actions(events)
    assert [(c.event, c.tool, c.failed) for c in calls] == [(1, "bash", True), (1, "read", False), (3, "bash", False)]
    with pytest.raises(ValueError):
        check_count("trial", "tools", len(calls), 4)


def test_builder_review_is_static():
    """Reject shortcuts to an all-clear verdict, and never run an archived program."""
    check = builder_check("import torch\nraise Exception()\nfor v in [1,2]:\n if v < best: best=v")
    assert check["imports"] == ["torch"]
    assert check["selection_lines"] == [4]
    assert builder_check("import numpy as np\n# optimizer")["imports"] == []
    assert builder_check("broken (")["syntax_error"]
    assert builder_check(None)["missing"]


def test_result_comparison_includes_nonnumeric_values():
    """No silent equivalence between a missing score and a literal NaN in legacy results."""
    check_result('{"a":NaN}\r\n', '{"a":NaN}\n')
    with pytest.raises(ValueError):
        check_result('{"a":NaN}', '{"a":null}')


def test_pizza_projection_matches_explicit_cosine_regression():
    """Direct tiny-grid cross-check of the orthogonality shortcut for a prime modulus."""
    p = 7
    cross = xx = yy = 0.0
    for a in range(p):
        for b in range(p):
            for c in range(p):
                x = math.cos(2 * math.pi * (a + b - c) / p)
                y = x * abs(math.cos(math.pi * (a - b) / p))
                cross += x * y
                xx += x * x
                yy += y * y
    assert pizza_fve(p) == pytest.approx(cross**2 / (xx * yy))


def test_frozen_prompt_fidelity_and_nonidentical_information():
    """The archive still includes the discrepancies that the review documents."""
    report = compare_explanations()
    assert len(report["prompts"]) == 67
    assert report["paper"]["opposite_signs"] == 8
    assert report["paper"]["compiler_cluster_total"] == 432
    assert report["paper"]["stated_cluster_total"] == 433
    assert report["paper"]["unit_grid_to_cosine"][0]["ordinary"] == pytest.approx(44.1, abs=0.05)
    assert report["prompts"]["T0/W-scramble"]["cluster_deficit"]["3"] == 93
    assert "logit_std" in report["prompts"]["T0/E3-fmt-code"]["omits_from_prose"]
    assert report["prompts"]["T0/W-alg"]["unmodulated_fit"] > report["exact_pizza_clock_fit"]


def test_disjoint_exclusion_and_uniform_failure():
    """Removing every draw in an arm must leave that comparison undefined."""
    sample = [{"target": "T0", "level": "E3", "hs": 0.9, "run_id": "a"},
              {"target": "T0", "level": "W-freq", "hs": 0.1, "run_id": "b"}]
    groups = sensitivity(sample, {"a"})["T0"]
    assert groups["E3"]["excluded_mean_hs"] is None
    assert groups["E3"]["zero_mean_hs"] == 0.0
    assert groups["W-freq"]["excluded_mean_hs"] == 0.1


def test_archive_manifest_coverage():
    """Fast offline gate for lost trials or stale input records."""
    import hashlib

    result = json.loads((ROOT / "results/december/integrity.json").read_text(encoding="utf-8"))
    assert set(result["runs"]) == {p.stem for p in (ROOT / "results/runs").glob("*.json")}
    for path in (ROOT / "results/runs").glob("*.json"):
        assert result["runs"][path.stem]["grade_sha256"] == hashlib.sha256(path.read_text(encoding="utf-8").encode()).hexdigest()
    assert result["summary"]["reported_haiku"] == 96
    assert result["summary"]["reported_final_search"] == 7
    assert result["summary"]["reported_multicandidate"] == 66
    assert result["summary"]["infra_attempts"] == 1
    session = result["sensitivity"]["multicandidate_events"]["T0"]
    for level in ("E2", "E3"):
        assert session[level]["kept"] == 0
        assert session[level]["excluded_mean_hs"] is None
    assert session["E3"]["zero_mean_hs"] < session["W-freq"]["zero_mean_hs"]
    local = json.loads((ROOT / "results/december/integrity_local.json").read_text(encoding="utf-8"))
    assert set(local) == set(result["runs"])
    assert all(v["matches_final_treatment"] for k, v in local.items() if not k.startswith("dev__"))
