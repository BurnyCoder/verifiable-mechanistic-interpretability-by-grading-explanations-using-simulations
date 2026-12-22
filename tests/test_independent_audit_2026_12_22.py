"""Regression checks for the 2026-12-22 independent adversarial scientific audit."""

from __future__ import annotations

import json
import re

from vmi import publish
from vmi.config import REPO_ROOT


def test_antisymmetry_audit_invariants():
    """Verify exact target symmetry, 237/237 paired census, and zero soundness-ceiling violations."""
    path = REPO_ROOT / "results" / "paired" / "antisymmetry_audit.json"
    assert path.is_file()
    data = json.loads(path.read_text(encoding="utf-8"))
    s = data["summary"]
    assert s["n_valid_sessions"] == 237
    assert s["n_clock"] == 120 and s["n_pizza"] == 117
    assert s["clock_pos_broken"] == 118 and s["clock_pos_symmetric"] == 2
    assert s["pizza_pos_broken"] == 0 and s["pizza_pos_symmetric"] == 117
    assert s["clock_corr_1_minus_antisym_vs_soundness"]["mlp_post"] > 0.98
    for site, excess in s["max_soundness_bound_excess_all_237"].items():
        assert excess <= 0.0, f"Bound excess > 0 at {site}: {excess}"
    for t, row in data["targets"].items():
        assert max(row["antisym"].values()) < 1e-4, f"Target {t} not symmetric"
        assert max(row["forward_py_max_abs_diff"].values()) < 1e-12, f"forward.py mismatch on {t}"
        assert row["live_key_neurons"]["median_diff_phase_err_from_even_deg"] < 0.1
    cpi = data["compiler_pair_identity"]
    assert set(cpi) == {"T0", "T1", "T2"}
    for t, c in cpi.items():
        assert c["pre_readout_max_abs_diff"] == 0.0, f"{t} compiler pre-readout mismatch"
        assert abs(c["resid_mid_hs_diff"]) == 0.0 and abs(c["mlp_post_hs_diff"]) == 0.0
        assert c["wout_fro_ratio"] > 40.0 and c["q_clock"] < 0.4 and c["q_pizza"] < 0.4
    e3_b = data["historical_e3_compiler_t0_b_in"]
    assert e3_b["n_live_neurons"] == 387 and abs(e3_b["live_b_in_mean"]) < 1e-12


def test_web_explorer_separates_unconverged_logit_students():
    """Deep audit (2026-12-22): interactive UI must not pool unconverged logit-matched students into mean lines."""
    data = json.loads((REPO_ROOT / "docs" / "data.json").read_text(encoding="utf-8"))
    logit_refs = [r for r in data["references"] if "logit-matched" in r["kind"]]
    assert len(logit_refs) == 3
    conv = [r for r in logit_refs if r.get("converged") is True]
    unconv = [r for r in logit_refs if r.get("converged") is False]
    assert len(conv) == 1 and len(unconv) == 2
    assert conv[0]["hs"] > 0.84 and conv[0]["kl_out"] < 2e-3
    html = (REPO_ROOT / "docs" / "index.html").read_text(encoding="utf-8")
    assert "x.converged !== false" in html
    assert "r.converged === false" in html
    assert "deep-independent-audit-2026-12-22.md" in html


def test_sensitivity_h7_guards_failed_runs():
    """Deep audit (2026-12-22): grader_sensitivity must preserve `failed` and avoid reading missing weights on H7."""
    src = (REPO_ROOT / "src" / "vmi" / "sensitivity.py").read_text(encoding="utf-8")
    assert 'if k != "failed"' not in src
    assert 'weights.zeros() if r.get("failed")' in src


def test_metadata_docs_and_ai_statement_compliance():
    """Verify dates, required docs, HF card example outputs, and README AI-attribution rule."""
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert not re.search(r"\b(Antigravity|Codex)\b", readme)
    assert "twelve independent audits" in readme and "deep-independent-audit-2026-12-22.md" in readme
    paper = (REPO_ROOT / "reports" / "paper" / "paper.md").read_text(encoding="utf-8")
    assert "date: 2026-12-22" in paper
    assert "Antigravity" in paper and "## AI statement" in paper
    assert "twelve independent audits (8–19)" in paper and "deep-independent-audit-2026-12-22.md" in paper
    exps = (REPO_ROOT / "reports" / "experiments" / "experiments.md").read_text(encoding="utf-8")
    assert "04-paired/experiment.md" in exps
    cff = (REPO_ROOT / "CITATION.cff").read_text(encoding="utf-8")
    assert 'date-released: "2026-12-22"' in cff
    summary = (REPO_ROOT / "reports" / "summary.md").read_text(encoding="utf-8")
    assert "text revised 2026-12-01" not in summary
    assert (REPO_ROOT / "AGENTS.md").is_file()
    for folder in ("00-stage0-dev", "01-round1", "02-round2", "04-paired"):
        assert (REPO_ROOT / "reports" / "experiments" / folder / "learnings.md").is_file()
    card = publish._card(116, 15)
    assert "## Example model outputs (target T0)" in card
    assert "independent-audit-2026-12-22.md" in card
    assert "deep-independent-audit-2026-12-22.md" in card
