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


def test_metadata_docs_and_ai_statement_compliance():
    """Verify dates, required docs, HF card example outputs, and README AI-attribution rule."""
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert not re.search(r"\b(Antigravity|Codex)\b", readme)
    paper = (REPO_ROOT / "reports" / "paper" / "paper.md").read_text(encoding="utf-8")
    assert "date: 2026-12-22" in paper
    assert "Antigravity" in paper and "## AI statement" in paper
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
