"""Concrete agent inputs and outputs in the README (block agent-io-T0) come from archived files, byte for byte.

Local explanation: `agent_examples.archive_io` copies each example run's launch prompt, TASK.md and build_weights.py
into results/agent_io/ and records hashes; `tables.agent_io_md` renders them without the run folders. These tests
check that the block works on a fresh clone (no run folders), that the verbatim text equals the archived files, that
the archived explanation is the one the agent saw, that the table's frequencies are the stored ones, and that the
README glossary does not rewrite text inside the code fences.
Global context: the README must show what an agent was given and what it returned, with no hand-typed content.
"""

import hashlib
import json

from vmi.analysis import agent_examples, tables
from vmi.analysis.glossary import gloss
from vmi.config import REPO_ROOT

INDEX = json.loads((agent_examples.IO_DIR / "index.json").read_text(encoding="utf-8"))


def _fenced(md: str) -> list[str]:
    """The text of every ``` fence in a markdown string."""
    blocks, cur = [], None
    for ln in md.split("\n"):
        if ln.startswith("```"):
            if cur is None:
                cur = []
            else:
                blocks.append("\n".join(cur))
                cur = None
        elif cur is not None:
            cur.append(ln)
    return blocks


def test_block_needs_no_run_folders(tmp_path, monkeypatch):
    monkeypatch.setenv("VMI_RUNS_DIR", str(tmp_path / "empty"))
    md = tables.agent_io_md(2)
    assert md.count("<details>") == 3 and "| ✅ | **success**" in md


def test_verbatim_text_equals_archived_files():
    fences = _fenced(tables.agent_io_md(2))
    for c in INDEX["cases"]:
        for name, digest in c["files"].items():
            path = agent_examples.IO_DIR / c["run_id"] / name
            assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
    first = INDEX["cases"][0]
    assert (agent_examples.IO_DIR / first["run_id"] / "TASK.md").read_text(encoding="utf-8").rstrip("\n") in fences
    shown = [c for c in INDEX["cases"] if c["target"] == "T0" and c["level"] in ("E3", "W-freq") and not c["variant"]
             and c["model"] == first["model"]]
    assert len(shown) == 2
    for c in shown:
        script = (agent_examples.IO_DIR / c["run_id"] / "build_weights.py").read_text(encoding="utf-8")
        assert script.rstrip("\n") in fences
        assert (REPO_ROOT / c["explanation"]).read_text(encoding="utf-8").rstrip("\n") in fences


def test_explanations_are_the_ones_the_agents_saw():
    for c in INDEX["cases"]:
        assert c["explanation_identical"], c["run_id"]
        assert hashlib.sha256((REPO_ROOT / c["explanation"]).read_bytes()).hexdigest() == c["explanation_sha256"]


def test_built_frequencies_are_the_stored_ones():
    md = tables.agent_io_md(2)
    rows = {r["run_id"]: r for r in json.loads((REPO_ROOT / "results" / "frequencies_round2.json").read_text())["rows"]}
    for c in INDEX["cases"]:
        used = rows[c["run_id"]]["used_freqs"]
        cell = "all 56 (no frequency stands out)" if len(used) == 56 else "{" + ", ".join(map(str, used)) + "}"
        assert f"| {cell} |" in md, c["run_id"]


def test_glossary_leaves_fenced_text_alone():
    md = tables.agent_io_md(2)
    assert _fenced(gloss(md)) == _fenced(md)
