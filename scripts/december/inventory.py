"""Independent coverage inventory, anchored in Git objects rather than a mutable working directory."""
from collections import Counter
import json
from pathlib import Path
import subprocess

BASE = "9400965cce4dbb2e251f43b2faff1026c7b9878c"
OUT = Path("results/december/inventory.json")


def coverage(path):
    if path.startswith(("reports/reviews/", "scripts/audit", "results/audit","results/scientific-audit/")) or any(
            x in path for x in ("scientific_audit","audit_reporting","claim_ledger","test_audit","test_saved_science")):
        return "prior review excluded from evidence"
    if path.startswith("results/explanations/"):
        return "explanation consistency checks and numerical replay"
    if path.startswith(("results/runs/", "results/runs_infra_failed/", "results/manifests/", "results/claude/")):
        return "run and manifest reconciliation"
    if path.startswith(("results/compiler/", "results/baselines/", "results/controls/")):
        return "metric or statistical reconstruction, scope in numerical and statistical reviews"
    if path.startswith(("reports/figures/", "docs/figures/")) or path.endswith("paper.pdf"):
        return "retained publication graphic or document, compare rendered revision"
    if path.startswith(("results/agent_io/", "sandbox_template/")):
        return "task and example provenance, archived text retained"
    if path.startswith("tests/"):
        return "regression suite, independent evidence provided separately"
    if path.startswith(("src/", "scripts/")):
        return "implementation inventory, targeted review and tests, no line-by-line certification"
    if path.startswith(("reports/", "docs/")) or path=="README.md":
        return "publication cross-check, historical notes retain contemporary interpretations"
    return "inventory only, no separate verification of all claims"


def inventory():
    tree = subprocess.check_output(["git","ls-tree","-rlz",BASE]).decode()
    files = []
    for line in tree.strip("\0").split("\0"):
        meta, name = line.split("\t",1)
        mode, kind, oid, size = meta.split()
        if kind != "blob" or not Path(name).is_file():
            raise ValueError(f"baseline file absent: {name}")
        label = coverage(name)
        files.append(dict(path=name, git_blob=oid, mode=mode, bytes=int(size), coverage=label))
    if len(files)!=638 or len({r["path"] for r in files})!=len(files):
        raise ValueError("unexpected frozen tree")
    return dict(commit=BASE, counts=Counter(r["coverage"] for r in files), files=files)


if __name__ == "__main__":
    OUT.write_text(json.dumps(inventory(),indent=2)+"\n",encoding="utf-8",newline="\n")
