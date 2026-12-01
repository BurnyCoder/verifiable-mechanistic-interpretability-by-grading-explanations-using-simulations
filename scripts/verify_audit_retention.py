"""Verify archival content across the November audit using Git objects and saved records only.

The default comparison ends with the README restoration. Pass another full-history Git revision
to check that the same material is still present in a later edition.
"""

import json
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BEFORE = "3281193efd1a45229fd6238830e3c12f911f2f2f"
AUDITED = "a9f5a2f620de0bba902500b359ca6f3cd0a5a18e"


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def verify(after=AUDITED):
    def blob(ref, path):
        return git("show", f"{ref}:{path}")

    def data(ref, path):
        return json.loads(blob(ref, path))

    changes = [line.split("\t") for line in git("diff", "--name-status", BEFORE, after).decode().splitlines()]
    assert all(status in {"A", "M"} for status, *_ in changes), "A file was removed or moved; inspect the diff"
    print("Release paths by Git status:", dict(Counter(status for status, _ in changes)))

    for folder in ("results/runs", "results/compiler", "results/baselines", "results/explanations",
                   "results/manifests", "results/sensitivity", "logs"):
        assert git("ls-tree", "-r", BEFORE, "--", folder) == git("ls-tree", "-r", after, "--", folder), folder
    print("Unchanged run records:", len(git("ls-tree", "-r", after, "--", "results/runs").splitlines()))

    old_site, new_site = (data(r, "docs/data.json") for r in (BEFORE, after))
    for field in ("runs", "compiler", "references"):
        assert old_site[field] == new_site[field], field
        print("Unchanged explorer", field, len(new_site[field]))

    trajectory = data(BEFORE, "results/hypotheses_round1.json")["hypotheses"]["H8"]
    archive = data(after, "results/controls/trajectory_T0_round1_historical.json")
    for key in ("replacement", "rows", "spearman_hs_vs_neglog_restricted_loss"):
        assert trajectory[key] == archive[key], key
    print("Preserved historical checkpoint rows, including KL:", len(archive["rows"]))

    old_rows, new_rows = (data(r, "results/controls/clock_pizza.json")["rows"] for r in (BEFORE, after))
    for old, new in zip(old_rows, new_rows, strict=True):
        for field, value in old.items():
            assert value == new["within_tolerance_of_max" if field == "accuracy" else field], (old["name"], field)
    print("Preserved Clock/Pizza diagnostic rows, including near-tie scores:", len(old_rows))

    for name in ("examples_T0.png", "outputs_T0.png"):
        path = f"reports/figures/{name}"
        assert blob(BEFORE, path) == blob(after, path), path

    for path, pattern in (("README.md", r"^> \*.*?\* “.*$"),
                          ("reports/agent-examples.md", r"^\d+\. .+$"),
                          ("reports/agent-examples.md", r"```python\n[\s\S]*?\n```")):
        old, new = (re.findall(pattern, blob(r, path).decode(), re.MULTILINE) for r in (BEFORE, after))
        assert old and old == new, path
        print("Preserved excerpts in", path, len(new))

    markers = r"^<!-- BEGIN (.*?) -->$"
    for status, path in changes:
        if status == "M" and path.endswith(".md"):
            old, new = (Counter(re.findall(markers, blob(r, path).decode(), re.MULTILINE)) for r in (BEFORE, after))
            assert not (old - new), (path, old - new)
    print("All existing marked report sections retained.")


if __name__ == "__main__":
    verify(*sys.argv[1:])
