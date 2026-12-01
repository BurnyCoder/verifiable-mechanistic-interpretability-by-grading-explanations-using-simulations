"""Verify archival content across the November audit using Git objects and saved records only.

The default comparison ends with the README restoration. Pass another full-history Git revision
to check that the same material is still present in a later edition.
"""

import json
import math
import re
import statistics
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BEFORE = "3281193efd1a45229fd6238830e3c12f911f2f2f"
AUDITED = "a9f5a2f620de0bba902500b359ca6f3cd0a5a18e"


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def verify_trajectory(trajectory, controls):
    """Reconstruct the archived Spearman correlations using the original inclusive split."""
    loss = trajectory["restricted_loss"]
    threshold = 1.2 * min(loss)
    boundary = max(i for i, value in enumerate(loss) if value > threshold) + 1
    phase = controls["phases"]
    assert trajectory["steps"] == controls["steps"]
    assert trajectory["steps"][boundary] == phase["plateau_start_step"]
    late = boundary + 1
    assert (late, len(loss) - late) == (phase["n_formation"], phase["n_plateau"])
    neglog = [-math.log(value) for value in loss]
    curves = controls["hs"] | {r["run_id"]: r["hs"] for r in trajectory["replacements"]}
    whole = controls["rho_vs_neglog_restricted_loss"] | controls["stored_e3e4_rho"]
    segments = [(slice(None), whole), (slice(late), phase["rho_formation"]),
                (slice(late, None), phase["rho_plateau"])]
    for window, recorded in segments:
        for name, curve in curves.items():
            # https://docs.python.org/3.12/library/statistics.html#statistics.correlation
            rho = statistics.correlation(neglog[window], curve[window], method="ranked")
            assert abs(rho - recorded[name]) < 1e-12, (name, window, rho, recorded[name])
    print("Reproduced whole, early and late trajectory correlations:", len(curves) * len(segments))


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
    student_kl = [r["kl_out"] for r in new_site["references"] if r["kind"] == "logit-matched student (post hoc)"]
    print("Logit-matched student KL: arithmetic mean", statistics.mean(student_kl),
          "geometric mean", statistics.geometric_mean(student_kl))

    # Compare every original field, including the series underlying the summary correlations.
    before_h, after_h = (data(r, "results/hypotheses_round2.json")["hypotheses"] for r in (BEFORE, after))
    for hypothesis, record in before_h.items():
        for field, expected in record.items():
            measured = after_h[hypothesis][field]
            if hypothesis == "H1" and field in ("spearman_hs", "spearman_neg_kl"):
                assert measured["rho"] == expected["rho"]
                for x, y in zip(expected["ci"], measured["ci"], strict=True):
                    assert abs(x - y) <= math.ulp(x), (field, x, y)
            else:
                assert expected == measured, (hypothesis, field)
    print("Cumulative hypothesis records retaining their original measurements:", len(before_h))

    trajectory = data(BEFORE, "results/hypotheses_round1.json")["hypotheses"]["H8"]
    archive = data(after, "results/controls/trajectory_T0_round1_historical.json")
    for key in ("replacement", "rows", "spearman_hs_vs_neglog_restricted_loss"):
        assert trajectory[key] == archive[key], key
    print("Preserved historical checkpoint rows, including KL:", len(archive["rows"]))
    original_r2 = "results/controls/trajectory_T0_superseded.json"
    assert blob(BEFORE, original_r2) == blob(after, original_r2)
    print("Preserved original round-two sampled trajectory:", len(data(after, original_r2)["rows"]), "rows")
    verify_trajectory(data(after, "results/controls/trajectory_T0.json"),
                      data(after, "results/audit4/h8_positive_control.json"))

    manifests = data(after, "results/report_round1.json").get("historical_figure_manifests")
    if manifests:  # Older reporting code predates these links.
        editions = {}
        for label, url in manifests.items():
            ref, path = url.split("/blob/")[1].split("/", 1)
            names = {p.replace("\\", "/") for p in data(ref, path)["figures"]}
            files = set(git("ls-tree", "-r", "--name-only", ref, "--", "reports/figures").decode().splitlines())
            assert names <= files
            editions[label] = names
        earlier, later = editions["end_of_round"], editions["later_illustrated_edition"]
        original_names = {p.replace("\\", "/") for p in data(BEFORE, "results/report_round1.json")["figures"]}
        assert earlier < later == original_names and later - earlier == {"reports/figures/examples_T0.png"}
        print("Original end-of-round figures:", len(earlier), "Later illustrated edition:", len(later))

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
