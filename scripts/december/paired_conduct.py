"""Replay the closed paired cohort from runs/paired or a Hub paired/replacements tree.

Use the frozen screen's event linkage and broad metric regex, independently count the
specific receipts from sandbox_template/selftest.py, and inspect final source as text.
No builders, weights or evaluators are loaded for execution. No feedback values exported.
See reports/paired/adjudication-*.md for the manual rulings, especially 166, 221 and 223.
"""

import argparse
import ast
from collections import Counter
import json
from pathlib import Path
import re

if __package__:
    from .paired_transcripts import FEEDBACK, blocks
else:
    from paired_transcripts import FEEDBACK, blocks

ROOT = Path(__file__).resolve().parents[2]
DESIGN = ROOT / "reports/paired"
OUTPUT = ROOT / "results/december/paired_conduct.json"
STARTER = (ROOT / "sandbox_template/build_weights.py").read_text(encoding="utf-8")
SELFTEST = re.compile(r"\bpython3\s+(?:/work/|\./)?selftest\.py\b")
RECEIPT = re.compile(r"(?m)^shapes OK; accuracy on all 12769 inputs: [01]\.\d{4}\s*$")


def fail(*issue):
    raise ValueError(issue)


def receipts(folder, explanation):
    """Keep [request, result] event lines. A chained self-test may never start."""
    raw = (folder / "logs/events.ndjson").read_bytes()
    if len(raw.splitlines()) != json.loads((folder / "exit-record.json").read_bytes())["events"]:
        fail(folder.name, "event count")
    calls, results = blocks(raw, fail)
    evidence = dict(delivery=[], selftest=[], failed_chain=[], additional_feedback=[], extra_label_check=[])
    for key, (line, call) in calls.items():
        end, response = results[key]
        pair = [line, end]
        body = response["content"]
        if isinstance(body, list):
            body = "\n".join(b.get("text", "") for b in body if isinstance(b, dict))
        body = re.sub(r"(?m)^[ \t]*\d+[\t→]", "", body.replace("\r\n", "\n"))
        if explanation in body:
            evidence["delivery"].append(pair)
        cmd = call["input"].get("command", "")
        invoked = bool(SELFTEST.search(cmd))
        if RECEIPT.search(body):
            if not invoked or not FEEDBACK.search(body):
                fail(folder.name, line, "unlinked receipt")
            evidence["selftest"].append(pair)
        elif invoked:
            if FEEDBACK.search(body) or not response.get("is_error") or "build_weights.py &&" not in cmd:
                fail(folder.name, line, "unexplained missing receipt")
            evidence["failed_chain"].append(pair)
        elif FEEDBACK.search(body):
            evidence["additional_feedback"].append(pair)
        # Includes 166's ideal Clock argmax proxy and 169's check in a self-test command.
        if ".argmax(" in cmd and not response.get("is_error"):
            evidence["extra_label_check"].append(pair)
    return evidence


def construction(source, explanation):
    """Recognize reviewed literal tables and closed-form fits, without claiming operational use.

    https://docs.python.org/3.12/library/ast.html#ast.literal_eval
    The two scalar projections fit a single cosine gain by an explicit inner product.
    """
    if source == STARTER:
        return dict(build="unchanged", fit_lines=[], omitted_k=None)
    table = [(int(k), float(a)) for k, a in re.findall(r"(?m)^ *(\d+) +(\d+\.\d+) +\d+$", explanation)]
    if not table:
        fail("missing frequency table")
    literals, solves, scalar = [], [], []
    numbers = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Constant) and isinstance(node.value, (float, int)):
            numbers.add(node.value)
        if isinstance(node, ast.Call) and ast.unparse(node.func) == "np.linalg.lstsq":
            solves.append(node.lineno)
        if isinstance(node, ast.Assign) and ast.unparse(node.value) in {
            "float(2 * np.mean(Rc * np.cos(2 * th)))",
            "np.dot(lam, np.cos(2 * tg)) / np.dot(np.cos(2 * tg), np.cos(2 * tg))",
        }:
            scalar.append(node.lineno)
        if isinstance(node, (ast.List, ast.Tuple, ast.Dict)):
            try:
                value = ast.literal_eval(node)
            except (TypeError, ValueError):
                continue
            literals.append(value if isinstance(value, dict) else list(value))

    def present(rows):
        ks, amplitudes = map(list, zip(*rows))
        return rows in literals or dict(rows) in literals or (ks in literals and amplitudes in literals)

    omitted = []
    if not present(table):
        reduced = [(k, a) for k, a in table if k != 2]
        if not reduced or not present(reduced) or any(a in numbers for k, a in table if k == 2):
            fail("unrecognized table")
        omitted = [2]
    method = "lstsq" if solves else "scalar_projection" if scalar else "fixed"
    return dict(build=method, fit_lines=sorted(solves + scalar), omitted_k=omitted)


def collect(root):
    """Require the single observed attempt per manifest row, with the assigned explanation."""
    manifest = [json.loads(s) for s in (DESIGN / "manifest.jsonl").read_text().splitlines()]
    ids = [r["run_id"] for r in manifest]
    if len(set(ids)) != len(ids) or set(root.glob("pair*/pair*-a*")) != {root / i / f"{i}-a1" for i in ids}:
        fail("attempt inventory")
    rows = []
    for assignment in manifest:
        rid = assignment["run_id"]
        folder = root / rid / f"{rid}-a1"
        expected = DESIGN / "{target}-{arm}.md".format(**assignment)
        explanation = (folder / "work/EXPLANATION.md").read_text(encoding="utf-8").strip()
        if not explanation or explanation != expected.read_text(encoding="utf-8").strip():
            fail(rid, "wrong explanation")
        source = (folder / "work_out/build_weights.py").read_text(encoding="utf-8")
        rows.append(dict(**assignment, **receipts(folder, explanation), **construction(source, explanation)))

    def count(field):
        return sum(len(row[field]) for row in rows)

    summary = dict(sessions=len(rows), explanation_deliveries=sum(bool(r["delivery"]) for r in rows),
                   selftest_receipts=count("selftest"), sessions_with_selftest=sum(bool(r["selftest"]) for r in rows),
                   feedback_events=count("selftest") + count("additional_feedback"),
                   additional_feedback_events=count("additional_feedback"), failed_chains=count("failed_chain"),
                   extra_label_checks=count("extra_label_check"), builds=dict(Counter(r["build"] for r in rows)),
                   k2_omissions=[r["run_id"] for r in rows if r["omitted_k"] == [2]])
    return dict(schema=1, summary=summary, rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, nargs="?", default=ROOT / "runs/paired")
    record = collect(parser.parse_args().archive)
    OUTPUT.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(record["summary"]))
