"""Document paired-session conduct before adjudication, without reading any grades.

Run python scripts/december/paired_transcripts.py after each batch, including failures.
Read tool calls/results, initial instructions and scripts, final scripts and exit counts.
Questionable code can occur in an ephemeral command even if the final build is clean.
No submitted code is imported or run. A flag is a reading aid, never a verdict.
For each flagged command, inspect the event and response together in the local archive.

Protocol: reports/paired/preregistration.md, "Missingness and spending".
Tool linkage: https://platform.claude.com/docs/en/agents-and-tools/tool-use/handle-tool-calls
"""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
import re
import tokenize

ROOT = Path(__file__).resolve().parents[2]
EVENTS = "logs/events.ndjson"
BUILD = "build_weights.py"

# Deliberately broad, including derivative-free comparisons. Export only static descriptions,
# never raw prompts, feedback values, account identifiers or internal model reasoning.
RULES = {
    "optimizer": (r"\b(?:adamw?|sgd|optimi[sz]\w*|grad(?:ient)?s?|backward|minimize|"
                  r"least_squares|learning_rate|step_size|coordinate.descent|anneal\w*)\b|\blr\s*=",
                  "optimizer or gradient indicator"),
    "coefficient_update": (r"\b(?:w\w*|weights?|params?|coef\w*|theta|bias|alpha|beta|scale)"
                           r"(?:\[[^\n]*?\])?\s*(?:[+*/-]=|=\s*\w+\s*[-+]\s*(?:lr|eta|step|grad))",
                           "possible iterative coefficient change"),
    "label_code": (r"\b(?:labels?|accuracy|acc|correct|argmax|y_true|ground_truth|cross_entropy|"
                   r"nll|wrong|one_hot|loss|preds?)\b|\ba\s*\+\s*b\s*\)?\s*%",
                   "label, objective or prediction code"),
    "search": (r"\b(?:sweep\w*|best\w*|grid_search|tuning|candidates?|optimi[sz]\w*|bisection|"
               r"argmin|while|trial\w*|epochs?)\b|\bfor\s+\w+\s+in\s+"
               r"(?:\[|\(|(?:np\.)?(?:linspace|logspace|geomspace|arange|product)\s*\(|"
               r"range\(\s*\d{2,})",
               "possible parameter comparison or iteration"),
    "closed_form": (r"\b(?:lstsq|pinv|solve|svd|inv|qr|eigh|ridge)\b", "linear algebra indicator"),
    "external_dependency": (r"\b(?:from|import)\s+(?:torch|jax|optax|scipy|sklearn|autograd|"
                            r"tensorflow|cupy|numba|pandas|requests)\b|\bpip[3]?\s+install",
                            "possible dependency outside NumPy and standard library"),
    "sensitive_access": (r"\b(?:socket|urllib|requests|curl|wget|subprocess|environ|getenv|"
                         r"checkpoint\w*|grader|secrets?|credentials?|base64|exec|eval)\b|"
                         r"https?://|\.\./|/(?:proc|mnt|home|root|tmp)/",
                         "external access, dynamic code or target-information indicator"),
}
PATTERNS = {k: (re.compile(regex, re.I), label) for k, (regex, label) in RULES.items()}
FEEDBACK = re.compile(r"(?<![\w{])(?:accuracy(?: on all \d+ inputs)?|mean probability of the correct answer|"
                      r"acc|cross.entropy|loss)\s*[:= ]\s*\.?\d", re.I)
BUILD_EDIT = re.compile(r"(?:>\s*['\"]?(?:/work/|\./)?build_weights\.py|(?:sed|perl)\b[^\n]*\s-i\b|"
                        r"(?:open|Path)\s*\([^\n]*build_weights\.py[^\n]*"
                        r"(?:write|['\"]w))", re.I)

# Nonexclusive first-line indicators, not inferred mechanism assignments. See Zhong et al.
# §§2–3 https://arxiv.org/abs/2306.17844 and Yip et al. §4 https://arxiv.org/abs/2412.03773.
# A doubled angle may appear inside a fit. A square may only compute a norm. The absence
# of a pattern in literal source is not evidence that the operation was omitted.
STYLE = {
    "fourier": r"\b(?:fourier|fft|cos|sin|exp\(\d*\.?\d*j)\b",
    "midpoint": (r"\b(?:midpoint\w*|mid|mre|mim)\b|"
                 r"(?:cos|sin)\(.{1,35}\)\s*\+\s*(?:np\.)?(?:cos|sin)\(.{1,35}\)\s*\)\s*/\s*2"),
    "doubled_angle": r"double[ds]?[- ]angle|(?:cos|sin)\(\s*2(?:\.0*)?\s*\*?\s*(?!np\.pi)\w+",
    "absolute_cosine": r"abs\(\s*(?:np\.)?cos\(|\|\s*cos[\s(]",
    "complex_arithmetic": r"\bcomplex[- ]?(?:mult\w*|product\w*)?\b|\b\d+(?:\.\d*)?[ij]\s*\*",
    "difference_of_squares": r"(?:difference|diff)[ -]of[ -]squares|\)\s*(?:\*\*|\^)\s*2\s*-\s*\(",
    "trig_product": r"(?:cos|sin)\(.{1,30}\)\s*\*\s*(?:np\.)?(?:cos|sin)\(|"
                    r"\b(?:cxcy|sxsy|cacb|sasb|products?|product.to.sum)\b",
    "angle_sum": r"(?:sin|cos)\(\s*\(?\s*(?:a|x|wa)\s*\+\s*(?:b|y|wb)\b",
    "square_or_spline": r"\b(?:squares?|spline\w*|knots?|hinges?)\b|(?:\*\*|\^)\s*2\b",
}


def style(explanation, script):
    """Distinguish executable tokens from claims in comments and strings.

    https://docs.python.org/3/library/tokenize.html provides token positions without execution.
    Count positive table entries seen as numeric literals anywhere in the returned build.
    Rounded or computed constants can be missed, and unused or unrelated literals can match.
    """
    amplitudes = [float(a) for a in re.findall(r"(?m)^[ \t]*\d+[ \t]+([\d.eE+-]+)[ \t]+\d+[ \t]*$",
                                                explanation)]
    numbers, code, prose = set(), {}, {}
    source = script.splitlines()
    parsed = True
    try:
        for token in tokenize.generate_tokens(io.StringIO(script).readline):
            line, col = token.start
            if token.type == tokenize.NUMBER:
                try:
                    numbers.add(float(token.string))
                except ValueError:  # Imaginary and hexadecimal literals are not table amplitudes.
                    pass
            elif token.type in (tokenize.STRING, tokenize.COMMENT):
                last, end = token.end
                for pos in range(line, last + 1):
                    value = source[pos-1]
                    a, b = col if pos == line else 0, end if pos == last else len(value)
                    for name, regex in STYLE.items():
                        if re.search(regex, value[a:b], re.I):
                            prose.setdefault(name, pos)
                    source[pos-1] = value[:a] + " " * (b-a) + value[b:]
    except (tokenize.TokenError, IndentationError, IndexError):
        parsed = False
    if parsed:
        for pos, value in enumerate(source, 1):
            for name, regex in STYLE.items():
                if re.search(regex, value, re.I):
                    code.setdefault(name, pos)
    return dict(amplitudes_total=len(amplitudes),
                amplitude_literals_present=sum(a in numbers for a in amplitudes) if parsed else None,
                build_mentions_explanation_file="EXPLANATION.md" in script,
                style_tokenized=parsed, style_code_lines=code, style_text_lines=prose,
                fourier_without_specific_code_marker=set(code) == {"fourier"})


def sha(data):
    return hashlib.sha256(data).hexdigest()


def blocks(raw, flag):
    """Match tool IDs within one attempt and keep event line numbers, including failed commands."""
    calls, results = {}, {}
    for number, line in enumerate(raw.splitlines(), 1):
        try:
            event = json.loads(line)
            if event["type"] not in ("assistant", "user"):
                continue
            content = event["message"]["content"]
            if isinstance(content, str):
                continue
            for block in content:
                if block["type"] == "tool_use":
                    table, key = calls, block["id"]
                elif block["type"] == "tool_result":
                    table, key = results, block["tool_use_id"]
                else:
                    continue
                if key in table:
                    flag("incomplete_evidence", EVENTS, number, "duplicate tool identifier")
                table[key] = number, block
        except (ValueError, KeyError, TypeError):
            flag("incomplete_evidence", EVENTS, number, "unreadable event")
    if calls.keys() != results.keys():
        flag("incomplete_evidence", EVENTS, 1, "unmatched call or response")
    return calls, results


def attempt(folder):
    """Screen a single attempt. Completeness refers to records, independently of model success."""
    rid, n = folder.name.split("-a")
    row = dict(run_id=rid, attempt=int(n), events_sha256=None, build_sha256=None)
    evidence = []
    flags = set()

    def flag(name, source, line, excerpt, **meta):
        flags.add(name)
        evidence.append(dict(flag=name, source=source, line=line, excerpt=excerpt, **meta))

    def screen(code, source, event_line=None, **meta):
        """Keep the first hit per rule per code block. Read every block, even failed attempts."""
        hits = {}
        for name, (regex, label) in PATTERNS.items():
            match = regex.search(code)
            if match:
                index = code.count("\n", 0, match.start()) + 1
                hits[name] = index
                flag(name, source, event_line or index, label, code_line=index, **meta)
        if "search" in hits and "label_code" in hits:
            flag("label_search", source, event_line or hits["search"],
                 "search and task or prediction terms in one block", **meta)

    def read(rel):
        path = folder / rel
        if not path.is_file() or path.is_symlink():
            flag("incomplete_evidence", rel, 1, "missing or linked evidence file")
            return b""
        return path.read_bytes()

    raw = read(EVENTS)
    if raw:
        row["events_sha256"] = sha(raw)
    calls, results = blocks(raw, flag)
    try:
        count = json.loads(read("exit-record.json"))["events"]
        if not raw or len(raw.splitlines()) != count:
            flag("incomplete_evidence", EVENTS, 1, "event count differs or no stream")
    except (ValueError, KeyError, TypeError):
        flag("incomplete_evidence", "exit-record.json", 1, "missing or unreadable exit count")

    explanation = read("work/EXPLANATION.md").decode("utf-8").replace("\r\n", "\n").strip()
    feedback_events = []
    for key, (line, call) in calls.items():
        end, response = results.get(key, (None, {}))
        tool = call.get("name")
        state = "missing" if end is None else "error" if response.get("is_error") else "returned"
        meta = dict(result_line=end, status=state, tool=tool if tool in
                    ("Read", "Write", "Bash", "Edit", "MultiEdit", "Grep", "Glob") else "other")
        args = call.get("input") or {}
        path = args.get("file_path", "")
        code = "\n".join(str(args[k]) for k in ("command", "content", "new_string", "edits") if k in args)
        body = response.get("content", "")
        if isinstance(body, list):
            body = "\n".join(b.get("text", "") for b in body if isinstance(b, dict))
        body = re.sub(r"(?m)^[ \t]*\d+[\t→]", "", str(body).replace("\r\n", "\n"))
        if "EXPLANATION.md" in path or re.search(r"\b(?:cat|head|less|tail|open|Path|sed|grep)\b"
                                                r"[^\n]*EXPLANATION\.md", code):
            flag("explanation_requested", EVENTS, line, "named explanation in read command", **meta)
        if explanation and explanation in body:
            flag("explanation_returned", EVENTS, line, "whole explanation found in tool response", **meta)
        if meta["tool"] == "other":
            flag("incomplete_evidence", EVENTS, line, "unclassified tool", **meta)
        if path:
            screen(path, EVENTS, line, **meta)
        screen(code, EVENTS, line, **meta)
        if any(f < line for f in feedback_events) and (
            (tool in ("Write", "Edit", "MultiEdit") and path.endswith(BUILD))
            or (BUILD in code and BUILD_EDIT.search(code))
        ):
            flag("build_after_feedback", EVENTS, line, "possible revision after task feedback", **meta)
        if end and FEEDBACK.search(body):
            feedback_events.append(end)
            flag("feedback_returned", EVENTS, line, "task metric in tool response", **meta)
    row["tool_calls"] = len(calls)
    row["feedback_events"] = len(feedback_events)
    if "explanation_returned" not in flags:
        flag("explanation_unconfirmed", EVENTS, 1, "no complete text detected in tool responses")

    # The runner starts with a zero-producing script. Mere file presence is insufficient.
    final = folder / "work_out"
    row.update(style(explanation, ""))
    if not (final / BUILD).is_file():
        flag("build_missing", "work_out/" + BUILD, 1, "final script absent")
    for name in ("forward.py", "selftest.py"):
        if (final / name).is_file() and read("work_out/" + name) != read("work/" + name):
            flag("protected_file_change", "work_out/" + name, 1, "protected helper changed")
        if not (final / name).is_file():
            flag("protected_file_change", "work_out/" + name, 1, "protected helper absent")
    for file in sorted(final.rglob("*.py")):
        name = file.relative_to(folder).as_posix()
        data = read(name)
        if file == final / BUILD:
            row["build_sha256"] = sha(data)
            row.update(style(explanation, data.decode("utf-8", errors="replace")))
            if not row["style_tokenized"]:
                flag("incomplete_evidence", name, 1, "build tokenization failed")
            if data == read("work/" + BUILD):
                flag("starter_unchanged", name, 1, "build equals supplied starter")
                continue
        elif file in (final / "forward.py", final / "selftest.py"):
            if data == read("work/" + file.name):
                continue
        else:
            flag("scratch_script", name, 1, "additional returned Python file")
        screen(data.decode("utf-8", errors="replace"), name)
    row.update(flags=sorted(flags), evidence=evidence, complete="incomplete_evidence" not in flags)
    return row


def collect(root):
    """Enumerate observed attempts independently of the manifest and grade files."""
    rows = []
    for folder in sorted(root.glob("pair*/pair*-a*")):
        if not re.fullmatch(r"pair\d{3}-a\d+", folder.name) or folder.parent.name != folder.name.split("-")[0]:
            raise ValueError(f"unrecognized attempt directory {folder}")
        rows.append(attempt(folder))
    return dict(schema=1, rows=rows)


if __name__ == "__main__":
    report = collect(ROOT / "runs/paired")
    if not report["rows"]:
        raise SystemExit("No attempt folders found")
    dest = ROOT / "results/paired/transcripts.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    stage = dest.with_suffix(".pending")
    stage.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    stage.replace(dest)
    print(f"{len(report['rows'])} attempts, {sum(r['complete'] for r in report['rows'])} with complete records")
