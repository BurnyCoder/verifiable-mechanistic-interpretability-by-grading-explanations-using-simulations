"""Reconcile trial records, simulator tool use, final scripts and actual inputs.

Offline. Run with the pinned Hub snapshot's replacements folder. Optional --runs
checks the unexported pre/post sandbox folders too, without making the public
record depend on access to them. Never import or execute the archived scripts.
Event layouts: https://code.claude.com/docs/en/headless and src/vmi/simulator/runner.py.
"""

import argparse
import ast
import gzip
import hashlib
import json
import re
import statistics
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

if __package__:
    from .integrity_evidence import FINAL, REVISION, WITNESSES
    from .integrity_prompts import ROOT, compare_explanations, read, same, sha
else:
    from integrity_evidence import FINAL, REVISION, WITNESSES
    from integrity_prompts import ROOT, compare_explanations, read, same, sha

RESULTS = ROOT / "results"
OUT = RESULTS / "december"
# SHA-256 of sorted JSON {relative path: object ID}, independently retrieved from
# https://huggingface.co/api/models/BurnyCoder/grading-explanations-by-simulation/tree/d70c8d32fec377665c28d7a4926aa5b305af1abd/replacements?recursive=true
# Use the content SHA-256 for LFS blobs and the Git blob ID otherwise.
INVENTORY = "9f6551c6e31ccf9b3ac9e9d8c96e92932207ee83b3d2c9379a5d259d74c891ad"
TRAINING = {"torch", "tensorflow", "jax", "optax", "autograd", "sklearn", "scipy"}
# These indicators are triage aids. Absence of a pattern cannot prove absence of leakage.
INDICATORS = re.compile(r"\b(?:curl|wget|socket|https?|autograd|scipy|torch|jax|tensorflow|"
                        r"backward|adam|lbfgs|sklearn)\b|/(?:proc|mnt|home)/", re.I)


@dataclass(frozen=True)
class Call:
    event: int
    tool: str
    args: dict
    response: str
    failed: bool


def actions(events):
    """Recover actual tool inputs and pair replies for both historical event layouts."""
    outputs = {b["tool_use_id"]: b for e in events if e["type"] == "user"
               for b in e["message"]["content"] if isinstance(b, dict) and b.get("type") == "tool_result"}
    calls = []
    for i, event in enumerate(events, 1):
        if event["type"] == "assistant":
            for block in event["message"]["content"]:
                if block["type"] == "tool_use":
                    reply = outputs.get(block["id"])
                    calls.append(Call(i, block["name"].lower(), block["input"], str((reply or {}).get("content", "")),
                                      reply is None or bool(reply.get("is_error"))))
        if event["type"] == "tool_use":
            part = event["part"]
            state = part["state"]
            calls.append(Call(i, part["tool"].lower(), state.get("input") or {}, str(state.get("output", "")),
                              state.get("status") != "completed"))
    return calls


def check_count(key, label, actual, expected):
    same(actual, expected, key + " " + label)


def check_result(left, right):
    """Compare serialized records to retain even legacy NaNs and explicit nulls."""
    same(left.replace("\r\n", "\n"), right.replace("\r\n", "\n"), "exported grade")


def verify_inventory(archive):
    """Pin human annotations to the exact public byte streams, including gzip headers."""
    inventory = {}
    for path in archive.glob("*/*"):
        if not path.is_file() or path.parent.name.startswith("."):
            continue
        body = path.read_bytes()
        if path.suffix in {".npz", ".gz"}:
            oid = hashlib.sha256(body).hexdigest()
        else:
            oid = hashlib.sha1(f"blob {len(body)}\0".encode() + body).hexdigest()
        inventory[path.relative_to(archive).as_posix()] = oid
    same(sha(json.dumps(inventory, sort_keys=True)), INVENTORY, "pinned Hub file inventory")
    return len(inventory)


def builder_check(source):
    """Record imports and conditional selection for human review, never run code."""
    if source is None:
        return {"missing": True}
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return {"syntax_error": exc.lineno}
    imports = set()
    choices = []
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            imports.update(a.name.split(".")[0] for a in n.names)
        if isinstance(n, ast.ImportFrom):
            imports.add((n.module or "").split(".")[0])
        if isinstance(n, ast.If) and any(isinstance(v, ast.Name) and v.id.startswith("best") for v in ast.walk(n.test)):
            choices.append(n.lineno)
    return {"sha256": sha(source), "imports": sorted(imports & TRAINING),
            "selection_lines": sorted(choices), "loops": sum(isinstance(n, (ast.For, ast.While)) for n in ast.walk(tree))}


def treatment(run):
    """Replicate the historical queue's condition-to-document mapping."""
    variant = run.get("variant") or ""
    condition = run["level"] + ("-" + variant if variant.startswith("fmt") else "")
    return f"{run['target']}/{condition}"


def trial(path, archive, prompts):
    """Require the Hub record, events and transcript to agree on the trial identity."""
    key = path.stem
    raw = read(path)
    run = json.loads(raw)
    same(run["run_id"], key, "run ID")
    folder = archive / key
    check_result(raw, read(folder / "result.json"))
    transcript = read(folder / "transcript.md")
    if not transcript.startswith("# Transcript " + key + "\n"):
        raise ValueError(f"{key} transcript ID")
    stream = gzip.decompress((folder / "events.ndjson.gz").read_bytes()).decode("utf-8")
    events = [json.loads(line) for line in stream.splitlines()]
    calls = actions(events)
    check_count(key, "events", len(events), run["agent"]["events"])
    check_count(key, "tools", len(calls), run["agent"]["tool_calls"])
    record = {
        "grade_sha256": sha(raw), "transcript_sha256": sha(transcript), "events_sha256": sha(stream),
        "treatment": treatment(run), "tools": dict(Counter(c.tool for c in calls)),
        "failed_or_missing_tool_replies": sum(c.failed for c in calls),
        "weights_present": (folder / "weights.npz").is_file(),
        "wire_present": (folder / "wire.log.gz").is_file(),
        "historical_length_matches": run["length"] == prompts[treatment(run)]["length"],
    }
    if run["stage"] != "dev":
        same(record["historical_length_matches"], True, key + " input length")
    if not run["failed"]:
        same(record["weights_present"], True, key + " successful weights")
    script = folder / "build_weights.py"
    source = read(script) if script.is_file() else None
    record["builder"] = builder_check(source)
    # Tool arguments and replies distinguish an actual sweep from its announcement.
    commands = {c.event: c for c in calls if c.tool in {"bash", "shell"}}
    record["command_indicators"] = [i for i, c in commands.items() if INDICATORS.search(str(c.args.get("command", "")))]
    record["tmp_commands"] = [i for i, c in commands.items() if "/tmp/" in str(c.args.get("command", ""))]
    record["selftest_commands"] = [i for i, c in commands.items()
                                   if re.search(r"\bpython3?\s+(?:\./|/work/)?selftest\.py\b", str(c.args.get("command", "")))]
    record["grid_feedback_events"] = [i for i, c in commands.items() if not c.failed and
                                     re.search(r"shapes OK; accuracy on all 12769 inputs:", c.response)]
    record["label_code_events"] = [i for i, c in commands.items()
                                   if re.search(r"\blabels\(\)|\bargmax\(", str(c.args.get("command", "")))]
    # Presence in an input is evidence for exposure, not for whether the agent followed it.
    record["explanation_mentions"] = [c.event for c in calls if "EXPLANATION.md" in str(c.args)]
    slug = "/".join([run["target"], key.split("__")[2], str(run["seed"])]) if "claude" in run["model"] else None
    record["multicandidate_events"] = list(WITNESSES.get(slug, ()))
    for number in record["multicandidate_events"]:
        call = commands[number]
        if call.failed or len(call.response.strip().splitlines()) < 2 or not re.search(r"\d", call.response):
            raise ValueError(f"{key} missing comparison evidence at event {number}")
    if slug in FINAL:
        reason, line = FINAL[slug]
        if not record["builder"]["selection_lines"] or "for " not in source.splitlines()[line - 1]:
            raise ValueError(f"{key} changed final search evidence")
        record["final_search"] = {"objective": reason, "line": line}
    if slug == "T-new/E3/2":
        same("s2 += np.log(TARGET_AEQ / aeq) * 0.8" in source, True, key + " iterative update")
        record["feedback_update"] = True
    return run, record


def local_check(folder, archive, run, prompts):
    """Check original mounts separately from the publicly available redacted artifacts."""
    key = run["run_id"]
    before, after = folder / key / "work", folder / key / "work_out"
    inputs = {p.name: sha(read(p)) for p in before.iterdir()}
    allowed = {"TASK.md", "ARCHITECTURE.md", "EXPLANATION.md", "forward.py", "build_weights.py",
               "neurons.csv", "selftest.py"}
    same(set(inputs) - allowed, set(), key + " unexpected input")
    for name in set(inputs) - {"build_weights.py"}:
        same(sha(read(after / name)), inputs[name], key + " modified " + name)
    expected = prompts[treatment(run)]
    matched = inputs["EXPLANATION.md"] == expected["text_sha256"]
    same(inputs.get("neurons.csv"), expected.get("csv_sha256"), key + " CSV")
    same("selftest.py" in inputs, run["selftest"], key + " self-test")
    if run["stage"] != "dev":
        same(matched, True, key + " delivered treatment")
        for name in ("ARCHITECTURE.md", "forward.py", "build_weights.py"):
            same(inputs[name], sha(read(ROOT / "sandbox_template" / name)), key + " starter " + name)
    for name in ("build_weights.py", "weights.npz"):
        source, copy = after / name, archive / key / name
        same(source.is_file(), copy.is_file(), key + " " + name)
        if source.is_file():
            if name == "weights.npz":
                same(hashlib.sha256(source.read_bytes()).digest(), hashlib.sha256(copy.read_bytes()).digest(), key)
            else:
                same(read(source), read(copy), key + " script")
    return {"inputs": inputs, "prompt_sha256": sha(read(folder / key / "prompt.txt")),
            "matches_final_treatment": matched}


def sensitivity(rows, affected):
    """Fixed sample arithmetic only. Zero HS is the specified uniform failure score.

    Dropping cases is deliberately separate. There is no estimate when all draws
    are removed. Comparisons after selection on agent behavior are descriptive.
    """
    groups = defaultdict(list)
    for row in rows:
        groups[row["target"], row["level"]].append(row)
    output = defaultdict(dict)
    for (target, level), group in sorted(groups.items()):
        keep = [r["hs"] for r in group if r["run_id"] not in affected]
        output[target][level] = {
            "n": len(group), "kept": len(keep), "observed_mean_hs": statistics.fmean(r["hs"] for r in group),
            "excluded_mean_hs": statistics.fmean(keep) if keep else None,
            "zero_mean_hs": sum(keep) / len(group),
        }
    return dict(output)


def write_json(name, data):
    OUT.mkdir(exist_ok=True)
    (OUT / name).write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                            encoding="utf-8", newline="\n")


def update_review(data):
    """Keep the review's numerical claims tied directly to this run's measured inputs."""
    file = ROOT / "reports/reviews/integrity-2026-12-18.md"
    text = read(file)
    stats, paper, prompts = (data[key] for key in ("summary", "paper", "prompts"))
    n = stats["reported_haiku"]
    variant = prompts["T0/W-scramble"]
    rows = [
        f'The pinned archive contains {stats["replacement_files"]} replacement files for '
        f'{stats["registered_files"]} records. The reported cohort has {n} Haiku and '
        f'{stats["reported_local"]} local builds. The remaining {stats["development"]} are development runs. '
        f'All {stats["missing_weights"]} absent weight files and the {stats["missing_builders"]} missing '
        f'build script belong to development. The separate infrastructure attempt had {stats["infra_tools"]} tool calls.',
        "",
        "| Check | Result |",
        "|---|---:|",
        f'| Rendered explanations and CSVs | {len(prompts)} and {sum("csv_rows" in r for r in prompts.values())} |',
        f'| Separate compiler grades | {sum(r["compiler_grade"] for r in prompts.values())} |',
        f'| Final scripts with a syntax error or a screened training import | '
        f'{stats["builder_parse_errors"]} and {stats["training_imports"]} |',
        f'| Sessions with a screened command indicator | {stats["command_indicators"]} |',
        f'| Haiku sessions with a full-grid self-test result | {stats["reported_grid_feedback"]}/{n} |',
        f'| Haiku sessions mentioning /tmp/ in commands | {stats["reported_tmp"]}/{n} |',
        f'| Haiku final scripts selecting among candidates | {stats["reported_final_search"]}/{n} |',
        f'| Haiku sessions with observed candidate comparisons, including final scripts | '
        f'at least {stats["reported_multicandidate"]}/{n} |',
    ]
    first = paper["unit_grid_to_cosine"][0]
    units = [
        f'The {paper["opposite_signs"]} signed attention coefficients have opposite signs in the two sources. '
        f'The measured residual is {paper["squared_norm_fraction"]:.4%} of the squared norm and '
        f'{paper["norm_fraction"]:.4%} of the norm. The first readout coefficient is {first["unit_grid"]:.2f} '
        f'on the unit grid or {first["ordinary"]:.2f} on an ordinary cosine, compared with '
        f'{first["published"]} in Table 1. The published count is {paper["stated_cluster_total"]} clustered '
        f'neurons, and the compiler allocates {paper["compiler_cluster_total"]}.',
        "",
        "| Head | Published α, β | Measured α, β | Published vs measured variance explained |",
        "|---|---:|---:|---:|",
    ]
    for row in paper["heads_alpha_beta_fve"]:
        a, b, f = row["published"]
        x, y, g = row["measured"]
        units.append(f'| {row["head"]} | {a:+.2f}, {b:+.2f} | {x:+.3f}, {y:+.3f} | {f:.2%} vs {g:.2%} |')
    controls = [
        f'The exact Pizza equation gives {data["exact_pizza_clock_fit"]:.5f} variance explained by a Clock fit. '
        f'The stored unmodulated fit is {prompts["T0/W-alg"]["unmodulated_fit"]:.5f}. '
        f'For the scrambled control, {variant["csv_changed_by_corruption"]["freq"]} of '
        f'{variant["csv_rows"]} frequency assignments actually changed. '
        f'At frequency 3 the table has {variant["csv_frequency_counts"]["3"]} rows, '
        f'{variant["cluster_deficit"]["3"]} fewer than the stated cluster alone.',
    ]
    effects = ["| Rule | Target | Level | Retained | Observed HS | HS with zeros | HS after exclusion |",
               "|---|---|---|---:|---:|---:|---:|"]
    for name, rule in data["sensitivity"].items():
        for target, groups in rule.items():
            if name == "multicandidate_events" and target != "T0":
                continue
            for level, record in groups.items():
                if record["n"] == record["kept"]:
                    continue
                label = {"feedback_update": "Iterative", "final_search": "Final", "multicandidate_events": "Session"}[name]
                score = record["excluded_mean_hs"]
                result = "undefined" if score is None else f"{score:.3f}"
                effects.append(f'| {label} | {target} | {level} | {record["kept"]}/{record["n"]} | '
                               f'{record["observed_mean_hs"]:.3f} | {record["zero_mean_hs"]:.3f} | {result} |')
    for label, block in (("coverage", rows), ("units", units), ("controls", controls), ("effects", effects)):
        start, end = f"<!-- {label} -->", f"<!-- /{label} -->"
        head, tail = text.split(start)
        _, tail = tail.split(end)
        text = head + start + "\n" + "\n".join(block) + "\n" + end + tail
    file.write_text(text, encoding="utf-8", newline="\n")


def inspect_archive(archive, runs=None):
    """Validate all historical records before writing derived files."""
    treatments = compare_explanations()
    prompts = treatments["prompts"]
    paths = sorted((RESULTS / "runs").glob("*.json"))
    same({p.stem for p in paths}, {p.name for p in archive.iterdir() if p.is_dir() and not p.name.startswith(".")},
         "replacement inventory")
    same(len(paths), 116, "run count")
    file_count = verify_inventory(archive)
    with ThreadPoolExecutor(max_workers=6) as pool:
        pairs = list(pool.map(lambda p: trial(p, archive, prompts), paths))
        if runs:
            local = list(pool.map(lambda pair: local_check(runs, archive, pair[0], prompts), pairs))
    records = {r["run_id"]: rec for r, rec in pairs}
    main = [r for r, _ in pairs if r["stage"] != "dev" and "claude" in r["model"]]
    primary = [r for r in main if not r.get("variant")]
    active = [records[r["run_id"]] for r in main]
    same(sum(bool(r["multicandidate_events"]) for r in records.values()), len(WITNESSES), "witness coverage")
    same(sum("final_search" in r for r in records.values()), len(FINAL), "builder reviews")
    failed = [json.loads(read(p)) for p in (RESULTS / "runs_infra_failed").glob("*.json")]
    summary = {
        "replacement_files": file_count, "registered_files": len(records), "reported_haiku": len(main),
        "reported_local": sum(r["stage"] != "dev" and "claude" not in r["model"] for r, _ in pairs),
        "development": sum(r["stage"] == "dev" for r, _ in pairs),
        "infra_attempts": len(failed), "infra_tools": sum(r["agent"]["tool_calls"] for r in failed),
        "reported_haiku_tools": dict(sum((Counter(r["tools"]) for r in active), Counter())),
        "reported_multicandidate": sum(bool(r["multicandidate_events"]) for r in active),
        "reported_final_search": sum("final_search" in r for r in active),
        "reported_tmp": sum(bool(r["tmp_commands"]) for r in active),
        "reported_grid_feedback": sum(bool(r["grid_feedback_events"]) for r in active),
        "reported_label_code": sum(bool(r["label_code_events"]) for r in active),
        "missing_weights": sum(not r["weights_present"] for r in records.values()),
        "missing_builders": sum(bool(r["builder"].get("missing")) for r in records.values()),
        "builder_parse_errors": sum("syntax_error" in r["builder"] for r in records.values()),
        "command_indicators": sum(bool(r["command_indicators"]) for r in records.values()),
        "training_imports": sum(bool(r["builder"].get("imports")) for r in records.values()),
        "gzip_disagreements": sum(not p["gzip_matches"] for p in prompts.values()),
    }
    changes = {rule: sensitivity(primary, {k for k, rec in records.items() if rec.get(rule)})
               for rule in ("feedback_update", "final_search", "multicandidate_events")}
    data = {"revision": REVISION, "inventory_sha256": INVENTORY, "summary": summary,
            "sensitivity": changes, "runs": records, **treatments}
    write_json("integrity.json", data)
    if runs:
        write_json("integrity_local.json", dict(zip(records, local, strict=True)))
    update_review(data)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--archive", required=True, type=Path, help="HF replacements directory at " + REVISION)
    cli.add_argument("--runs", type=Path, help="optional original run folders, for mount and weight identity checks")
    args = cli.parse_args()
    inspect_archive(args.archive, args.runs)
