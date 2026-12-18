"""Isolated paired replication. Reuse the sandbox and grader, never the old result namespace."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import subprocess
import threading
import time

from vmi.config import load, REPO_ROOT
from vmi.simulator import runner, sandbox
from vmi.simulator.audit import audit
from vmi.simulator.reservations import balance, HOLD
from .design import ROOT, FREEZE, TARGETS, ARMS, MODEL, schedule, validate, spec

LEDGER = ROOT / "charges.jsonl"
SCORES = ROOT / "scores"
GRADE_LOCK = threading.Lock()
CLAUDE_HASH = "f390eaa0814e6a1bff74cbb47acb74cb9c89d30ced809fe0af5af00c7bfe8ebb"


def stamp():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, obj):
    """Atomic replacement prevents a half-written trial looking complete after a restart."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".pending")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False)+"\n", encoding="utf-8", newline="\n")
    tmp.replace(path)


def score(settings, record, weights_path):
    """Primary measures plus descriptive manipulation checks, independently of assigned arm."""
    from vmi import targets, weights
    from vmi.analysis.clock_pizza import diagnose
    from vmi.grader.score import grade_models
    import torch

    with GRADE_LOCK:
        torch.set_num_threads(3)
        # Do not let a removable disk interruption become a scientific failure.
        for retry in range(5):
            try:
                target = targets.load_model(settings, record["target"])
                raw = weights_path.read_bytes()
                break
            except OSError as exc:
                if retry == 4:
                    if record.get("kind") == "compiler" or not weights_path.parent.is_dir():
                        raise
                    if not isinstance(exc, FileNotFoundError) or Path(exc.filename or "") != weights_path:
                        raise
                    raw = None
                    break
                time.sleep(2**retry)
        import io
        import numpy as np
        import zipfile
        error = None
        try:
            if raw is None:
                raise ValueError("no weights.npz produced")
            with np.load(io.BytesIO(raw), allow_pickle=False) as archive:
                arrays = weights.validate(dict(archive))
        except (ValueError, KeyError, TypeError, EOFError, zipfile.BadZipFile) as exc:
            if record.get("kind") == "compiler":
                raise
            error, arrays = str(exc), weights.zeros()
        result = grade_models(target, weights.to_model(arrays))
        result.update(failed=error is not None, error=error)
        if error is None:
            diag = diagnose(weights.to_model(arrays))
            q = diag["distance_irrelevance"]
            if not math.isfinite(q):
                diag.update(distance_irrelevance=None, side="undefined")
            result["diagnostics"] = diag
            result["weight_sha256"] = hashlib.sha256(raw).hexdigest()
        for key, value in list(result.items()):
            if isinstance(value, float) and not math.isfinite(value):
                if key in ("hs", "kl_out"):
                    raise ValueError(f"invalid primary endpoint {key}")
                result[key] = None
    return {**record, **result}


def compiler_controls(settings):
    """Record all six deterministic comparator builds, even if a diagnostic goes against the prompt."""
    import numpy as np
    from vmi.reference.compile import compile_spec
    from vmi.weights import validate as check

    for t in TARGETS:
        for a in ARMS:
            dest = settings.runs_dir / "paired" / "compiler" / f"{t}-{a}.npz"
            previous = ROOT / "compiler" / f"{t}-{a}.json"
            if previous.exists():
                if hashlib.sha256(dest.read_bytes()).hexdigest() != read(previous)["weight_sha256"]:
                    raise ValueError("compiler archive changed")
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            np.savez(dest, **check(compile_spec(spec(t, a))))
            result = score(settings, dict(target=t, arm=a, kind="compiler"), dest)
            write(ROOT / "compiler" / f"{t}-{a}.json", result)
            print(stamp(), "compiler", t, a, result["accuracy"], result["diagnostics"]["distance_irrelevance"])


def attempts(settings, rid):
    return REPO_ROOT / "runs" / "paired" / rid


def one(settings, row):
    """Resume a captured response without sending a second request for the same trial."""
    rid = row["run_id"]
    output = SCORES / f"{rid}.json"
    if output.exists():
        if not all(read(output).get(k) == v for k, v in row.items()):
            raise ValueError(f"wrong identity {rid}")
        return
    for attempt in (1, 2):
        folder = attempts(settings, rid) / f"{rid}-a{attempt}"
        info = folder / "exit-record.json"
        if not folder.exists():
            if LEDGER.exists():
                budget = balance(LEDGER)
                if budget["spent"] + budget["held"] + HOLD/1e6 > 10:
                    raise RuntimeError("Not enough remaining exposure for another request")
            text = (FREEZE / f"{row['target']}-{row['arm']}.md").read_text(encoding="utf-8")
            sandbox.prepare_run(settings, folder, explanation=text, extra_files={}, meta=row,
                                model=MODEL, effort="medium", seed=row["pair"])
            cfg = read(folder / "claude.json")
            cfg.update(paired=True, ledger=runner.to_wsl(LEDGER), cap_usd=10., run_id=rid)
            write(folder / "claude.json", cfg)
            write(info, runner.run_agent(settings, folder, mode="claude"))
        if not info.exists():
            # Never destroy the folder of an interrupted attempt. Recover completed WSL output only.
            if not (folder/"logs/exit.json").exists():
                raise RuntimeError(f"unresolved interrupted attempt {rid}, inspect WSL logs")
            write(info, {**read(folder/"logs/exit.json"), **runner.write_transcript(folder)})
        agent = read(info)
        usage = balance(LEDGER, rid)
        if usage["held"]:
            raise RuntimeError(f"unsettled billing for {rid}, leaving reservation intact")
        if not agent["steps"]:
            ledger = [json.loads(l) for l in LEDGER.read_text().splitlines()]
            statuses = [e["status"] for e in ledger if e["run_id"] == rid and e["event"] == "settle"]
            if 200 not in statuses:
                write(ROOT / "infrastructure" / f"{folder.name}.json", dict(**row, statuses=statuses, agent=agent))
                if not statuses or any(s in (400,401,403,404) for s in statuses) or attempt == 2:
                    raise RuntimeError(f"no response for {folder.name}, {statuses}")
                continue
        work = folder / "work_out"
        built = work / "build_weights.py"
        flags = audit(built)
        unchanged = built.exists() and built.read_bytes() == (folder/"work/build_weights.py").read_bytes()
        record = dict(**row, attempt=attempt, model=MODEL, harness="claudecode", agent=agent,
                      cost_usd=usage["spent"], audit=flags, starter_unchanged=unchanged,
                      finished=stamp())
        result = score(settings, record, work / "weights.npz")
        write(output, result)
        print(stamp(), "completed", rid, "cost", usage["spent"], flush=True)
        return


def queue(settings):
    """One cycle at a time, independent targets may run concurrently, within-pair order is fixed."""
    from filelock import FileLock

    ROOT.mkdir(exist_ok=True)
    with FileLock(str(REPO_ROOT / "logs" / "paired-queue.lock"), timeout=0):
        binary = subprocess.check_output(["wsl.exe","-d","Ubuntu","--","sh","-c",
                                         'sha256sum "$HOME/.local/bin/claude"'], text=True).split()[0]
        if binary != CLAUDE_HASH or settings.run_timeout_s != 3600 or settings.run_max_steps != 60:
            raise RuntimeError("Claude Code binary or time/step settings changed")
        if not all((ROOT / "compiler" / f"{t}-{a}.json").exists() for t in TARGETS for a in ARMS):
            raise RuntimeError("run compiler controls first")
        if not LEDGER.exists() and (any(SCORES.glob("*.json")) or any((REPO_ROOT/"runs/paired").glob("pair*"))):
            raise RuntimeError("cannot resume without original ledger")
        jobs = schedule()
        def pair(rows):
            for row in rows:
                one(settings, row)
        with ThreadPoolExecutor(max_workers=3) as pool:
            for i in range(0,len(jobs),6):
                list(pool.map(pair, [jobs[j:j+2] for j in range(i,i+6,2)]))
                print(stamp(), "cycle", i//6+1, balance(LEDGER), flush=True)


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("controls","queue","report"))
    action = parser.parse_args().action
    validate()
    settings = replace(load(), harness="claudecode", claude_cap_usd=10)
    if action == "controls":
        compiler_controls(settings)
    elif action == "queue":
        queue(settings)
    else:
        from .analysis import analyse
        rows = [read(f) for f in sorted(SCORES.glob("*.json"))]
        write(ROOT/"summary.json", dict(n=len(rows), targets=analyse(rows)))


if __name__ == "__main__":
    main()
