"""Record progress and prepare a redacted Hub snapshot of completed assignments without inspecting HS."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys

from vmi.analysis.tables import inject
from vmi.paired.design import ROOT, schedule, validate
from vmi.paired.run import LEDGER, SCORES, read, write
from vmi.publish import _copy_text, _scan
from vmi.simulator.reservations import balance


def checkpoint():
    validate()
    expected = schedule()
    ids = {x["run_id"] for x in expected}
    files = {f.stem for f in SCORES.glob("*.json")}
    if not files <= ids:
        raise ValueError("unregistered score")
    signed = []
    for row in expected:
        rid = row["run_id"]
        if rid not in files:
            continue
        r = read(SCORES/f"{rid}.json")
        if any(r[k] != v for k,v in row.items()):
            raise ValueError("assignment mismatch")
        if balance(LEDGER, rid)["held"]:
            raise ValueError("unsettled trial")
        signed.append(dict(**row, attempt=r["attempt"], seconds=r["agent"]["seconds"],
                           time=r["finished"], charged=r["cost_usd"]))
    # The live balance includes requests in progress, unlike the sum over completed sessions.
    record = dict(utc=datetime.now(timezone.utc).isoformat(), planned=len(ids), completed=signed,
                  balance=balance(LEDGER))
    write(ROOT/"collection.json", record)
    return record


def narrative(record):
    rows, totals = record["completed"], record["balance"]
    return (f"As of {record['utc'][:16].replace('T',' ')} UTC, {len(rows)} of {record['planned']} assignments "
            f"have a grade. {record['planned']-len(rows)} remain. "
            f"Total recorded charges rounded up per request are USD {totals['spent']:.6f}. "
            f"Outstanding reservations are USD {totals['held']:.2f} against the USD 10 ceiling. "
            f"Closed sessions account for {sum(r['seconds'] for r in rows)/3600:.2f} agent-hours. "
            "These are list-price estimates. Provider credits and discounts are outside the ledger.")


def status(record):
    for name in ("progress", "runs"):
        inject(Path(f"reports/{name}.md"), "collection", narrative(record) +
               " [Saved snapshot](../results/paired/collection.json) · [Collection incident](paired/incident.md)")


def export_text(src, dst):
    """Redact local paths and replace session, tool, message and request IDs consistently."""
    _copy_text(src, dst)
    if src.name not in ("events.ndjson", "transcript.md", "proxy.log"):
        return
    raw = dst.read_text(encoding="utf-8")
    pattern = r"(?i)\b(?:[a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12}|(?:req|msg|toolu|org|user)_[A-Za-z0-9_-]{12,})\b"
    clean = re.sub(pattern, lambda m:"ref-"+hashlib.sha256(m[0].encode()).hexdigest()[:16],raw)
    clean = re.sub(r'("signature":\s*")[^"]+(")',r'\1redacted\2',clean)
    dst.write_text(clean,encoding="utf-8",newline="\n")


def prepare(record):
    """Whitelist the evidence files. Exclude configs, caches and temporary sandbox files."""
    dst = Path("logs/paired-hub/paired")
    dst.mkdir(parents=True, exist_ok=True)
    for r in record["completed"]:
        rid = r["run_id"]
        for attempt in range(1, r["attempt"]+1):
            ident = f"{rid}-a{attempt}"
            folder = Path("runs/paired") / rid / ident
            out = dst / "replacements" / rid / ident
            for name in ("run.json","prompt.txt","exit-record.json","work/EXPLANATION.md",
                         "logs/proxy.log","logs/transcript.md","logs/events.ndjson","work_out/build_weights.py"):
                src = folder/name
                if src.is_file():
                    export_text(src, out/name)
            src = folder/"work_out/weights.npz"
            if src.is_file():
                if attempt == r["attempt"]:
                    sha = read(SCORES/f"{rid}.json").get("weight_sha256")
                    if sha and hashlib.sha256(src.read_bytes()).hexdigest() != sha:
                        raise ValueError(f"{rid} weights changed")
                shutil.copyfile(src, out/"work_out/weights.npz")
    shutil.copyfile(ROOT/"collection.json",dst/"collection.json")
    hits = _scan(dst)
    if hits:
        raise ValueError(hits[:5])
    files = list(dst.rglob("*"))
    for i in range(0,len(files),75):
        subprocess.run([sys.executable,"scripts/check_secrets.py", *map(str,files[i:i+75])],check=True)
    print("Prepared",dst)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage-hub",action="store_true")
    args = p.parse_args()
    record = checkpoint()
    print(narrative(record))
    status(record)
    if args.stage_hub:
        prepare(record)
