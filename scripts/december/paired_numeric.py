"""Verify submitted paired weights after data collection. No hypothesis tests or agent calls.

Run python -m scripts.december.paired_numeric --archive D:/AI/vmi-sim --device cuda.
The numerical comparison is deliberately separate from the assignment and spending logic.
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from .numeric_inputs import Archive, ROOT, digest, retry_io
from .numeric_metrics import SHAPES, blocks, clock_diagnostics, forward, hidden, output_metrics, secondary
from .numeric_regrade import OUT, TOL, compare, log, save


def submissions():
    """Derive expected assignments from the frozen manifest. Retain the identity of every missing slot."""
    manifest = ROOT / "reports/paired/manifest.jsonl"
    expected = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines()]
    ids = {x["run_id"] for x in expected}
    folder = ROOT / "results/paired"
    builders = {f"{t}-{arm}" for t in ("T0", "T1", "T2") for arm in ("clock", "pizza")}
    if len(expected) != 240 or len(ids) != len(expected):
        raise ValueError("Invalid trial manifest")
    if {p.stem for p in (folder/"scores").glob("*.json")} - ids:
        raise ValueError("Unassigned trial record")
    if {p.stem for p in (folder/"compiler").glob("*.json")} - builders:
        raise ValueError("Unexpected compiler record")
    missing, tasks = [], []
    for row in expected:
        rid = row["run_id"]
        path = folder / "scores" / f"{rid}.json"
        if not path.is_file():
            missing.append(rid)
            continue
        saved = json.loads(path.read_bytes())
        if any(saved[k] != v for k, v in row.items()) or saved["attempt"] not in (1, 2):
            raise ValueError(f"Trial identity mismatch for {rid}")
        source = f"{rid}/{rid}-a{saved['attempt']}/work_out/weights.npz"
        tasks.append((rid, source, path, saved))
    for key in sorted(builders):
        path = folder / "compiler" / f"{key}.json"
        if not path.is_file():
            missing.append(key)
            continue
        saved = json.loads(path.read_bytes())
        if saved["kind"] != "compiler" or key != f"{saved['target']}-{saved['arm']}":
            raise ValueError(f"Compiler identity mismatch for {key}")
        tasks.append((key, f"compiler/{key}.npz", path, saved))
    return tasks, missing, digest(manifest)


@retry_io
def read_submission(archive, source, saved):
    """Require the original SHA for all valid models and keep the original failure category."""
    path = f"runs/paired/{source}"
    if saved["failed"]:
        # A recorded failure earns the registered score. Its cause requires separate transcript review.
        if not saved.get("error") or saved.get("hs") != 0:
            raise ValueError("Invalid failure encoding")
        if (archive.root/path).is_file():
            archive.register(path)
        return {k: np.zeros(shape) for k, shape in SHAPES.items()}
    archive.register(path)
    if archive.sha[path] != saved["weight_sha256"]:
        raise ValueError(f"SHA-256 mismatch for {path}")
    return archive.weights(path, None)


@torch.no_grad()
def main():
    """Save differences only. Replayed grades do not replace original observations."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--live-root", type=Path, default=ROOT, help="directory containing runs/paired for agent submissions")
    parser.add_argument("--device", required=True, choices=["cpu", "cuda"])
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True, parents=True)
    if args.device == "cuda":
        torch.cuda.set_per_process_memory_fraction(.5)
        torch.backends.cuda.matmul.allow_tf32 = False
    tasks, missing, manifest_sha = submissions()
    if not tasks:
        raise ValueError("There are no submitted builds to verify")
    archive = Archive(args.archive)
    live = Archive(args.live_root)
    report = {}
    for name in sorted({s["target"] for _, _, _, s in tasks}):
        m = forward(archive.target(name), args.device)
        sites = blocks(m)
        for key, source, path, saved in tasks:
            if saved["target"] != name:
                continue
            storage = archive if source.startswith("compiler/") else live
            r = forward(read_submission(storage, source, saved), args.device)
            scores, stitched = hidden(sites, blocks(r), stitch=True)
            scores.update(output_metrics(m, r))
            scores.update(secondary(m, r, stitched))
            errors = compare(scores, {k: v for k, v in saved.items() if v is not None})
            if not saved["failed"]:
                for field, measured in clock_diagnostics(r).items():
                    recorded = saved["diagnostics"].get(field)
                    if recorded is None and not math.isfinite(measured):
                        errors[field] = None
                    elif recorded is None or not math.isfinite(measured):
                        raise ValueError(f"Diagnostic definability changed for {key} {field}")
                    else:
                        errors[field] = abs(recorded-measured)
            for field in ("hs", "kl_out", "accuracy", "matched_neuron_corr", "centred_logit_fvu"):
                if not math.isfinite(errors[field]):
                    raise ValueError(f"Invalid grade for {key} {field}")
            report[key] = {"record_sha256": digest(path), "failed": saved["failed"], "errors": errors}
            if len(report)%10 == 0:
                log("Verified", len(report), "of", len(tasks), "submitted builds")
    save("paired", {"manifest_sha256": manifest_sha, "weight_files": archive.sha | live.sha, "errors_by_id": report,
                    "missing": missing, "absolute_tolerance": TOL})
    log("Verified", len(report), "records with", len(missing), "unavailable slots")


if __name__ == "__main__":
    main()
