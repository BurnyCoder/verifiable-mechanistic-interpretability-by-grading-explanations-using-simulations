"""Cross-check every numerical replay input against pinned public Hugging Face object IDs.

Uses anonymous read-only metadata, no token, no model loading and no uploads.
https://huggingface.co/docs/hub/api
https://git-scm.com/book/en/v2/Git-Internals-Git-Objects
"""

import argparse
import hashlib
import json
from pathlib import Path
import re
from urllib.request import urlopen


PINS = {
    "runs": ("BurnyCoder/grokking-modular-addition-runs", "98c61de0c6e6219be70bb7eef60390ab510164f2"),
    "paper": ("callummcdougall/grokking_full_run_data", "80e5dbb5744dd3e958e45e56f7562a4d50c7400c"),
    "study": ("BurnyCoder/grading-explanations-by-simulation", "d70c8d32fec377665c28d7a4926aa5b305af1abd"),
}


def published_name(local):
    """Match canonical raw files and their public export layout deterministically."""
    if local.startswith("data/grokking-runs/"):
        return "runs", local.removeprefix("data/grokking-runs/")
    if local.startswith("data/paper/"):
        return "paper", local.removeprefix("data/paper/")
    if local.startswith("hf_export/"):
        return "study", local.removeprefix("hf_export/")
    if local.startswith("runs/_compiler/"):
        return "study", local.replace("runs/_compiler/", "compiler/")
    if local.startswith("runs/"):
        return "study", local.replace("runs/", "replacements/").replace("/work_out/", "/")
    match = re.fullmatch(r"data/trained/student(_logit)?_T0_s(\d+)/step_020000.npz", local)
    if match:
        return "study", f"trained/students{match[1] or ''}_T0/student_s{match[2]}.npz"
    return "study", local.removeprefix("data/").replace("new_s11/", "T-new/")


def inventory():
    """Fetch metadata at immutable commit IDs, rejecting an unexpected revision."""
    index = {}
    for family, (repo, revision) in PINS.items():
        url = f"https://huggingface.co/api/models/{repo}/revision/{revision}?blobs=true"
        with urlopen(url, timeout=60) as response:
            metadata = json.load(response)
        if metadata["sha"] != revision:
            raise ValueError(f"{repo} did not return the requested revision")
        index[family] = {row["rfilename"]: row for row in metadata["siblings"]}
    return index


def check(path, provenance):
    """Validate LFS objects by SHA-256, Git-tracked metadata by its canonical blob SHA-1."""
    index = inventory()
    rows = []
    for local, recorded in sorted(provenance["sha"].items()):
        family, remote = published_name(local)
        obj = index[family][remote]
        if "lfs" in obj:
            actual, expected, method = recorded, obj["lfs"]["sha256"], "LFS SHA-256"
        else:
            raw = (path/local).read_bytes()
            if hashlib.sha256(raw).hexdigest() != recorded:
                raise ValueError(f"Local metadata changed after replay: {local}")
            actual = hashlib.sha1(f"blob {len(raw)}\0".encode()+raw).hexdigest()
            expected, method = obj["blobId"], "Git blob SHA-1"
        rows.append({"archive": local, "family": family, "published": remote, "method": method,
                     "observed": actual, "expected": expected, "equal": actual == expected})
    return {"pins": PINS, "checked": len(rows), "matched": sum(r["equal"] for r in rows), "artifacts": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    folder = Path(__file__).resolve().parents[2]/"results/december"
    result = check(parser.parse_args().archive, json.loads((folder/"numeric_provenance.json").read_bytes()))
    (folder/"numeric_sources.json").write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8", newline="\n")
    print("Matching published objects", result["matched"], "/", result["checked"])
    if result["matched"] != result["checked"]:
        raise SystemExit("Some numerical artifacts differ from their pinned publication")
