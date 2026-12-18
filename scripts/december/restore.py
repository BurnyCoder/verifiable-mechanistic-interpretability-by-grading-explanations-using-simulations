"""Restore only the frozen numerical replay inputs to a new or partially populated directory.

See https://huggingface.co/docs/huggingface_hub/guides/download. No agent code is executed.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

from huggingface_hub import hf_hub_download

from .numeric_sources import PINS, published_name


def source(relative):
    """The historical and prospective exports deliberately use different paths."""
    p = Path(relative)
    if p.anchor or ".." in p.parts or "\\" in relative or ":" in relative:
        raise ValueError(f"unsafe archive entry {relative}")
    if relative.startswith("runs/paired/"):
        name = relative.removeprefix("runs/paired/")
        folder = "paired/" if name.startswith("compiler/") else "paired/replacements/"
        return "paired",folder+name
    return published_name(relative)


def valid(path, expected):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()==expected


def restore(root, hashes, revision=None):
    """Pin each download and check its SHA-256 independently. Never replace an existing file."""
    for local,expected in hashes.items():
        key,name = source(local)
        path = root/local
        if not path.resolve().is_relative_to(root.resolve()):
            raise ValueError("archive link leaves the restore directory")
        if not path.exists():
            repo,ref = PINS[key] if key!="paired" else (PINS["study"][0],revision)
            if not ref:
                raise ValueError("paired evidence requires a pinned Hub revision")
            cached = Path(hf_hub_download(repo_id=repo,filename=name,revision=ref,token=False,
                                         cache_dir=root/".cache"))
            if not valid(cached,expected):
                raise ValueError(f"unexpected download {local}")
            path.parent.mkdir(parents=True,exist_ok=True)
            with path.open("xb") as out,cached.open("rb") as data:
                shutil.copyfileobj(data,out)
        if not valid(path,expected):
            raise ValueError(f"unexpected existing file {path}")
    print("Verified",len(hashes),"replay inputs under",root)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive",required=True,type=Path)
    parser.add_argument("--paired-revision",help="also fetch the matched experiment at this Hub revision")
    args = parser.parse_args()
    saved = Path("results/december")
    items = json.loads((saved/"numeric_provenance.json").read_bytes())["sha"]
    if args.paired_revision:
        for path,sha in json.loads((saved/"numeric_paired.json").read_bytes())["weight_files"].items():
            if items.setdefault(path,sha)!=sha:
                raise ValueError(f"conflicting archive hashes for {path}")
    restore(args.archive,items,args.paired_revision)
