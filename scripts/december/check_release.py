"""Read back the released evidence against the local archive and Git commit, without API keys."""
import argparse
from hashlib import sha256, sha1
import json
from pathlib import Path
import re
import subprocess
from urllib.parse import unquote
import zipfile

import httpx
from .inventory import BASE
from vmi.publish import HF_REPO, GITHUB

SITE = "https://burnycoder.github.io/"+GITHUB.rsplit("/",1)[1]+"/"
EXT = {".png",".jpg",".svg",".gif",".pdf",".mp4",".webp"}
MARKDOWN = re.compile(r"!?\[[^\]\n]*\]\(([^\s)]+)")


def git(*args):
    return subprocess.check_output(["git",*args]).decode("utf-8").splitlines()


def check_local():
    """Require the full baseline file set and visible inline images in the new README."""
    head = set(git("ls-files"))
    before = set(git("ls-tree","-r","--name-only",BASE))
    if before-head:
        raise ValueError(f"baseline paths removed {before-head}")
    md = Path("README.md").read_text(encoding="utf-8")
    original = "\n".join(git("show",BASE+":README.md"))
    inline = re.compile(r"!\[[^\]\n]*\]\(([^)]+)\)")
    missing = set(inline.findall(original))-set(inline.findall(md))
    if missing:
        raise ValueError(f"README figures no longer embedded {missing}")
    docs = {p for p in head if p.endswith(".md") and (
        p.startswith(("docs/","reports/experiments/","reports/paired/","reports/paper/")) or
        p.count("/")<=1 or p.endswith("2026-12-18.md"))}
    failures, n = [], 0
    for name in sorted(docs):
        path = Path(name)
        source = re.sub(r"\x60{3}.*?\x60{3}","",path.read_text(encoding="utf-8"),flags=re.S)
        for ref in MARKDOWN.findall(source):
            link = ref.split("#")[0].split("?")[0].strip("<>")
            if not link or "://" in link or link.startswith(("mailto:","data:")):
                continue
            n += 1
            if not (path.parent/unquote(link)).exists():
                failures.append((name,link))
    if failures:
        raise ValueError(f"{len(failures)} broken local destinations {failures[:10]}")
    return dict(baseline=len(before),preserved_visual_paths=sum(Path(p).suffix in EXT for p in before),
                local_destinations=n, markdown_files=len(docs), readme_figures=len(inline.findall(md)))


def file_digest(path, algorithm):
    """Use the LFS object digest for large files and the Git blob identifier otherwise."""
    h = sha256() if algorithm=="sha256" else sha1(f"blob {path.stat().st_size}\0".encode())
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):
            h.update(chunk)
    return h.hexdigest()


def check_hub(client, base, pin):
    """Compare Git and LFS metadata to each file, including redacted logs, programs and weights."""
    api = f"https://huggingface.co/api/models/{HF_REPO}"
    revision = pin or client.get(api).raise_for_status().json()["sha"]
    d = client.get(f"{api}/revision/{revision}?blobs=true").raise_for_status().json()
    objects = {row["rfilename"]:row for row in d["siblings"]}
    roots = {"":Path("logs/publication-hub"),"paired":Path("logs/paired-hub/paired"),
             "reports/paired":Path("logs/paired-upload/reports/paired"),
             "paired/compiler":base/"runs/paired/compiler"}
    for seed in ("wd1_s1","wd1_s10"):
        roots["training-replay/historical/"+seed] = base/"data/trained"/seed
    for mode in ("short","full"):
        if (Path("results/december")/f"training_{mode}.json").exists():
            roots["training-replay/"+mode] = base/"december-training"/mode
    verified = {}
    for prefix, root in roots.items():
        for path in root.rglob("*"):
            if not path.is_file() or ".cache" in path.parts:
                continue
            name = (Path(prefix)/path.relative_to(root)).as_posix()
            obj = objects[name]
            algo, expected = ("sha256",obj["lfs"]["sha256"]) if obj.get("lfs") else ("sha1",obj["blobId"])
            if path.stat().st_size!=obj["size"] or file_digest(path,algo)!=expected:
                raise ValueError(f"Hub content mismatch {name}")
            verified[name] = expected
    for name in objects:
        if name.startswith(("paired/","training-replay/")) and name not in verified:
            raise ValueError(f"unexpected file in paired or training release {name}")
    with zipfile.ZipFile("logs/publication-hub/study.zip") as bundle:
        if bundle.comment.decode()!=git("rev-parse","HEAD")[0]:
            raise ValueError("published source bundle does not describe this checkout")
    return dict(model=HF_REPO,revision=revision,verified=len(verified),objects=verified)


def check_pages(client):
    """Fetch the deployed static assets, including JSON, plots, and interactive JS."""
    ids = {}
    for name in git("ls-files","docs/"):
        p = Path(name)
        if p.name==".nojekyll":
            continue
        rel = p.relative_to("docs").as_posix()
        data = client.get(SITE+rel,params={"revision":git("rev-parse","HEAD")[0]}).raise_for_status().content
        if data!=p.read_bytes():
            raise ValueError(f"stale deployment {rel}")
        ids[rel] = sha256(data).hexdigest()
    return ids


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hub",type=Path,help="local archive directory")
    parser.add_argument("--revision",help="immutable Hub model revision, default current")
    parser.add_argument("--pages",action="store_true")
    args = parser.parse_args()
    evidence = dict(commit=git("rev-parse","HEAD")[0],**check_local())
    with httpx.Client(timeout=120,follow_redirects=True) as client:
        if args.hub:
            evidence["hub"] = check_hub(client,args.hub,args.revision)
        if args.pages:
            evidence["pages"] = check_pages(client)
    Path("logs").mkdir(exist_ok=True)
    Path("logs/release.json").write_text(json.dumps(evidence,indent=2),encoding="utf-8")
    if args.hub:
        del evidence["hub"]["objects"]
    print(evidence)
