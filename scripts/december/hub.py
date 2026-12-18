"""Bundle the exact public Git revision and card without replacing the original local export."""
import json
from pathlib import Path
import subprocess
import sys
import zipfile

from vmi.publish import _card, GITHUB
from vmi.paired.decision import digest


def stage():
    """Only Git-tracked evidence enters the archive. Keep live logs and configuration out."""
    out = Path("logs/publication-hub")
    out.mkdir(exist_ok=True,parents=True)
    commit = subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    subprocess.run([sys.executable,"scripts/check_secrets.py"],check=True)
    bundle = out/"study.zip"
    subprocess.run(["git","archive","--format=zip","-o",str(bundle),commit],check=True)
    with zipfile.ZipFile(bundle) as archive:
        if archive.testzip() or any(Path(x).name==".env" for x in archive.namelist()):
            raise ValueError("archive integrity")
        scores = [json.loads(archive.read(p)) for p in archive.namelist()
                  if p.startswith("results/runs/") and p.endswith(".json")]
        for path in ("reports/paper.pdf","reports/runs.md","reports/standardized-methods-review.md"):
            if archive.read(path)!=Path(path).read_bytes():
                raise ValueError(f"{path} changed after commit")
            archive.extract(path,out)
    text = _card(len(scores),sum(r["stage"]=="dev" for r in scores))
    text += (f"\n[Study files]({GITHUB}/tree/{commit}) correspond to the included study.zip. "
             f"SHA-256 \u0060{digest(bundle)}\u0060. The archive excludes the separately hosted weights and transcripts.\n")
    (out/"README.md").write_text(text,encoding="utf-8",newline="\n")
    subprocess.run([sys.executable,"scripts/check_secrets.py",str(out/"README.md")],check=True)
    print(commit, digest(bundle))


if __name__=="__main__":
    stage()
