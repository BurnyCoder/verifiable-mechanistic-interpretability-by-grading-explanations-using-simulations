"""Export the study's artefacts for the Hugging Face Hub and upload them (`vmi publish`).

Local explanation: `export` assembles one folder with, per graded agent run, the replacement weights (`weights.npz`),
the agent's `build_weights.py`, the readable transcript, the full event stream and wire log (gzipped) and the graded
result; plus the models trained in this project (T-new with all checkpoints, the planted-mechanism snapshots, the
probability-distilled students and the post-hoc logit-matched students) and a model card. Text files are redacted (local user names and home paths) and the whole
folder is scanned for API-key/token patterns and private identifiers before anything is uploaded; a hit aborts.
`upload` pushes the folder to one model repo and adds it, with the target runs repo, to the project's collection.
Global context: called after each stage to push code artefacts and model weights to Hugging Face. The repo
never contains the target models themselves (they live in BurnyCoder/grokking-modular-addition-runs) or the
paper's checkpoint (not redistributed).
Sources: huggingface_hub CLI `hf upload`, `hf repos create`, `hf collections` (https://huggingface.co/docs/huggingface_hub/guides/cli).
"""

from __future__ import annotations  # postponed annotations

import gzip  # compress event streams
import json  # results
import re  # redaction and scanning
import shutil  # copying
import subprocess  # hf CLI
from pathlib import Path  # paths

from vmi.analysis import tables  # run table for the card
from vmi.config import REPO_ROOT, Settings  # paths

RES = REPO_ROOT / "results"
HF_REPO = "BurnyCoder/grading-explanations-by-simulation"
COLLECTION_TITLE = "Grading mechanistic explanations by simulation"
TARGET_RUNS_REPO = "BurnyCoder/grokking-modular-addition-runs"
GITHUB = "https://github.com/BurnyCoder/verifiable-mechanistic-interpretability-by-grading-explanations-using-simulations"
# local identifiers that appear in sandbox listings and host paths; replaced before export
REDACT = [(re.compile(r"/home/[A-Za-z0-9_.-]+"), "/home/user"),
          (re.compile(r"C:(\\\\|\\|/)Users(\\\\|\\|/)[A-Za-z0-9_.-]+", re.I), lambda m: f"C:{m.group(1)}Users{m.group(2)}user"),
          (re.compile(r"/mnt/c/Users/[A-Za-z0-9_.-]+", re.I), "/mnt/c/Users/user"), (re.compile(r"\bburny burny\b"), "user user")]
FORBIDDEN = [re.compile(r"sk-ant-(?:api|admin)\d\d-[A-Za-z0-9_-]{20,}"), re.compile(r"hf_[A-Za-z0-9]{34}"),
             re.compile(r"x-api-key", re.I), re.compile(r"gmail\.com", re.I), re.compile(r"\bburny\b"), re.compile(r"Users[\\/]+Happy", re.I)]
TEXT_SUFFIXES = {".md", ".py", ".json", ".log", ".txt", ".ndjson", ".jsonc", ".csv"}


def _redact(text: str) -> str:
    for pat, rep in REDACT:
        text = pat.sub(rep, text)
    return text


def _copy_text(src: Path, dst: Path, compress: bool = False) -> None:
    """Copy a text file with redaction (optionally gzip-compressed)."""
    raw = gzip.decompress(src.read_bytes()) if src.suffix == ".gz" else src.read_bytes()
    out = _redact(raw.decode("utf-8", errors="replace")).encode("utf-8")
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(gzip.compress(out) if compress else out)


def _scan(folder: Path) -> list[str]:
    """Paths (and pattern) of any forbidden content left in the export, including inside .gz files."""
    hits = []
    for p in folder.rglob("*"):
        if not p.is_file() or not (p.suffix in TEXT_SUFFIXES or p.suffix == ".gz"):
            continue
        text = (gzip.decompress(p.read_bytes()) if p.suffix == ".gz" else p.read_bytes()).decode("utf-8", errors="replace")
        hits += [f"{p.relative_to(folder)}: {pat.pattern}" for pat in FORBIDDEN if pat.search(text)]
    return hits


def _card(n_runs: int, n_dev: int = 0) -> str:
    replication = RES / "paired/abstract.md"
    summary = replication.read_text(encoding="utf-8").strip() if replication.exists() else ""
    saved_path = RES / "saved_report_inputs.json"
    example_outputs = ""
    if saved_path.is_file():
        ex_tbl = json.loads(saved_path.read_text(encoding="utf-8")).get("example_table", "").strip()
        if ex_tbl:
            example_outputs = f"\n## Example model outputs (target T0)\n\n{ex_tbl}\n"
    return f"""---
license: mit
tags:
  - mechanistic-interpretability
  - grokking
  - modular-arithmetic
  - interpretability-evaluation
---

# Grading mechanistic explanations by simulation — replacement networks, transcripts and trained models

Artefacts of the study [*Grading mechanistic explanations by weights-blind simulation*]({GITHUB}) by Libor "Burny"
Burian and [Victor Levoso](https://scholar.google.com/citations?user=BBGcEigAAAAJ&hl=en), developed in a mechanistic
interpretability hackathon on automatically evaluating mechanistic interpretability explanations co-organized in the
[mechinterp.com](https://mechinterp.com/) community.

An LLM agent (Claude Haiku 5.5 in Claude Code; local Qwen models were tried and stopped at chance), offline except for
the model endpoint with the target weights withheld, gets the task, architecture and self-test,
reads an explanation of a one-layer modular-addition transformer ([Nanda et al. 2023](https://arxiv.org/abs/2301.05217))
and writes the weights of a replacement network. The replacement is graded against the target by output KL and by
cross-validated hidden-state similarity. Code, preregistration, paper and all graded results: [GitHub]({GITHUB}) ·
[paper (PDF)]({GITHUB}/blob/main/reports/paper.pdf) · [NeurIPS poster (PDF)]({GITHUB}/blob/main/reports/figures/poster.pdf) ·
[one-image summary]({GITHUB}/blob/main/reports/figures/summary_card.png) · [animated conditions GIF]({GITHUB}/blob/main/reports/figures/conditions_T0.gif) ·
[interactive results explorer](https://burnycoder.github.io/verifiable-mechanistic-interpretability-by-grading-explanations-using-simulations/).
Target models: [{TARGET_RUNS_REPO}](https://huggingface.co/{TARGET_RUNS_REPO}).

## Matched comparison · December 2026

The original wrong-algorithm explanation mixed two formulas and was shorter than the comparison explanation. The [separate preregistration]({GITHUB}/blob/main/reports/paired/preregistration.md) and [run status]({GITHUB}/blob/main/reports/runs.md) cover the new comparison. The inventory below describes the historical collection. Three failed development sessions have no weight file and one also lacks a builder.

{summary}

The December [independent review]({GITHUB}/blob/main/reports/reviews/independent-review-2026-12-18.md) separates reliable checkpoint scores from limited causal evidence. Historical E2 combines frequencies and cross-entropy, and the task self-test supplied feedback on the full domain. Historical Haiku agents often tried multiple candidate settings. The no-explanation group outscored the algorithm-only group on T0. [Transcript checks]({GITHUB}/blob/main/reports/reviews/integrity-2026-12-18.md) · [Compiler input precision]({GITHUB}/blob/main/reports/reviews/compiler-precision-2026-12-18.md).

The [directional analysis]({GITHUB}/blob/main/reports/reviews/direction-2026-12-18.md) separates how well the generated states predict the target from how well the target predicts the generated states. Those directions favor different prompts. Two [independent audits (2026-12-22)]({GITHUB}/blob/main/reports/reviews/deep-independent-audit-2026-12-22.md) ([antisymmetry report]({GITHUB}/blob/main/reports/reviews/independent-audit-2026-12-22.md)) prove the 1-layer prompt-symmetry impossibility behind the paired HS reversal (`118/120` Clock positional breaks vs. `0/117` Pizza, `R²_sound ≤ 1 − f_antisym`) and bitwise `W_E..b_in` identity across paired compiler controls ([measurements]({GITHUB}/blob/main/results/paired/antisymmetry_audit.json)). The [equation comparison]({GITHUB}/blob/main/reports/reviews/refit-2026-12-18.md) is in sample. The study does not identify a unique causal circuit. [Independent paired regrade]({GITHUB}/blob/main/reports/reviews/paired-numerics-2026-12-18.md) · [Registered decisions and accounting]({GITHUB}/blob/main/results/paired/summary.json).

## Historical findings

The main target's hidden-state trend passed the registered criterion. The decreasing output-KL trend failed. On the published checkpoint, wrong-frequency KL falls below the observed true-explanation range and E2 is absent. Only the upper-bound reading passes on the measured levels. Every observed E3 build had lower scale-adjusted logit error than every wrong-algorithm build in a post-hoc comparison. The compiler received some explanation coefficients at higher precision than the agent text. The grader estimates bidirectional linear predictability on held-out ordered inputs. A [grouped-fold replay]({GITHUB}/blob/main/reports/reviews/numerics-2026-12-18.md) held out both input orders during alignment. The task itself remained available during reconstruction. Archived example panels and per-input table cells have recorded provenance. [Hypothesis verdicts and measurement limits]({GITHUB}/blob/main/reports/reviews/scientific-audit-2026-11-26.md) · [Machine-readable reconstruction]({GITHUB}/blob/main/results/scientific-audit/reconstruction.json).
{example_outputs}
## Contents

| Folder | What |
|---|---|
| `training-replay/` | pre-existing local pair, short vectorization controls and full replay of both local histories. [Protocol and results]({GITHUB}/blob/main/reports/reviews/training-2026-12-18.md). |
| `paired/compiler/` | deterministic matched reference networks. [Measurements]({GITHUB}/tree/main/results/paired/compiler). |
| `paired/replacements/pairNNN/pairNNN-a1/` | separate prospective sessions, including redacted event logs and the submitted `work_out/` files when present. See [the collection snapshot](https://huggingface.co/{HF_REPO}/blob/main/paired/collection.json) for membership. The proxy interruption is documented [here]({GITHUB}/blob/main/reports/paired/incident.md). |
| `replacements/<run_id>/` | one folder per historical graded agent run ({n_runs} so far, of which {n_dev} are stage-0 development runs excluded from the reported agent cohort): `weights.npz` (the replacement, 11 floating-point arrays in the paper's layout, validated as float64 by the grader), `build_weights.py` (the agent's script), `transcript.md`, `events.ndjson.gz` (full event stream), `wire.log.gz` (every request and response body between the sandbox and the model; no headers), `result.json` (grader output) |
| `compiler/<target>/<explanation>.npz` | the agent-free reference compiler's build for every explanation of every target |
| `trained/T-new/` | the held-out target trained after the protocol freeze (paper recipe, seed 11): all 401 checkpoints, curves, metadata |
| `trained/planted_T0/` | the reference-compiled E3 model for T0 and its snapshots after 100, 1,000 and 10,000 further training steps |
| `trained/students_T0/` | three students distilled on T0's output probabilities (KL at temperature 1, 20,000 steps each) |
| `trained/students_logit_T0/` | three students trained to match T0's centred logits (squared error, 20,000 steps each; post hoc, audit 9) |

Run IDs read `stage__target__explanation[-variant]__simulator__temperature__seed`. Local user names and home paths in
logs are replaced by `user`. Load a replacement with `numpy.load("weights.npz")`; the array names and shapes are in
[`sandbox_template/ARCHITECTURE.md`]({GITHUB}/blob/main/sandbox_template/ARCHITECTURE.md).

## Historical runs

{tables.runs_table(99)}
"""


def export(settings: Settings) -> Path:
    """Assemble the upload folder under VMI_DATA_DIR/../hf_export; raises if the scan finds anything forbidden."""
    out = settings.data_dir.parent / "hf_export"
    if out.exists():
        shutil.rmtree(out)
    n = n_dev = 0
    for p in sorted((RES / "runs").glob("*.json")):
        r = json.loads(p.read_text(encoding="utf-8"))
        run = settings.runs_dir / r["run_id"]
        d = out / "replacements" / r["run_id"]
        d.mkdir(parents=True, exist_ok=True)
        _copy_text(p, d / "result.json")
        if (run / "work_out" / "weights.npz").exists():
            shutil.copy2(run / "work_out" / "weights.npz", d / "weights.npz")
        for src, name, gz in ((run / "work_out" / "build_weights.py", "build_weights.py", False),
                              (run / "logs" / "transcript.md", "transcript.md", False),
                              (run / "logs" / "events.ndjson", "events.ndjson.gz", True),
                              (run / "logs" / "wire.log.gz", "wire.log.gz", True)):
            if src.exists():
                _copy_text(src, d / name, compress=gz)
        n += 1
        n_dev += r.get("stage") == "dev"
    comp = settings.runs_dir / "_compiler"  # reference-compiler builds, one npz per target and explanation
    if comp.exists():
        shutil.copytree(comp, out / "compiler")
    tr = settings.data_dir / "trained"
    for src, dst in ((tr / "new_s11", out / "trained" / "T-new"), (tr / "planted_T0", out / "trained" / "planted_T0")):
        if src.exists():
            shutil.copytree(src, dst, ignore=shutil.ignore_patterns("optim.safetensors"))  # optimiser state not needed
    for kind, folder in (("student", "students_T0"), ("student_logit", "students_logit_T0")):  # audit 9: both student kinds
        for s in (1000, 1001, 1002):
            f = tr / f"{kind}_T0_s{s}" / "step_020000.npz"
            if f.exists():
                (out / "trained" / folder).mkdir(parents=True, exist_ok=True)
                shutil.copy2(f, out / "trained" / folder / f"student_s{s}.npz")
    for meta in (out / "trained").rglob("meta.json"):
        meta.write_text(_redact(meta.read_text(encoding="utf-8")), encoding="utf-8")
    (out / "README.md").write_text(_card(n, n_dev), encoding="utf-8", newline="\n")
    hits = _scan(out)
    if hits:
        raise RuntimeError("forbidden content in the export, nothing uploaded:\n" + "\n".join(hits[:20]))
    return out


def upload(folder: Path, message: str) -> str:
    """Create/update the public model repo and the project collection; returns the collection slug."""
    subprocess.run(["hf", "repos", "create", HF_REPO, "--type", "model", "--exist-ok"], check=True)
    subprocess.run(["hf", "upload", HF_REPO, str(folder), ".", "--type", "model", "--commit-message", message], check=True)
    res = subprocess.run(["hf", "collections", "create", COLLECTION_TITLE, "--exists-ok", "--format", "json",
                          "--description", "Weights-blind simulation as a score for mechanistic explanations: replacement "
                          "networks, transcripts, trained models, and the target runs."], check=True, capture_output=True, text=True)
    slug = json.loads(res.stdout)["slug"] if res.stdout.strip().startswith("{") else res.stdout.strip().splitlines()[-1]
    for item, note in ((HF_REPO, "Replacement networks, agent transcripts, trained models (T-new, planted, students)"),
                       (TARGET_RUNS_REPO, "Target models: 22 one-layer modular-addition transformers, paper recipe")):
        subprocess.run(["hf", "collections", "add-item", slug, item, "model", "--note", note, "--exists-ok"], check=True)
    return slug
