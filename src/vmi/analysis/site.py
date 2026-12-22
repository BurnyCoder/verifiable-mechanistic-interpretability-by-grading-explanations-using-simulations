"""Data file for the interactive GitHub Pages site (docs/index.html reads docs/data.json), plus the figures it shows.

Local explanation: collects every graded agent run (all stages and targets), the reference compiler's scores, the
no-agent reference points, the hypothesis verdicts and the key-results text into one JSON file; the page draws its
charts and tables from it, so the site, like README and paper, shows only numbers read from results/. The one-image
summary and the per-network animation are copied from reports/figures into docs/figures (`copy_figures`).
Global context: written by `vmi analyse` after the hypotheses and tables.
"""

from __future__ import annotations  # postponed annotations

import json  # results
import math  # NaN filtering
import shutil  # figure copies
from pathlib import Path  # paths

from vmi.analysis import tables  # key results, hypotheses
from vmi.config import REPO_ROOT  # paths

RES = REPO_ROOT / "results"
OUT = REPO_ROOT / "docs" / "data.json"
KEYS = ("hs", "kl_out", "accuracy", "matched_neuron_corr", "centred_logit_fvu", "calibrated_kl")
FIGURES = ("summary_card.png", "conditions_T0.gif")  # drawn by `figures.make_all` into reports/figures; the page shows them


def _clean(x):
    return None if isinstance(x, float) and not math.isfinite(x) else x


def copy_figures(dest: Path = OUT.parent / "figures") -> list[Path]:
    """Copy the figures the page embeds into docs/figures: the site publishes the docs/ folder only
    (https://docs.github.com/en/pages/getting-started-with-github-pages/configuring-a-publishing-source-for-your-github-pages-site),
    so it cannot link to reports/figures. Figures not drawn yet are skipped."""
    from vmi.analysis.figures import OUT as FIG
    dest.mkdir(parents=True, exist_ok=True)
    return [Path(shutil.copyfile(FIG / n, dest / n)) for n in FIGURES if (FIG / n).exists()]


def build(max_round: int, destination=None) -> dict:
    runs = []
    for p in sorted((RES / "runs").glob("*.json")):
        r = json.loads(p.read_text(encoding="utf-8"))
        if r.get("stage") == "dev" or not 1 <= int(r.get("round", 0)) <= max_round:
            continue
        runs.append({"run_id": r["run_id"], "stage": r["stage"], "target": r["target"], "level": r["level"],
                     "variant": r.get("variant", ""), "model": r["model"], "seed": r["seed"], "round": r.get("round"),
                     "failed": r.get("failed", False), "cost_usd": r.get("agent", {}).get("cost_usd"),
                     "seconds": r.get("agent", {}).get("seconds"), **{k: _clean(r.get(k)) for k in KEYS}})
    compiler = []
    for d in sorted((RES / "compiler").glob("*")):
        for p in sorted(d.glob("*.json")):
            c = json.loads(p.read_text(encoding="utf-8"))
            compiler.append({"target": d.name, "level": p.stem, **{k: _clean(c.get(k)) for k in KEYS}})
    refs = []
    for t in ("T0",):
        b = RES / "baselines" / f"{t}.json"
        ri = RES / "controls" / f"random_init_{t}.json"
        if ri.exists():
            refs += [{"target": t, "kind": "random init", "hs": x["hs"], "kl_out": x["kl_out"]} for x in json.loads(ri.read_text())]
        if b.exists():
            d = json.loads(b.read_text())
            refs += [{"target": t, "kind": "independent retrain", "hs": x["hs"], "kl_out": x["kl_out"]} for x in d["retrains"]]
            # audit 9 + 2026-12-22 deep audit: keep converged post-hoc logit-matched students (FVU < 0.05) separate from
            # unconverged ones (deviation 16(a): unconverged students are not interpreted and excluded from mean lines).
            refs += [{"target": t, "kind": "probability-distilled student", "hs": x["hs"], "kl_out": x["kl_out"]} for x in d["students"]]
            if max_round >= 2:
                sl = d.get("students_logit", [])
                n_conv = sum(bool(x.get("converged")) for x in sl)
                for x in sl:
                    conv = bool(x.get("converged"))
                    kind = (f"logit-matched student, converged ({n_conv}/{len(sl)}, post hoc)" if conv
                            else "logit-matched student, unconverged (not interpreted)")
                    refs.append({"target": t, "kind": kind, "converged": conv, "hs": x["hs"], "kl_out": x["kl_out"]})
    hyp = RES / f"hypotheses_round{max_round}.json"
    H = json.loads(hyp.read_text())["hypotheses"] if hyp.exists() else {}
    from vmi.analysis.predictions import _verdict, prediction_rows  # same rows and verdict text as the docs' table
    pred = {r["id"]: r for r in prediction_rows(max_round)}
    verdicts = [{"id": k, "verdict": _verdict(v),  # preregistered reading first (audit 8)
                 "evidence": str(v.get("label", v.get("N", ""))), "predicted": pred.get(k, {}).get("predicted", ""),
                 "observed": pred.get(k, {}).get("observed", ""), "matches": pred.get(k, {}).get("matches", "")}
                for k, v in H.items()]
    from vmi.analysis.predictions import replication_rows
    data = {"round": max_round, "runs": runs, "compiler": compiler, "references": refs, "hypotheses": verdicts,
            "replications": replication_rows(max_round),
            "key_results_md": tables.key_results(max_round)}
    (destination or OUT).write_text(json.dumps(data, indent=1), encoding="utf-8", newline="\n")
    if destination is None:  # the latest round's page also shows the summary card and the animation
        copy_figures()
    return data
