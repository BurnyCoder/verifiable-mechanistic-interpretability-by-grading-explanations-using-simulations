"""No-agent controls and baselines (preregistration §7): everything graded without the simulator.

Local explanation:
- `random_init`        5 randomly initialised models graded against T0 (the floor).
- `wrong_targets`      every graded T0 agent replacement (E3/E4) also graded against T1, T2, dev, T-paper and the
                       no-mechanism models wd0_s*, rand_s*; H7 statistic d = HS(T0) − max HS(wrong) per run.
- `trajectory`         every T0 E3/E4 replacement graded against all 401 of T0's checkpoints, next to restricted loss (H8).
- `planted`            reference-compiled E3 model for T0 trained further; the step-0 model graded against each snapshot (H4b).
- `baselines`          independent retrains (9 other wd1 seeds), students distilled on output probabilities (trained), Fourier-restricted M,
                       weights dump; written to results/baselines/<target>.json.
Global context: these runs need no LLM; they are deterministic given the fixed seeds and finish in minutes.
Sources: preregistration §5, §7; restricted loss — grokviz.metrics.restricted_loss (paper Sec. 5.1).
"""

from __future__ import annotations  # postponed annotations

import json  # results files
from pathlib import Path  # paths

import numpy as np  # arrays
import torch  # models

from vmi import targets, weights  # target loading, weight files
from vmi.analysis import stats as st  # Wilcoxon, Spearman
from vmi.config import REPO_ROOT, Settings  # paths
from vmi.grader.score import grade_models, grade_npz  # grading

RES = REPO_ROOT / "results"
WRONG = ["T1", "T2", "dev", "T-paper", "wd0_s0", "wd0_s1", "wd0_s2", "wd0_s3", "wd0_s4", "rand_s0", "rand_s1", "rand_s2"]


def _dump(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=float), encoding="utf-8", newline="\n")


def random_init(settings: Settings, target: str = "T0", seeds=range(5)) -> list[dict]:
    """Reference indices 0–4 correspond to initialization seeds 1000–1004, shared with the first students."""
    from grokviz.model import GrokTransformer
    m = targets.load_model(settings, target)
    rows = [{"seed": s, "init_seed": 1000+s, **grade_models(m, GrokTransformer(seed=1000 + s), secondary=False)}
            for s in seeds]
    _dump(RES / "controls" / f"random_init_{target}.json", rows)
    return rows


def _agent_runs(levels=("E3", "E4"), target="T0", max_round=99, stages=("main",)) -> list[dict]:
    """Archived main-simulator agent runs with valid weights (H7/H8 replay saved weights.npz files)."""
    from vmi.analysis.hypotheses import MAIN_MODEL
    out = []
    for p in sorted((RES / "runs").glob("*.json")):
        r = json.loads(p.read_text(encoding="utf-8"))
        if r["target"] == target and r["level"] in levels and r.get("variant", "") == "" and r["stage"] in stages \
                and r.get("model") == MAIN_MODEL and int(r.get("round", 0)) <= max_round and not r.get("failed"):
            out.append(r)
    return out


def _archived_hs(model, path: Path) -> float:
    """H7/H8 only replay previously successful runs. Missing evidence cannot be scored as an agent failure."""
    grade = grade_npz(model, path, secondary=False)
    if grade["failed"] or not np.isfinite(grade["hs"]):
        raise ValueError(f"Cannot replay {path}: {grade['error'] or 'nonfinite HS'}")
    return grade["hs"]


def _checkpoint_loss(model, grid, key):
    """Always cast before evaluating. The pinned RunStore reuses a model that grading mutates in place.

    https://github.com/BurnyCoder/visualizing-grokking-modular-addition-in-transformer/blob/d52a8981cc4f491f65c56240694e17ccb2d076aa/src/grokviz/runstore.py#L101-L108
    """
    from grokviz import metrics as gm
    acts = gm.evaluate(model.to(grid.F.device, torch.float64), grid)
    return gm.restricted_loss(acts.logits, grid, key)


def wrong_targets(settings: Settings, max_round: int) -> dict:
    """H7: grade every T0 E3/E4 agent replacement against wrong targets; Wilcoxon on d = HS(T0) − max HS(wrong)."""
    runs = _agent_runs(max_round=max_round)
    models = {t: targets.load_model(settings, t) for t in WRONG}
    rows = []
    for r in runs:
        npz = settings.runs_dir / r["run_id"] / "work_out" / "weights.npz"
        hs_wrong = {t: _archived_hs(m, npz) for t, m in models.items()}
        rows.append({"run_id": r["run_id"], "level": r["level"], "hs_T0": r["hs"], "hs_wrong": hs_wrong,
                     "d": r["hs"] - max(hs_wrong.values())})
    d = np.array([x["d"] for x in rows])
    w = st.wilcoxon_greater(d) if len(d) else {"p": None, "median": None}
    n = len(rows)
    verdict = st.verdict(w["p"], bool(w["median"] and w["median"] > 0), w["min_p"])
    out = {"N_runs": n, "verdict": verdict, "wilcoxon": w, "rows": rows}
    _dump(RES / "controls" / "wrong_targets_T0.json", out)
    return out


def trajectory(settings: Settings, max_round: int, every: int = 1) -> dict:
    """H8 (preregistration §5): grade every T0 E3/E4 replacement against each of T0's 401 checkpoints; per replacement,
    Spearman ρ of HS(t) with −log restricted loss(t); supported only if every ρ > 0.

    Deviation 8 (audit 2026-11-22): rounds 1–2 had used only the highest-HS replacement and every 10th checkpoint (41),
    labelled "all checkpoints"; this follows §5 as written. Descriptive: checkpoints of one run are not independent.

    Negative controls (post hoc, audit 2026-11-22 second pass): ρ between two quantities that both trend over training
    is positive for many pairs, so the same ρ is computed for replacements built without T0's mechanism — W-freq (wrong
    frequencies), E1 (algorithm only) and E0 (no explanation). If HS tracks circuit formation specifically, their ρ
    should not be positive like the E3/E4 replacements'. They do not enter the preregistered verdict.

    Positive control (post hoc, audit 4, `scripts/audit4/h8_positive_control.py`): final T0 itself and every other
    network with T0's frequencies rise the same way during circuit formation, and the size of the whole-trajectory ρ is
    set by drift after grokking, so ρ > 0 shows shared frequency structure, not a separate tracking ability."""
    from grokviz.runstore import RunStore
    runs = _agent_runs(max_round=max_round)
    if not runs:
        return {}
    controls = _agent_runs(levels=("W-freq", "E1", "E0"), max_round=max_round, stages=("main", "controls"))
    store = RunStore(targets.run_dir(settings, targets.resolve("T0").run_id))
    grid = targets.grid("T0", "cuda" if torch.cuda.is_available() else "cpu")
    key = targets.published_key_freqs(settings, "T0")
    npz = {r["run_id"]: settings.runs_dir / r["run_id"] / "work_out" / "weights.npz" for r in runs + controls}
    steps, rl, hs = [], [], {rid: [] for rid in npz}
    for t, step, model in store.iter_models("cpu", every=every):
        steps.append(step)
        rl.append(_checkpoint_loss(model, grid, key))
        for rid, p in npz.items():
            hs[rid].append(_archived_hs(model, p))
    neg_log_rl = -np.log(np.array(rl))
    rho = lambda v: float(st.stats.spearmanr(v, neg_log_rl).statistic)  # noqa: E731
    reps = [{"run_id": r["run_id"], "rho": rho(hs[r["run_id"]]), "hs": hs[r["run_id"]]} for r in runs]
    ctrl = [{"run_id": r["run_id"], "level": r["level"], "rho": rho(hs[r["run_id"]]), "hs": hs[r["run_id"]]} for r in controls]
    by_level = {}
    for c in ctrl:
        by_level.setdefault(c["level"], []).append(c["rho"])
    rhos = [r["rho"] for r in reps]
    rows = [{"step": s, "hs": float(np.mean([hs[r["run_id"]][i] for r in runs])), "restricted_loss": rl[i]} for i, s in enumerate(steps)]
    out = {"N": f"{len(reps)} E3/E4 replacements × {len(steps)} checkpoints", "steps": steps, "restricted_loss": rl,
           "replacements": reps, "spearman_min": min(rhos), "spearman_hs_vs_neglog_restricted_loss": float(np.median(rhos)),
           "verdict": "supported" if min(rhos) > 0 else "not supported", "rows": rows,
           "negative_controls": ctrl, "negative_controls_by_level": by_level}
    _dump(RES / "controls" / "trajectory_T0.json", out)
    return out


def planted(settings: Settings, target: str = "T0", steps=(0, 100, 1000, 10000)) -> dict:
    """H4b: train the reference-compiled E3 model further on the task; grade the step-0 model against each snapshot."""
    from vmi.pipeline import load_explanation
    from vmi.reference.compile import compile_spec
    from vmi.training import train_from
    spec, _, _ = load_explanation(target, "E3")
    init = weights.validate(compile_spec(spec))
    snaps = train_from(init, mode="labels", steps=max(steps), snapshots=list(steps),
                       out_dir=settings.data_dir / "trained" / f"planted_{target}", split_seed=targets.resolve(target).split_seed)
    rows = []
    for s in steps:
        g = grade_models(weights.to_model(snaps[s]), weights.to_model(init), secondary=False)
        rows.append({"step": s, "hs": g["hs"], "kl_out": g["kl_out"], "snapshot_accuracy": g["target_accuracy"]})
    out = {"target": target, "rows": rows}
    _dump(RES / "controls" / f"planted_calibration_{target}.json", out)
    return out


def fourier_restricted(model) -> dict[str, np.ndarray]:
    """M with its embedding and unembedding projected onto the key-frequency (and constant) Fourier components."""
    from grokviz import metrics as gm
    from grokviz.fourier import fourier_basis
    F, _ = fourier_basis(113)
    key = gm.key_frequencies(model, F)
    keep = [0] + [i for k in key for i in (2 * k - 1, 2 * k)]
    Fk = F[keep].double().numpy()
    arr = weights.from_model(model)
    arr["W_E"][:, :113] = arr["W_E"][:, :113] @ Fk.T @ Fk  # keep only the key-frequency content along the token axis
    arr["W_U"][:, :113] = arr["W_U"][:, :113] @ Fk.T @ Fk
    return arr


def retrain_ids(target: str = "T0") -> list[str]:
    """The independent retrains of a target: nine `wd1` seeds other than the target and the dev target (§7); for
    T-paper also `wd1_s0` and the `split0_init*` runs (§7; not run, deviation 8)."""
    own = targets.resolve(target).run_id
    others = [f"wd1_s{s}" for s in range(11) if f"wd1_s{s}" != own and f"wd1_s{s}" != "wd1_s10"][:9]
    return ["wd1_s0", "split0_init100", "split0_init101", "split0_init102"] + others if target == "T-paper" else others


def baselines(settings: Settings, target: str = "T0") -> dict:
    """Independent retrains, distilled students, Fourier-restricted M and the weights dump, graded against the target."""
    from grokviz.model import GrokTransformer
    from vmi.grader.activations import collect
    from vmi.training import train_from
    m = targets.load_model(settings, target)
    others = retrain_ids(target)
    retrains = [{"run": r, **grade_models(m, targets.load_model(settings, r), secondary=False)} for r in others]
    teacher = collect(m.double(), "cuda" if torch.cuda.is_available() else "cpu").logits
    students = []
    for s in (1000, 1001, 1002):
        init = weights.from_model(GrokTransformer(seed=s))
        snap = train_from(init, mode="distill", steps=20000, snapshots=[20000], teacher_logits=teacher,
                          out_dir=settings.data_dir / "trained" / f"student_{target}_s{s}")
        students.append({"seed": s, **grade_models(m, weights.to_model(snap[20000]), secondary=False)})
    fr = grade_models(m, weights.to_model(fourier_restricted(targets.load_model(settings, target))), secondary=False)
    dump = grade_models(m, weights.to_model(weights.from_model(targets.load_model(settings, target))), secondary=False)
    out = {"target": target, "retrains": retrains, "students": students, "fourier_restricted": fr, "weights_dump": dump,
           "weights_dump_length": {"numbers": int(sum(np.prod(s) for _, s in weights.SCHEMA.values()))}}
    _dump(RES / "baselines" / f"{target}.json", out)
    return out


LOGIT_FVU_CRITERION = 0.05  # deviation 16(a): a logit student counts as trained only below this centred-logit FVU


def logit_students(settings: Settings, target: str = "T0", seeds=(1000, 1001, 1002), steps: int = 20000) -> list[dict]:
    """Post hoc (audit 9, deviation 16(a), pre-specified before training): students trained to match the target's
    per-input-centred logits (squared error, all 113² inputs, same initialisations, recipe and step count as the
    KL students), graded like them; added to results/baselines/<target>.json as `students_logit`.

    The §7 students minimise KL at temperature 1 and so copy output probabilities, not logits; these test whether
    copying the full (centred) logits, which carry the key frequencies, copies the hidden states too."""
    from grokviz.model import GrokTransformer
    from vmi.grader.activations import collect
    from vmi.grader.metrics import centred_logit_fvu
    from vmi.training import train_from
    m = targets.load_model(settings, target)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    teacher = collect(m.double(), dev).logits
    rows = []
    for s in seeds:
        snap = train_from(weights.from_model(GrokTransformer(seed=s)), mode="logit_mse", steps=steps, snapshots=[steps],
                          teacher_logits=teacher, out_dir=settings.data_dir / "trained" / f"student_logit_{target}_s{s}")
        student = weights.to_model(snap[steps])
        fvu = centred_logit_fvu(teacher, collect(student.double(), dev).logits)
        rows.append({"seed": s, **grade_models(m, student, secondary=False), "centred_logit_fvu": fvu,
                     "converged": fvu < LOGIT_FVU_CRITERION})
    path = RES / "baselines" / f"{target}.json"
    out = json.loads(path.read_text(encoding="utf-8"))  # keep every other entry exactly as it is
    out["students_logit"] = rows
    _dump(path, out)
    return rows
