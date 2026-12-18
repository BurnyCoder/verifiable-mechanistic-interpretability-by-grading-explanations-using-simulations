"""Concrete example networks and their outputs, next to the ground truth (README highlights, paper results).

Local explanation: `panel_models` loads the target and one network per condition: the main simulator's first
replacement for E3, E4, E1, W-freq and W-alg, one independent retrain and one random initialisation.
`output_rows` runs them on every input and returns, for a few example inputs, each network's answer and confidence
next to the true answer (a+b) mod 113. The inputs are three fixed sums (including wrap-around) plus the first inputs
on which an explanation-built network answers wrongly, so errors are shown, not hidden. `animation_models` loads one
network per ANIMATION_PANELS entry (method, controls, baselines, ablations) with its stored grades, for the animation.
Global context: used by `figures.fig_examples` / `figures.fig_outputs` / `figures.anim_conditions` and
`tables.outputs_table`; nothing here is
typed by hand, every value comes from the saved weights in the runs folder and the published target runs.
Sources: input order a·p + b and read-out at the '=' position (`grader.activations.collect`, paper code / ARENA).
"""

from __future__ import annotations  # postponed annotations

import torch  # model outputs

from vmi.analysis.hypotheses import _select, load_runs  # same run selection as the tests
from vmi.config import P  # modulus

FIXED_INPUTS = [(5, 7), (60, 80), (112, 112)]  # an ordinary sum, a wrap-around sum, the largest input
PANELS = [("E3", "true"), ("E4", "true"), ("E1", "true"), ("W-freq", "control"), ("W-alg", "control")]
# One animation frame per entry, in the order method → controls → baselines → ablations (README animation). Agent
# entries take the condition's first run (seed 0), the same fixed rule as PANELS; no-agent entries name a stored network.
ANIMATION_PANELS = [
    {"name": "agent, E1", "role": "method: algorithm only", "kind": "true", "level": "E1"},
    {"name": "agent, E2", "role": "method with frequencies and target loss", "kind": "true", "level": "E2"},
    {"name": "agent, E3", "role": "method: + per-frequency details", "kind": "true", "level": "E3"},
    {"name": "agent, E4", "role": "method: + per-neuron table", "kind": "true", "level": "E4"},
    {"name": "agent, E0", "role": "control: no explanation", "kind": "control", "level": "E0"},
    {"name": "agent, W-freq", "role": "control: wrong frequencies", "kind": "control", "level": "W-freq"},
    {"name": "agent, W-alg", "role": "control with mixed Clock and Pizza cues", "kind": "control", "level": "W-alg"},
    {"name": "agent, W-role", "role": "control: wrong component roles", "kind": "control", "level": "W-role"},
    {"name": "agent, W-scramble", "role": "control: redrawn neuron table", "kind": "control", "level": "W-scramble"},
    {"name": "retrain (wd1_s2)", "role": "baseline: same recipe, other seed", "kind": "reference", "network": "retrain"},
    {"name": "KL-distilled student (seed 1000)", "role": "baseline: trained on the target's output probabilities",
     "kind": "reference", "network": "student"},
    {"name": "random init (index 0)", "role": "untrained control, model seed 1000", "kind": "reference", "network": "random"},
    {"name": "agent, E3, effort low", "role": "ablation: low reasoning effort", "kind": "true", "level": "E3",
     "variant": "effort-low"},
    {"name": "qwen3.5-4b, E3", "role": "ablation: small local simulator", "kind": "true", "level": "E3",
     "model": "qwen3.5-4b"},
]


def _first_run(settings, runs: list[dict], target: str, level: str, model: str | None = None,
               variant: str = "") -> tuple[dict, object] | None:
    """The condition's first run (lowest seed, the figures' fixed rule) and its saved replacement network, or None
    when the condition has no run or its weights are not on this machine."""
    from vmi import weights
    from vmi.analysis.hypotheses import MAIN_MODEL
    rs = sorted(_select(runs, target=target, level=level, model=model or MAIN_MODEL, variant=variant),
                key=lambda r: r["seed"])
    npz = rs and settings.runs_dir / rs[0]["run_id"] / "work_out" / "weights.npz"
    return (rs[0], weights.to_model(weights.load_npz(npz))) if npz and npz.exists() else None


def _retrain(target: str) -> str:
    """The fixed independent retrain shown next to a target: wd1_s2, or wd1_s3 when the target is wd1_s2 itself."""
    from vmi import targets
    return "wd1_s2" if targets.resolve(target).run_id != "wd1_s2" else "wd1_s3"


def panel_models(max_round: int, target: str = "T0") -> list[dict]:
    """[{name, kind, model, hs}] for the target and one network per condition (float64, CPU)."""
    from grokviz.model import GrokTransformer

    from vmi import targets
    from vmi.config import load
    from vmi.grader.score import grade_models
    settings = load()
    runs = [r for r in load_runs(max_round) if not r.get("failed")]
    M = targets.load_model(settings, target).double()
    out = [{"name": f"target {target}", "kind": "target", "model": M, "hs": None}]
    for lv, kind in PANELS:
        if found := _first_run(settings, runs, target, lv):
            out.append({"name": f"agent, {lv}", "kind": kind, "model": found[1].double(), "hs": found[0]["hs"]})
    retrain = _retrain(target)
    for name, model in ((f"retrain ({retrain})", targets.load_model(settings, retrain).double()),
                        ("random init", GrokTransformer(seed=1000).double())):
        out.append({"name": name, "kind": "reference", "model": model, "hs": grade_models(M, model, secondary=False)["hs"]})
    for p in out:
        p["model"] = p["model"].cpu()  # grading moves models to the GPU in place
    return out


def animation_models(max_round: int, target: str = "T0") -> list[dict]:
    """[{name, role, kind, model, hs, kl_out, accuracy, source}] for the target and every ANIMATION_PANELS entry.

    The grades are the stored ones (agent runs: results/runs/<run_id>.json; no-agent networks: results/baselines and
    results/controls), so the animation shows the same numbers as the README tables; entries whose network or grade
    is missing are skipped, never faked."""
    import json

    from grokviz.model import GrokTransformer

    from vmi import targets, weights
    from vmi.config import REPO_ROOT, load
    settings = load()
    res = REPO_ROOT / "results"
    runs = [r for r in load_runs(max_round) if not r.get("failed")]
    M = targets.load_model(settings, target).double().cpu()
    base = json.loads((res / "baselines" / f"{target}.json").read_text(encoding="utf-8"))
    dump = base["weights_dump"]  # the target graded against itself (all weights copied): its own accuracy, HS and KL
    out = [{"name": f"target {target}", "role": "ground truth", "kind": "target", "model": M, "hs": dump["hs"],
            "kl_out": dump["kl_out"], "accuracy": dump["accuracy"], "source": f"results/baselines/{target}.json"}]
    rand = json.loads((res / "controls" / f"random_init_{target}.json").read_text(encoding="utf-8"))
    retrain = _retrain(target)  # same fixed choice as panel_models
    stored = {"retrain": next((r for r in base["retrains"] if r.get("run") == retrain), None),
              "student": next((s for s in base["students"] if s["seed"] == 1000), None),
              "random": next((r for r in rand if r["seed"] == 0), None)}  # nonagent.random_init: seed s → init 1000 + s
    student = settings.data_dir / "trained" / f"student_{target}_s1000" / "step_020000.npz"  # nonagent.baselines snapshot
    for spec in ANIMATION_PANELS:
        if "level" in spec:
            found = _first_run(settings, runs, target, spec["level"], spec.get("model"), spec.get("variant", ""))
            if not found:
                continue
            (grade, model), source = found, found[0]["run_id"]
        else:
            grade = stored[spec["network"]]
            if grade is None or (spec["network"] == "student" and not student.exists()):
                continue
            model = {"retrain": lambda: targets.load_model(settings, retrain),
                     "student": lambda: weights.to_model(weights.load_npz(student)),
                     "random": lambda: GrokTransformer(seed=1000)}[spec["network"]]()
            source = {"retrain": f"results/baselines/{target}.json", "student": f"results/baselines/{target}.json",
                      "random": f"results/controls/random_init_{target}.json"}[spec["network"]]
        out.append({"name": spec["name"], "role": spec["role"], "kind": spec["kind"], "model": model.double().cpu(),
                    "hs": grade["hs"], "kl_out": grade["kl_out"], "accuracy": grade["accuracy"], "source": source})
    return out


@torch.no_grad()
def output_rows(panels: list[dict], n_errors: int = 2) -> tuple[list[tuple[int, int]], dict[str, list[tuple[int, float]]], dict[str, float]]:
    """Example inputs, each network's (answer, probability) on them, and each network's accuracy on all p² inputs."""
    from vmi.grader.activations import collect
    probs = {p["name"]: torch.softmax(collect(p["model"], "cpu").logits, -1) for p in panels}
    truth = torch.tensor([(a + b) % P for a in range(P) for b in range(P)])
    acc = {k: float((v.argmax(-1) == truth).double().mean()) for k, v in probs.items()}
    inputs = list(FIXED_INPUTS)
    for p in panels:  # first wrong answer of each explanation-built network, until n_errors are shown
        if p["name"].startswith("agent") and len(inputs) < len(FIXED_INPUTS) + n_errors:
            wrong = torch.nonzero(probs[p["name"]].argmax(-1) != truth).flatten()
            if len(wrong):
                i = int(wrong[0])
                if (i // P, i % P) not in inputs:
                    inputs.append((i // P, i % P))
    answers = {k: [(int(v[a * P + b].argmax()), float(v[a * P + b].max())) for a, b in inputs] for k, v in probs.items()}
    return inputs, answers, acc
