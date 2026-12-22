"""Static figures generated from results/ (no hand-typed numbers): written to reports/figures/*.png.

Local explanation: each `fig_*` function reads results files, draws one matplotlib figure and returns its path;
`make_all(round)` draws every figure whose inputs exist. Colours follow one rule everywhere: blue = true explanation,
orange = control (no or wrong explanation), aqua = no-agent reference points; marker shape separates agent runs
(filled circle) from the agent-free reference compiler (open diamond), so identity never rests on colour alone.
Two measures with different scales get two panels, never two y-axes. `fig_summary_card` draws the whole study as one
16:9 image for a post on X; `fig_poster` draws it as a NeurIPS conference poster (140 × 90 cm, PDF and PNG) from the
same panels at a larger scale; `anim_conditions` writes a GIF with one frame per condition (the README's video).
Global context: `vmi analyse` calls `make_all`; README, paper, summary and site embed these PNGs.
Palette: the validated default categorical palette (slots 1–3 pass the all-pairs colour-vision-deficiency check) of
the dataviz guidance used for this project; matplotlib API: https://matplotlib.org/stable/api/
"""

from __future__ import annotations  # postponed annotations

import json  # results files
from pathlib import Path  # output paths

import matplotlib  # plotting backend selection

matplotlib.use("Agg")  # file output only (no display; works in background jobs)
import matplotlib.pyplot as plt  # noqa: E402  figures
import numpy as np  # noqa: E402  arrays

from vmi.analysis.hypotheses import LOCAL_MODELS, MAIN_MODEL, _select, load_runs  # noqa: E402  same selection as the tests
from vmi.config import REPO_ROOT  # noqa: E402  paths

RES = REPO_ROOT / "results"
OUT = REPO_ROOT / "reports" / "figures"
TRUE, CTRL, REF = "#2a78d6", "#eb6834", "#1baf7a"  # categorical slots 1–3: true explanation, control, no-agent reference
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]  # slots 1–4 for simulators (adjacent-pair safe; shapes added)
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e6e5e1", "#fcfcfb"  # text, secondary text, grid, chart surface
LADDER = ["E0", "E1", "E2", "E3", "E4", "W-freq", "W-alg", "W-role", "W-scramble"]
IS_TRUE = {"E1", "E2", "E3", "E4", "E-paper"}

plt.rcParams.update({"figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
                     "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
                     "axes.spines.top": False, "axes.spines.right": False, "font.size": 9, "axes.titlesize": 10,
                     "legend.frameon": False, "lines.linewidth": 2})


def _json(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _save(fig, name: str, tight: bool = True) -> Path:
    """Write reports/figures/<name>.png at 200 dpi; tight=False keeps the exact figure size (fixed-size post images)."""
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / f"{name}.png"
    fig.savefig(p, dpi=200, bbox_inches="tight" if tight else None)
    plt.close(fig)
    return p


def _references(target: str) -> dict[str, list[dict]]:
    """Interpretable no-agent reference points for horizontal lines (random init, retrains, students).

    Deviation 16(a) specifies that logit-matched students missing FVU < 0.05 are not interpreted, so only converged
    logit-matched students enter the reference line and summary table; unconverged runs stay visible as hollow markers
    in `_kl_hs_scatter`.
    """
    b = _json(RES / "baselines" / f"{target}.json") or {}
    sl = b.get("students_logit", [])
    sl_conv = [r for r in sl if r.get("converged")]
    label_sl = (f"logit-matched student, converged ({len(sl_conv)}/{len(sl)}, post hoc)"
                if sl_conv and len(sl_conv) < len(sl) else "logit-matched students (post hoc)")
    return {k: v for k, v in (("random init", _json(RES / "controls" / f"random_init_{target}.json") or []),
                              ("retrains", b.get("retrains", [])), ("KL-distilled students", b.get("students", [])),
                              (label_sl, sl_conv)) if v}


def _unconverged_logit_students(target: str) -> list[dict]:
    """Post-hoc logit-matched students that missed FVU < 0.05 (drawn separately as hollow markers, never averaged)."""
    b = _json(RES / "baselines" / f"{target}.json") or {}
    return [r for r in b.get("students_logit", []) if not r.get("converged")]


def _reference_lines(ax, target: str, key: str, x_label: float, fontsize: float = 7, k: float = 1.0) -> None:
    """Dashed green line at the mean of each interpretable no-agent reference, labelled at x_label.

    Lines closer than 12 px (× k, the poster's scale) share one label, so labels never overprint or float between lines
    (set the y scale first)."""
    def _lbl(name: str, n: int) -> str:
        return name if "(" in name and "/" in name else f"{name} (n={n})"

    refs = sorted(((float(np.mean([r[key] for r in rs])), _lbl(name, len(rs))) for name, rs in _references(target).items()))
    groups: list[list[tuple[float, str]]] = []
    for m, label in refs:
        ax.axhline(m, color=REF, linewidth=k, linestyle=(0, (4, 3)), zorder=1)
        px = ax.transData.transform((0, max(m, 1e-12)))[1]
        if groups and px - ax.transData.transform((0, max(groups[-1][-1][0], 1e-12)))[1] < 12 * k:
            groups[-1].append((m, label))
        else:
            groups.append([(m, label)])
    for g in groups:
        # Place labels on the uncluttered side of each line (below the top and lowest HS lines, shifted left of W-role
        # in the mid-low HS band, and left-aligned for the high KL line where W-role's compiler diamond sits on the
        # right) behind data markers (zorder=2.5) with a light background pad so text never collides with markers.
        top_m = max(m for m, _ in g)
        bot_m = min(m for m, _ in g)
        lbl = " ≈ ".join(lbl for _, lbl in g)
        below = (key == "hs" and (top_m > 0.7 or top_m < 0.15)) or (key == "kl_out" and 1e-4 < top_m < 1e-1)
        mid_hs = (key == "hs" and 0.15 <= top_m <= 0.4)
        left_kl = (key == "kl_out" and top_m > 1.0)
        x_pos = -0.35 if left_kl else (x_label - 1.85 if mid_hs else x_label)
        anchor_y = bot_m if below else top_m
        ha = "left" if left_kl else "right"
        va = "top" if below else "bottom"
        dy = -3 * k if below else 2 * k
        ax.annotate(lbl, (x_pos, anchor_y), xytext=(2 if left_kl else -2, dy), textcoords="offset points", color=INK2,
                    fontsize=fontsize, ha=ha, va=va, zorder=2.5,
                    bbox={"boxstyle": "round,pad=0.12", "facecolor": SURFACE, "edgecolor": "none", "alpha": 0.85})


def fig_ladder(max_round: int, target: str = "T0") -> Path | None:
    """HS and output KL per explanation: every main-simulator run (dots) and the reference compiler (diamonds)."""
    runs = load_runs(max_round)  # preregistration §4: primary plots retain failed runs as zero models
    levels = [lv for lv in LADDER if _select(runs, target=target, level=lv) or (RES / "compiler" / target / f"{lv}.json").exists()]
    if not levels:
        return None
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, key, title in ((axes[0], "hs", "Hidden-state similarity HS ↑"), (axes[1], "kl_out", "Output KL (nats, log) ↓")):
        for i, lv in enumerate(levels):
            col = TRUE if lv in IS_TRUE else CTRL
            vals = [r[key] for r in _select(runs, target=target, level=lv)]
            # audit 8: ±0.18 jitter, thin same-colour edge and alpha 0.8, so the three runs of a condition do not hide
            # one another behind white-edged markers (E1's and E2's runs used to merge into one dot)
            ax.scatter(np.full(len(vals), i) + np.linspace(-0.18, 0.18, len(vals)) if len(vals) > 1 else [i] * len(vals),
                       vals, s=28, color=col, alpha=0.8, edgecolor=col, linewidth=0.5, zorder=3)
            c = _json(RES / "compiler" / target / f"{lv}.json")
            if c:
                ax.scatter([i + 0.34], [max(c[key], 1e-9)], s=40, marker="D", facecolor="none", edgecolor=col, linewidth=1.5, zorder=3)
        if key == "kl_out":
            ax.set_yscale("log")
        else:
            ax.set_ylim(-0.02, 1.02)
        _reference_lines(ax, target, key, len(levels) - 0.5)
        ax.set_xticks(range(len(levels)), levels, rotation=30)
        ax.set_title(title, loc="left")
    n = min((len(_select(runs, target=target, level=lv)) for lv in levels), default=0)
    h = [plt.Line2D([], [], marker="o", color=TRUE, linestyle="", label=f"{MAIN_MODEL} run, true explanation"),
         plt.Line2D([], [], marker="o", color=CTRL, linestyle="", label=f"{MAIN_MODEL} run, control explanation"),
         plt.Line2D([], [], marker="D", markerfacecolor="none", color=INK2, linestyle="", label="reference compiler (no agent)"),
         plt.Line2D([], [], color=REF, linestyle=(0, (4, 3)), linewidth=1, label="no-agent reference (mean)")]
    fig.legend(handles=h, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.16))
    fig.suptitle(f"Target {target}: scores per explanation (round {max_round}, N = {n} run(s) per condition)", x=0.01, ha="left")
    return _save(fig, f"ladder_{target}")


def _kl_hs_scatter(ax, runs: list[dict], target: str, k: float = 1.0) -> list:
    """Output KL (x, log) against HS (y) for each explanation's runs (one marker shape per explanation; blue true, orange
    control) and the no-agent networks (green); returns the legend handles. Marker areas scale with k², lines with k."""
    shape = dict(zip(LADDER, ["P", "o", "s", "D", "^", "v", "<", ">", "X"]))  # explanation → marker
    handles = []
    for lv in LADDER:
        col = TRUE if lv in IS_TRUE else CTRL
        rs = _select(runs, target=target, level=lv)
        if rs:
            ax.scatter([max(r["kl_out"], 1e-9) for r in rs], [r["hs"] for r in rs], s=42 * k * k, marker=shape[lv],
                       color=col, alpha=0.85, edgecolor=INK, linewidth=0.4 * k, zorder=3)
            handles.append(plt.Line2D([], [], marker=shape[lv], color=col, markeredgecolor=INK, markeredgewidth=0.4 * k,
                                      linestyle="", label=f"{lv} ({'true' if lv in IS_TRUE else 'control'}, n={len(rs)})"))
    ref_marker = {"random init": "*", "retrains": "p", "KL-distilled students": "d"}
    for name, rs in _references(target).items():
        mk = ref_marker.get(name, "8")
        ax.scatter([max(r["kl_out"], 1e-9) for r in rs], [r["hs"] for r in rs], s=46 * k * k, marker=mk,
                   color=REF, alpha=0.85, edgecolor=INK, linewidth=0.4 * k, zorder=2)
        tag = name if "(" in name and "/" in name else f"{name} (no agent, n={len(rs)})"
        handles.append(plt.Line2D([], [], marker=mk, color=REF, markeredgecolor=INK, markeredgewidth=0.4 * k,
                                  linestyle="", label=tag))
    unconv = _unconverged_logit_students(target)
    if unconv:  # show unconverged students transparently as hollow markers rather than pooling them with converged
        ax.scatter([max(r["kl_out"], 1e-9) for r in unconv], [r["hs"] for r in unconv], s=46 * k * k, marker="8",
                   facecolor="none", edgecolor=REF, linewidth=1.3 * k, zorder=2)
        handles.append(plt.Line2D([], [], marker="8", markerfacecolor="none", markeredgecolor=REF,
                                  markeredgewidth=1.3 * k, linestyle="",
                                  label=f"logit-matched, unconverged (not interpreted, n={len(unconv)})"))
    ax.set_xscale("log")
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("← Closer output probabilities   ·   KL(M ‖ M̂), nats (log scale, floor 1e-9)")
    ax.set_ylabel("HS  ·  higher = more predictable hidden states")
    return handles


def fig_kl_vs_hs(max_round: int, target: str = "T0") -> Path | None:
    """Output divergence (x, log) against held-out linear predictability (y) for runs and no-agent references.

    Audit 9: one marker shape per explanation, named in a legend outside the axes; the earlier per-condition text labels
    sat under the points in the crowded high-HS band and were hidden or clipped."""
    runs = load_runs(max_round)  # preregistration §4: retain failed runs as zero models
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    handles = _kl_hs_scatter(ax, runs, target)
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=7,
              title=f"{MAIN_MODEL} runs (blue/orange), no-agent networks (green)", title_fontsize=7)
    ax.set_title(f"Target {target}: output KL vs hidden-state similarity, round {max_round}", loc="left")
    return _save(fig, f"kl_vs_hs_{target}")


def fig_planted(target: str = "T0") -> Path | None:
    """H4b calibration: score of the planted (compiled E3) model against itself trained further."""
    d = _json(RES / "controls" / f"planted_calibration_{target}.json")
    if not d:
        return None
    rows = d["rows"]
    x = range(len(rows))
    # Audit 4: the snapshot's own task accuracy is drawn too — its dip and recovery is what makes KL rise and fall, so
    # without it the KL panel reads as a grader failure. Snapshots are categorical (0, 100, 1k, 10k steps): markers only,
    # no connecting lines, so the uneven spacing is not drawn as a trajectory.
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 2.8))
    for ax, key, title in ((axes[0], "hs", "HS ↑"), (axes[1], "kl_out", "Output KL (nats) ↓"),
                           (axes[2], "snapshot_accuracy", "Snapshot task accuracy")):
        ax.plot(x, [r[key] for r in rows], color=TRUE, marker="o", markersize=6, linestyle="none")
        ax.set_xticks(list(x), [f"{r['step']:,}" for r in rows])
        ax.set_xlabel("further training steps (snapshot)")
        ax.set_title(title, loc="left")
        if key in ("hs", "snapshot_accuracy"):
            ax.set_ylim(-0.02, 1.02)  # full [0, 1] range, as in every other figure (no truncated axis)
        if key == "snapshot_accuracy":  # the dip is small on a full axis, so print the values instead of zooming
            for xi, r in zip(x, rows):
                ax.annotate(f"{r[key]:.3f}", (xi, r[key]), textcoords="offset points", xytext=(0, -14), ha="center", fontsize=7)
    fig.suptitle(f"Planted-mechanism calibration ({target} compiled E3 model as ground truth)", x=0.01, y=1.04, ha="left")
    return _save(fig, f"planted_{target}")


def fig_trajectory(target: str = "T0") -> Path | None:
    """H8: every E3/E4 replacement graded against each training checkpoint (one thin line each), with the post-hoc
    negative controls (W-freq, E1, E0 replacements) behind them, above the restricted loss."""
    d = _json(RES / "controls" / f"trajectory_{target}.json")
    if not d or "replacements" not in d:
        return None
    steps = d["steps"]
    fig, axes = plt.subplots(2, 1, figsize=(6.4, 4.2), sharex=True)
    for c in d.get("negative_controls", []):  # post hoc: replacements without T0's mechanism, drawn behind
        axes[0].plot(steps, c["hs"], color=CTRL, lw=0.8, alpha=0.6)
    for r in d["replacements"]:
        axes[0].plot(steps, r["hs"], color=TRUE, lw=0.8, alpha=0.7)
    # Audit 4 positive control (post hoc): final T0 itself against its own checkpoints, black dashed. Any network that
    # resembles the end point rises the same way, which is how H8's correlation should be read.
    pc = _json(RES / "audit4" / "h8_positive_control.json")
    if pc and pc.get("steps") == steps:
        axes[0].plot(steps, pc["hs"]["final T0 (weights dump)"], color="black", lw=1.2, ls="--")
    axes[0].set_ylim(0, 1)
    nc = len(d.get("negative_controls", []))
    axes[0].set_title(f"HS vs checkpoint ↑: {len(d['replacements'])} E3/E4 replacements (blue)"  # two lines (audit 8)
                      + (f",\n{nc} W-freq/E1/E0 controls (orange, post hoc)" if nc else "")
                      + (", final T0 itself (black dashed, post hoc)" if pc else ""), loc="left", fontsize=8)
    axes[1].plot(steps, d["restricted_loss"], color=TRUE)
    axes[1].set_yscale("log")
    axes[1].set_title("Restricted loss of the checkpoint (key frequencies only; log) ↓", loc="left")
    axes[1].set_xlabel(f"training step of the target checkpoint ({len(steps)} checkpoints)")
    ctrl_rho = [c["rho"] for c in d.get("negative_controls", [])]
    fig.suptitle(f"Training trajectory ({target})\nSpearman(HS, −log restricted loss): E3/E4 min "
                 f"{d['spearman_min']:.2f}, median {d['spearman_hs_vs_neglog_restricted_loss']:.2f}"
                 + (f"; controls max {max(ctrl_rho):+.2f}" if ctrl_rho else "")
                 + (f"; final T0 itself {pc['rho_vs_neglog_restricted_loss']['final T0 (weights dump)']:.2f}" if pc else ""),
                 x=0.01, y=1.04, ha="left", fontsize=9)
    return _save(fig, f"trajectory_{target}")


def fig_length(max_round: int, target: str = "T0") -> Path | None:
    """HS against explanation length (characters, log): compiler per level and main-simulator runs."""
    runs = load_runs(max_round)
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    any_point = False
    placed = []  # label positions already used, so neighbouring labels do not overlap
    for lv in LADDER:
        L = _json(RES / "explanations" / target / lv / "length.json")
        if not L:
            continue
        col = TRUE if lv in IS_TRUE else CTRL
        c = _json(RES / "compiler" / target / f"{lv}.json")
        if c:
            ax.scatter(L["chars"], c["hs"], s=40, marker="D", facecolor="none", edgecolor=col, linewidth=1.5, zorder=3)
            any_point = True
        rs = _select(runs, target=target, level=lv)
        if rs:
            ax.scatter([L["chars"]] * len(rs), [r["hs"] for r in rs], s=40, color=col, edgecolor=SURFACE, linewidth=1.5, zorder=4)
            any_point = True
        y = c["hs"] if c else rs[0]["hs"] if rs else 0
        near = any(abs(np.log(L["chars"] / x)) < 0.3 and abs(y - yy) < 0.1 for x, yy in placed)  # a label close by
        left = lv in ("E1", "E2", "E3", "E4")  # true explanations labelled on the left, controls on the right
        ax.annotate(lv, (L["chars"], y), xytext=(-7, 5) if left else (7, -13) if near else (7, 5), textcoords="offset points",
                    fontsize=7, color=INK2, ha="right" if left else "left")
        placed.append((L["chars"], y))
    if not any_point:
        plt.close(fig)
        return None
    ax.set_xscale("log")
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("explanation length (characters, log)")
    ax.set_ylabel("HS ↑")
    h = [plt.Line2D([], [], marker="o", color=INK2, linestyle="", label=f"{MAIN_MODEL} run"),
         plt.Line2D([], [], marker="D", markerfacecolor="none", color=INK2, linestyle="", label="reference compiler"),
         plt.Line2D([], [], marker="s", color=TRUE, linestyle="", label="true explanation"),
         plt.Line2D([], [], marker="s", color=CTRL, linestyle="", label="control explanation")]
    ax.legend(handles=h, loc="lower right", fontsize=7)
    ax.set_title(f"Target {target}: score against explanation length (round {max_round})", loc="left")
    return _save(fig, f"length_{target}")


def fig_simulators(max_round: int, target: str = "T0") -> Path | None:
    """Capability ablation (H5/H6): HS per explanation for each simulator, with the reference compiler."""
    runs = load_runs(max_round)
    levels = ["E2", "E3", "E4", "W-freq"]
    models = [m for m in LOCAL_MODELS + [MAIN_MODEL] if any(_select(runs, target=target, level=lv, model=m) for lv in levels)]
    if len(models) < 2:
        return None
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    markers = ["o", "s", "^", "v"]
    counts_of = {m: [len(_select(runs, target=target, level=lv, model=m)) for lv in levels] for m in models}
    for j, m in enumerate(models):
        off = (j - (len(models) - 1) / 2) * 0.12
        for i, lv in enumerate(levels):
            vals = [r["hs"] for r in _select(runs, target=target, level=lv, model=m)]
            jit = np.linspace(-0.05, 0.05, len(vals)) if len(vals) > 1 else np.zeros(len(vals))  # audit 8: show every run
            ax.scatter(i + off + jit, vals, s=28, marker=markers[j], color=SERIES[j], alpha=0.8, edgecolor=SERIES[j],
                       linewidth=0.5, zorder=3)
    for i, lv in enumerate(levels):
        c = _json(RES / "compiler" / target / f"{lv}.json")
        if c:
            ax.scatter([i + 0.35], [c["hs"]], s=40, marker="D", facecolor="none", edgecolor=INK2, linewidth=1.5)
    ax.set_xticks(range(len(levels)), levels)
    ax.set_ylim(-0.02, 1.02)
    ax.set_ylabel("HS ↑")

    def _sim_label(m: str) -> str:
        # Distinguish full-grid models from partially completed ones (e.g. qwen3.5-9b ran E2 only before local runs stopped).
        cs = counts_of[m]
        if len(set(cs)) == 1 and cs[0] > 0:
            return f"{m} (N = {cs[0]} per condition)"
        done_lvs = [lv for lv, c in zip(levels, cs) if c > 0]
        return f"{m} (N = {max(cs)}, {', '.join(done_lvs)} only)"

    h = [plt.Line2D([], [], marker=markers[j], color=SERIES[j], linestyle="", label=_sim_label(m)) for j, m in enumerate(models)]
    h.append(plt.Line2D([], [], marker="D", markerfacecolor="none", color=INK2, linestyle="", label="reference compiler"))
    ax.legend(handles=h, loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=7)
    ax.set_title(f"Target {target}: simulator capability ablation (rounds 1–{max_round}; local runs stopped after round 1)", loc="left")
    return _save(fig, f"simulators_{target}")


KIND_COLOUR = {"target": INK2, "true": TRUE, "control": CTRL, "reference": REF}


def _wl_norms(model, F) -> np.ndarray:
    """Per-frequency norm of the neuron-to-logit map W_L = W_U·W_out, cos and sin combined (grokviz
    `wl_fourier_norms` → `frequency_norms`; Nanda et al. 2023, Fig. 3), for frequencies 1 … (p − 1)/2."""
    import torch
    from grokviz import fourier as gf
    from grokviz import metrics as gm
    with torch.no_grad():
        return gf.frequency_norms(gm.wl_fourier_norms(model, F)).numpy()


def _p_correct(logits) -> np.ndarray:
    """Probability each input's true answer (a + b) mod 113 gets, as a 113 × 113 grid (rows a, columns b); logits in
    the grader's input order a·113 + b (`grader.activations.collect`)."""
    import torch
    truth = torch.tensor([(a + b) % 113 for a in range(113) for b in range(113)])
    return torch.softmax(logits, -1).gather(1, truth[:, None]).squeeze(1).reshape(113, 113).numpy()


def _title(p: dict) -> str:
    return p["name"] + (" (ground truth)" if p["kind"] == "target" else f" — HS {p['hs']:.2f}")


def fig_examples(max_round: int, target: str = "T0", panels: list[dict] | None = None) -> Path | None:
    """Output examples: which frequencies each network actually built, against the target's (ground truth).

    One panel per network (`examples.panel_models`), bars = per-frequency norm of W_L = W_U·W_out (grokviz
    `wl_fourier_norms`, cos and sin combined; paper Fig. 3), each panel scaled to its own maximum; shaded columns
    mark the target's key frequencies. HS against the target is printed in each panel title."""
    from grokviz import fourier as gf

    from vmi.analysis.examples import panel_models
    panels = panels or panel_models(max_round, target)
    F, _ = gf.fourier_basis(113)
    key = set(json.loads((RES / "explanations" / target / "analysis.json").read_text())["key_freqs"])
    fig, axes = plt.subplots(len(panels), 1, figsize=(7.2, 1.0 * len(panels)), sharex=True)
    for ax, p in zip(axes, panels):
        norms = p["norms"] if "norms" in p else _wl_norms(p["model"], F)
        for f in key:
            ax.axvspan(f - 0.5, f + 0.5, color=GRID, zorder=0)
        ax.bar(np.arange(1, len(norms) + 1), norms / max(norms.max(), 1e-12), width=0.8, color=KIND_COLOUR[p["kind"]], zorder=2)
        ax.set_ylim(0, 1.05)
        ax.set_yticks([0, 1])
        ax.grid(axis="x", visible=False)
        ax.set_title(_title(p), loc="left", fontsize=8, pad=2)
    axes[-1].set_xlabel("frequency k (shaded: the target's key frequencies)")
    fig.supylabel("W_L Fourier norm / max", fontsize=8)
    fig.suptitle(f"Which frequencies each network built (target {target}, round {max_round}, first run per condition)",
                 x=0.01, ha="left", fontsize=10, y=1.0)
    fig.tight_layout()
    return _save(fig, f"examples_{target}")


def display_arrays(panels):
    """Keep the original selection rule and store sufficient arrays for offline figure regeneration."""
    from grokviz import fourier as gf
    from vmi.grader.activations import collect
    F, _ = gf.fourier_basis(113)
    displays = []
    for index, panel in enumerate(panels):
        a = collect(panel["model"], "cpu")
        # Pearson r is the cosine between centered vectors. Exclude constant neurons from matching.
        centered = a.mlp_post - a.mlp_post.mean(0)
        norms = centered.norm(dim=0)
        if index == 0:
            j0 = int(norms.argmax())
            reference = centered[:, j0] / norms[j0]
        r = (centered.T @ reference) / norms
        eligible = r.isfinite()
        j = int(r.abs().masked_fill(~eligible, -1).argmax())
        display = {k:v for k,v in panel.items() if k != "model"}
        displays.append(dict(display, j0=j0, j=j, r=float(r[j]) if eligible.any() else None,
                             act=a.mlp_post[:,j].reshape(113,113).numpy().copy(),
                             prob=_p_correct(a.logits), norms=_wl_norms(panel["model"], F)))
    return displays


def fig_outputs(max_round: int, target: str = "T0", panels: list[dict] | None = None) -> Path | None:
    """Outputs vs. internals over all 113×113 inputs: P(correct answer) and the neuron best matching a target neuron.

    Top row shows task probabilities, bottom shows the neuron most correlated in absolute value with
    the highest-variance target neuron. This illustrative selection differs from the HS calculation."""
    from vmi.analysis.examples import panel_models
    panels = panels or panel_models(max_round, target)
    if "prob" not in panels[0]:
        panels = display_arrays(panels)
    fig, axes = plt.subplots(2, len(panels), figsize=(1.45 * len(panels), 3.9))  # one column per network
    for col, p in zip(axes.T, panels):
        prob, act, j0, j = (p[k] for k in ("prob","act","j0","j"))
        im = col[0].imshow(prob, cmap="Blues", vmin=0, vmax=1, interpolation="nearest")
        col[1].imshow(act / max(act.max(), 1e-12), cmap="Blues", vmin=0, vmax=1, interpolation="nearest")
        head = p["name"].replace("agent, ", "agent ").replace(" (", "\n(")
        col[0].set_title(head + ("\nground truth" if p["kind"] == "target" else f"\nHS {p['hs']:.2f}"),
                         fontsize=7, pad=3, color=KIND_COLOUR[p["kind"]])
        label = "undefined" if p["r"] is None else f"{p['r']:+.2f}"
        col[1].set_xlabel(f"neuron {j0}\n(reference)" if p["kind"] == "target" else f"neuron {j}\nr = {label}",
                          fontsize=7)
        for ax in col:
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
    axes[0][0].set_ylabel("P(correct answer)\nrows a, columns b", fontsize=7)
    axes[1][0].set_ylabel("best-matching neuron\n(scaled to its max)", fontsize=7)
    fig.colorbar(im, ax=axes[0].tolist(), fraction=0.012, pad=0.01)
    fig.suptitle(f"Outputs vs. internals on all 113×113 inputs (target {target}, round {max_round}): top, the probability "
                 "of the true answer (ground truth: 1 everywhere); bottom, the neuron with the largest |r| to the target's "
                 "highest-variance neuron.\nEach agent panel is the condition's first run (seed 0); the retrain is a fixed "
                 "choice (wd1_s2), not the best or worst one",
                 x=0.01, ha="left", fontsize=8)
    return _save(fig, f"outputs_{target}")


def _box(ax, x, y, w, h, text, edge=INK2, dashed=False, size=7.5, k=1.0):
    """Rounded box with centred text in data coordinates (diagram figures); matplotlib.patches.FancyBboxPatch.
    k scales the outline width (the poster draws the same diagram k times larger)."""
    from matplotlib.patches import FancyBboxPatch
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.0", linewidth=1.3 * k,
                                edgecolor=edge, facecolor=SURFACE, linestyle=(0, (4, 3)) if dashed else "solid"))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, color=INK, linespacing=1.3)


def _arrow(ax, a, b, text="", color=INK2, dx=0.0, dy=1.2, k=1.0):
    """Arrow from point a to point b with an optional label at its midpoint; matplotlib.patches.FancyArrowPatch.
    k scales the head, line width and label size."""
    from matplotlib.patches import FancyArrowPatch
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=10 * k, linewidth=1.2 * k, color=color))
    if text:
        ax.text((a[0] + b[0]) / 2 + dx, (a[1] + b[1]) / 2 + dy, text, ha="center", fontsize=7 * k, color=INK2)


def fig_architecture() -> Path:
    """Pipeline diagram (no data): explainer → weights-blind offline agent → grader, with the agent-free compiler path."""
    from functools import partial

    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 54)
    ax.axis("off")
    box, arrow = partial(_box, ax), partial(_arrow, ax)  # the shared diagram helpers, bound to this figure's axes

    # top row: target → explainer → explanation → [sandbox: agent → weights] → grader
    box(0.5, 31, 12, 10, "Target model M\n(trained weights)")
    box(16, 31, 14, 10, "Explainer script\n(weights access:\nFourier analysis)")
    box(33.5, 31, 13, 10, "EXPLANATION.md\nE0–E4 (true)\nW-* (wrong)")
    ax.add_patch(FancyBboxPatch((50, 21.5), 29, 24, boxstyle="round,pad=0.3,rounding_size=1.2", linewidth=1.3,
                                edgecolor=CTRL, facecolor="none", linestyle=(0, (4, 3))))
    ax.text(64.5, 43.6, "offline sandbox: no network, no path to M", ha="center", fontsize=7, color=CTRL)
    box(51.5, 31, 11, 10, "LLM agent\n(Claude Code or\nbash harness)", edge=TRUE)
    box(65.5, 31, 12, 10, "build_weights.py\n↓\nweights.npz = M̂", edge=TRUE)
    box(65.5, 23, 12, 5.5, "TASK.md, forward.py,\nselftest.py", size=6.5)
    box(83, 31, 16, 10, "Grader\nKL_out on 12,769 inputs\nHS at 3 sites (CV ridge)")
    # below the sandbox: the model endpoint; bottom row: the agent-free reference compiler
    box(50, 12, 29, 6, "LLM endpoint outside the sandbox: API proxy\n(key, budget ledger) or llama-server", size=6.5)
    box(33.5, 1, 13, 8, "spec.json\n(explanation's\nparameters)", dashed=True)
    box(50, 2, 29, 6, "reference compiler (no agent): spec → weights", edge=REF)
    arrow((13, 36), (15.5, 36))
    arrow((30.5, 36), (33, 36))
    arrow((47, 36), (51, 36))
    arrow((63, 36), (65, 36))
    arrow((78, 36), (82.5, 36), "M̂")
    arrow((56.5, 18.5), (56.5, 30.5), "unix socket", dx=3.8, dy=-0.8)
    arrow((23, 30.5), (40, 9.5))
    arrow((47, 5), (49.5, 5))
    arrow((79.5, 5), (91, 30.5), color=REF)
    ax.plot([6.5, 6.5, 91, 91], [41.5, 50, 50, 44], color=INK2, linewidth=1.2)  # M goes to the grader only, around the sandbox
    ax.add_patch(FancyArrowPatch((91, 44), (91, 41.5), arrowstyle="-|>", mutation_scale=10, linewidth=1.2, color=INK2))
    ax.text(48.75, 51, "M (to the grader only)", ha="center", fontsize=7, color=INK2)
    return _save(fig, "architecture")


def anim_conditions(max_round: int, target: str = "T0", panels: list[dict] | None = None) -> Path | None:
    """Animated GIF, one frame per network (`examples.animation_models`): the target, then method, controls,
    baselines and ablations. Each frame shows the probability of the true answer on all 113×113 inputs, which
    frequencies the network built (W_L spectrum, target's outline and key frequencies for comparison), and its stored
    accuracy, HS and output KL. Written with matplotlib's PillowWriter
    (https://matplotlib.org/stable/api/_as_gen/matplotlib.animation.PillowWriter.html), 2.5 s per frame, looping.
    The same frames also go to a multipage PDF, one page per frame (matplotlib's PdfPages,
    https://matplotlib.org/stable/api/backend_pdf_api.html), which the paper plays with the LaTeX animate package's
    \\animategraphics (each page of a multipage PDF is one frame: https://ctan.org/pkg/animate)."""
    from grokviz import fourier as gf
    from matplotlib.animation import PillowWriter
    from matplotlib.backends.backend_pdf import PdfPages

    from vmi.analysis.examples import animation_models
    from vmi.grader.activations import collect
    panels = panels or animation_models(max_round, target)
    if len(panels) < 2:
        return None
    F, _ = gf.fourier_basis(113)
    key = set(json.loads((RES / "explanations" / target / "analysis.json").read_text())["key_freqs"])
    truth_norms = panels[0]["norms"] if "norms" in panels[0] else _wl_norms(panels[0]["model"], F)
    truth_norms = truth_norms / truth_norms.max()
    ks = np.arange(1, len(truth_norms) + 1)
    kls = [p["kl_out"] for p in panels if p["kl_out"] > 0]  # KL 0 (the target itself) has no place on a log axis
    kl_lim = (10.0 ** np.floor(np.log10(min(kls))), 10.0 ** np.ceil(np.log10(max(kls))))  # one range for every frame
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"conditions_{target}.gif"
    fig = plt.figure(figsize=(10.5, 3.9))
    writer = PillowWriter(fps=0.4)
    # CreationDate None leaves the timestamp out, so an unchanged figure gives an unchanged file
    with writer.saving(fig, str(path), dpi=110), PdfPages(path.with_suffix(".pdf"),
                                                          metadata={"CreationDate": None}) as pdf:
        for i, p in enumerate(panels):
            fig.clear()
            col = KIND_COLOUR[p["kind"]]
            prob = p["prob"] if "prob" in p else _p_correct(collect(p["model"], "cpu").logits)
            acc = p["accuracy"]
            gs = fig.add_gridspec(1, 3, width_ratios=[1, 2.1, 1.1], left=0.04, right=0.98, top=0.78, bottom=0.17,
                                  wspace=0.3)
            ax = fig.add_subplot(gs[0])
            ax.imshow(prob, cmap="Blues", vmin=0, vmax=1, interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            ax.set_title("P(true answer), dark = 1, white = 0\nall 113 × 113 inputs (rows a, columns b)", fontsize=8,
                         loc="left")
            ax = fig.add_subplot(gs[1])
            for f in key:
                ax.axvspan(f - 0.5, f + 0.5, color=GRID, zorder=0)
            norms = p["norms"] if "norms" in p else _wl_norms(p["model"], F)
            ax.bar(ks, norms / max(norms.max(), 1e-12), width=0.8, color=col, zorder=2)
            if norms.max() == 0:  # nothing to draw: say so instead of leaving an empty panel
                ax.text(0.5, 0.55, "W_L = W_U·W_out is all zeros: no frequency built", transform=ax.transAxes,
                        ha="center", fontsize=9, color=col, zorder=4,
                        bbox={"facecolor": SURFACE, "edgecolor": col, "boxstyle": "round,pad=0.3"})
            ax.plot(ks, truth_norms, color=INK, linewidth=0.7, drawstyle="steps-mid", zorder=3)
            ax.set_ylim(0, 1.05)
            ax.set_xlim(0.5, len(ks) + 0.5)
            ax.grid(axis="x", visible=False)
            ax.set_xlabel("frequency k (grey bands: the target's key frequencies; black line: the target's spectrum)",
                          fontsize=7.5)
            ax.set_title("Which frequencies it built: W_L Fourier norm / max", fontsize=8, loc="left")
            right = gs[2].subgridspec(2, 1, height_ratios=[2, 1], hspace=1.0)  # 0–1 scores above, KL on its own axis
            ax = fig.add_subplot(right[0])
            ax.barh([1, 0], [acc, p["hs"]], color=col, height=0.55)
            for y, v in ((1, acc), (0, p["hs"])):
                ax.text(min(v, 0.97) + 0.02 if v < 0.8 else v - 0.02, y, f"{v:.6f}" if y == 1 else f"{v:.3f}", va="center",
                        ha="left" if v < 0.8 else "right", fontsize=8.5, color=INK if v < 0.8 else SURFACE)
            ax.set_yticks([1, 0], ["task accuracy", "HS vs target"], fontsize=8)
            ax.set_xlim(0, 1)
            ax.grid(axis="y", visible=False)
            ax.set_title("Scores vs target", fontsize=8, loc="left")
            ax = fig.add_subplot(right[1])  # a dot, not a bar: bar lengths on a log axis would mislead
            ax.set_xscale("log")
            ax.set_xlim(*kl_lim)
            ax.set_ylim(-1, 1.4)
            ax.set_yticks([])
            ax.grid(axis="y", visible=False)
            kl = p["kl_out"]
            if kl > 0:
                ax.plot([kl], [0], "o", color=col, markersize=7)
                ax.annotate(f"{kl:.2e}" if kl < 1e-3 else f"{kl:.3f}", (kl, 0), xytext=(0, 6),
                            textcoords="offset points", ha="center", va="bottom", fontsize=8)
            else:
                ax.text(0.5, 0.35, "0 (identical outputs)", transform=ax.transAxes, ha="center", va="center", fontsize=8)
            ax.tick_params(axis="x", labelsize=7)
            ax.set_xlabel("output KL vs target, nats (log; left = closer)", fontsize=7.5)
            fig.text(0.04, 0.93, f"{i + 1}/{len(panels)}  {p['name']}", fontsize=13, fontweight="bold", color=col)
            fig.text(0.04, 0.865, f"{p['role']}  ·  target {target}, round {max_round}; agent networks: the "
                     "condition's first run (seed 0), a fixed rule", fontsize=8.5, color=INK2)
            fig.text(0.04, 0.03, "HS: hidden-state similarity to the target (held-out linear prediction both ways, "
                     "0–1). Output KL: divergence of output probabilities from the target (0 = identical).",
                     fontsize=7.5, color=INK2)
            writer.grab_frame()  # one GIF frame
            pdf.savefig(fig)  # the same frame as one PDF page
    plt.close(fig)
    return path


def _write(fig, x: float, y: float, text: str, size: float, width: int | None = None, lead: float = 1.3,
           gap: float = 0.45, **kw) -> float:
    """Text with its top-left corner at figure fraction (x, y), each paragraph ("\\n") wrapped at `width` characters
    (textwrap); returns the y just below it. Heights are counted in points (a line takes size × lead pt and the block
    ends with gap × size pt), so the spacing follows the font size on any figure size (summary card and poster)."""
    import textwrap
    lines = [ln for part in text.split("\n") for ln in (textwrap.wrap(part, width) if width else [part])]
    fig.text(x, y, "\n".join(lines), fontsize=size, va="top", linespacing=lead, **kw)
    return y - (len(lines) * lead + gap) * size / (72 * fig.get_figheight())


def _checklist(fig, x: float, y: float, items: list[dict], size: float, width: int, indent: float,
               evidence: bool = False) -> float:
    """✓/✗ list of highlight rows (`predictions.highlight_rows`) from figure fraction (x, y) down: the title, and with
    evidence=True the numbers behind it in grey; returns the y below the list."""
    for it in items:
        fig.text(x, y, "✓" if it["ok"] else "✗", fontsize=size * 1.22, fontweight="bold", va="top",
                 color=REF if it["ok"] else CTRL)
        y = _write(fig, x + indent, y, it["title"], size, width, gap=0.2 if evidence else 0.45,
                   fontweight="bold" if evidence else "normal")
        if evidence:
            y = _write(fig, x + indent, y, it["evidence"], size * 0.85, int(width / 0.85), color=INK2, gap=0.6)
    return y


def _flow(ax, model: str, k: float = 1.0) -> None:
    """The method top to bottom in an axes with coordinates 0–100: target → explanation → agent → rebuilt network →
    grade, with M passed to the grader only (summary card at k = 1, poster at its scale k)."""
    from vmi.config import P
    ax.set_xlim(0, 100)
    ax.set_ylim(-3, 103)  # room for the boxes' rounded padding at the top and bottom
    ax.axis("off")
    steps = [("Target network M\nmodular addition (a + b) mod " + f"{P}\none layer, trained with AdamW", INK2),
             ("Explanation of M\ntrue: E0–E4 (more detail)\nwrong: W-freq, W-alg, W-role, W-scramble", INK2),
             (f"AI agent ({model})\noffline sandbox, no path to M\nwrites build_weights.py, no training", TRUE),
             ("Rebuilt network M̂\n(weights.npz, same architecture)", TRUE),
             (f"Grade M̂ against M on all {P * P:,} inputs\nKL: output divergence (0 = identical) ↓\n"
              "HS: hidden-state similarity, held-out\nlinear prediction both ways (0–1) ↑", INK2)]
    h, gap = 14.0, 6.0
    for i, (text, edge) in enumerate(steps):
        y = 100 - (i + 1) * h - i * gap
        _box(ax, 6, y, 78, h, text, edge=edge, size=9 * k, k=k)
        if i:
            _arrow(ax, (45, y + h + gap - 0.5), (45, y + h + 0.6), k=k)
    ax.plot([86, 96, 96, 86], [100 - h / 2, 100 - h / 2, h / 2 + 1, h / 2 + 1], color=INK2, linewidth=1.2 * k)
    _arrow(ax, (90, h / 2 + 1), (85, h / 2 + 1), k=k)
    ax.text(91, 50, "M goes to the grader only", rotation=90, ha="center", va="center", fontsize=8 * k, color=INK2)


def _hs_dots(ax, c: dict, target: str, k: float = 1.0, title: bool = True) -> None:
    """HS of every main-simulator run per explanation (dots), means as short bars, no-agent references as dashed lines
    and the E1 → E2 jump annotated; `c` is `summary_card_content`. Sizes scale with k (marker areas with k²)."""
    names = [lv["level"] for lv in c["levels"]]
    for i, lv in enumerate(c["levels"]):
        col = TRUE if lv["true"] else CTRL
        ax.scatter(np.full(len(lv["hs"]), i) + np.linspace(-0.15, 0.15, len(lv["hs"])), lv["hs"], s=26 * k * k,
                   color=col, alpha=0.85, edgecolor=col, linewidth=0.5 * k, zorder=3)
        ax.plot([i - 0.3, i + 0.3], [lv["mean"]] * 2, color=col, linewidth=2.5 * k, zorder=4)
    ax.set_ylim(-0.02, 1.02)
    _reference_lines(ax, target, "hs", len(names) - 0.5, fontsize=7 * k, k=k)
    ax.set_xticks(range(len(names)), names, rotation=35)
    ax.set_ylabel("HS ↑ (1 = insides predictable from each other)")
    if title:  # the poster names the panel in its section heading instead
        ax.set_title(f"HS per explanation, target {target}", loc="left", fontsize=11 * k)
    e1, e2 = c["jump"]
    if e1 is not None and e2 is not None:
        i1, i2 = names.index("E1"), names.index("E2")
        ax.annotate("", (i2 - 0.1, e2 - 0.03), (i1 + 0.1, e1 + 0.03),
                    arrowprops={"arrowstyle": "-|>", "color": INK, "linewidth": 1.2 * k})  # head size follows font.size
        ax.text(i2 + 0.25, (e1 + e2) / 2, f"E2 adds frequencies\nand target loss\nHS {e1:.2f} → {e2:.2f}",
                fontsize=8.5 * k, color=INK, va="center")
    leg = [plt.Line2D([], [], marker="o", color=TRUE, linestyle="", label="true explanation"),
           plt.Line2D([], [], marker="o", color=CTRL, linestyle="", label="no / wrong explanation"),
           plt.Line2D([], [], color=REF, linestyle=(0, (4, 3)), linewidth=k, label="no-agent networks (mean)")]
    ax.legend(handles=leg, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3, fontsize=7.2 * k,
              handletextpad=0.3, columnspacing=0.6)


def summary_card_content(max_round: int, target: str = "T0") -> dict:
    """Everything the summary card states, read from results/: HS of every main-simulator run per explanation, the
    E1 → E2 jump, runs per condition, and the ✅/❌ titles of the README highlights table (`predictions.highlight_rows`)."""
    from vmi.analysis import predictions  # imported here: predictions pulls in more of the analysis package
    runs = load_runs(max_round)  # preregistration §4: retain failed runs as zero models
    levels = []
    for lv in LADDER:
        vals = [r["hs"] for r in _select(runs, target=target, level=lv)]
        if vals:
            levels.append({"level": lv, "true": lv in IS_TRUE, "hs": vals, "mean": float(np.mean(vals))})
    mean = {lv["level"]: lv["mean"] for lv in levels}
    return {"round": max_round, "target": target, "model": MAIN_MODEL, "levels": levels,
            "n_per_condition": min(len(lv["hs"]) for lv in levels),
            "jump": (mean.get("E1"), mean.get("E2")),
            "highlights": [{"ok": h["ok"], "title": h["title"]} for h in predictions.highlight_rows(max_round, target)]}


def fig_summary_card(max_round: int, target: str = "T0") -> Path:
    """The whole study in one 16:9 image for a post on X (2400×1350 px): the method as a small flow diagram, HS per
    explanation with the no-agent references, and the README's ✅/❌ highlights. Every number comes from
    `summary_card_content` (results/); the layout is fixed, so the saved size is exact (no tight bounding box)."""
    from vmi.publish import GITHUB  # the repository's URL, defined once for the Hugging Face card
    c = summary_card_content(max_round, target)
    fig = plt.figure(figsize=(12, 6.75))
    fig.text(0.02, 0.945, "Grading mechanistic-interpretability explanations by simulation", fontsize=19,
             fontweight="bold", va="center")
    fig.text(0.02, 0.89, "Give an AI agent only an explanation of a network. Can it rebuild the network's weights? "
             "Grade the rebuild's outputs (KL) and its insides (HS).", fontsize=11.5, color=INK2, va="center")
    _flow(fig.add_axes([0.015, 0.1, 0.30, 0.74]), c["model"])  # left: the method, top to bottom
    _hs_dots(fig.add_axes([0.375, 0.21, 0.29, 0.6]), c, target)  # middle: HS of every run per explanation
    y = 0.855  # right: the README's highlights, what works first
    for ok, head in ((True, "What works"), (False, "What doesn't")):
        y = _write(fig, 0.695, y, head, 11.5, fontweight="bold", gap=0.35)
        y = _checklist(fig, 0.695, y, [h for h in c["highlights"] if h["ok"] == ok], 8.5, 50, indent=0.0177) - 0.012
    fig.text(0.02, 0.045, f"Simulator {c['model']} in Claude Code · Round {c['round']} (N = {c['n_per_condition']}/cond) "
             f"+ Dec 2026 matched study (240 sessions) · {target} = main target · read from results/", fontsize=8,
             color=INK2)
    fig.text(0.02, 0.018, GITHUB.removeprefix("https://"), fontsize=8, color=INK2)
    return _save(fig, "summary_card", tight=False)


POSTER_CM = (140, 90)  # NeurIPS 2026 main-conference printed poster, landscape: https://neurips.cc/Conferences/2026/PosterInstructions
ABLATIONS = (("self-test removed", "noselftest"), ("explanation as maths", "fmt-math"), ("explanation as code", "fmt-code"),
             ("effort low", "effort-low"), ("effort high", "effort-high"))  # E3 variants, as in `tables.ablations_table`


def poster_content(max_round: int, target: str = "T0") -> dict:
    """What the poster states beyond the summary card, read from results/: one row per condition with its N and mean task
    accuracy, output KL and HS. Rows use the README tables' selections: `tables.scoreboard` (the main simulator's runs,
    registered failure grades included), `tables.baselines_table` (no-agent networks) and `tables.ablations_table`
    (failed runs left out; the local simulators' runs are pooled into one row)."""
    from vmi.analysis import predictions
    runs = load_runs(max_round)
    done = [r for r in runs if not r.get("failed")]

    def row(name: str, group: str, rs: list[dict]) -> dict:
        return {"name": name, "group": group, "n": len(rs), **{k: float(np.mean([r[k] for r in rs]))
                                                               for k in ("accuracy", "kl_out", "hs")}}
    rows = [row(lv, "method" if lv in IS_TRUE else "control", _select(runs, target=target, level=lv))
            for lv in ("E1", "E2", "E3", "E4", "E0", "W-freq", "W-alg", "W-role", "W-scramble")
            if _select(runs, target=target, level=lv)]
    rows += [row(name, "baseline", rs) for name, rs in _references(target).items()]
    rows += [row(name, "ablation", rs) for name, v in ABLATIONS
             if (rs := _select(done, target=target, level="E3", variant=v))]
    local = {m: [r for lv in ("E2", "E3", "E4", "W-freq") for r in _select(done, target=target, level=lv, model=m)]
             for m in LOCAL_MODELS}
    if any(local.values()):
        rows.append(row(f"local: {', '.join(m for m, rs in local.items() if rs)}; E2–E4, W-freq", "ablation",
                        [r for rs in local.values() for r in rs]))
    return {"card": summary_card_content(max_round, target), "rows": rows,
            "highlights": predictions.highlight_rows(max_round, target)}


def _score_table(ax, rows: list[dict], k: float) -> None:
    """Eval scores drawn as a table, rows grouped by role and coloured by the figure rule (blue true explanation, orange
    control, green no agent, grey ablation): name, N, task accuracy, output KL and HS as a number and a 0–1 bar."""
    from vmi.analysis.tables import _f  # the README tables' number format
    groups = (("method", "Method: true explanations (agent)"), ("control", "Controls: no or wrong explanation (agent)"),
              ("baseline", "Baselines: no agent, no explanation"), ("ablation", "Ablations (agent; E3 unless named)"))
    colour = {"method": TRUE, "control": CTRL, "baseline": REF, "ablation": INK2}
    lines = [("head", None)] + [x for g, title in groups for x in [("group", title)] + [("row", r) for r in rows
                                                                                        if r["group"] == g]]
    ax.set_xlim(0, 1)
    ax.set_ylim(len(lines), 0)  # one unit per line, first line at the top
    ax.axis("off")
    cols = (0.0, 0.57, 0.615, 0.745, 0.855)  # left edges: name, N, accuracy, output KL, HS
    for i, (kind, x) in enumerate(lines):
        y = i + 0.5
        if kind == "head":
            for cx, t in zip(cols, ("condition", "N", "accuracy", "KL ↓", "HS ↑")):
                ax.text(cx, y, t, fontsize=8 * k, fontweight="bold", va="center")
            ax.axhline(i + 1, color=INK2, linewidth=0.8 * k)
        elif kind == "group":
            ax.text(0, y + 0.1, x, fontsize=7.5 * k, fontweight="bold", color=INK2, va="center")
        else:
            col = colour[x["group"]]
            name_fs = (7.4 if len(x["name"]) > 42 else 8.0) * k
            ax.text(0.015, y, x["name"], fontsize=name_fs, color=col, va="center")
            accuracy = "<1.000" if .9995 <= x["accuracy"] < 1 else f"{x['accuracy']:.3f}"
            for cx, t in zip(cols[1:], (str(x["n"]), accuracy, _f(x["kl_out"]), f"{x['hs']:.2f}")):
                ax.text(cx, y, t, fontsize=8 * k, va="center")
            ax.barh(y, 0.085, left=0.915, height=0.5, color=GRID)  # the 0–1 range
            ax.barh(y, 0.085 * x["hs"], left=0.915, height=0.5, color=col)


def fig_poster(max_round: int, target: str = "T0") -> Path:
    """The whole study as a NeurIPS 2026 main-conference poster: 140 × 90 cm landscape (`POSTER_CM`), drawn at its
    printed size. Writes reports/figures/poster.pdf (vector, for printing) and poster.png (60 dpi, for the README).

    Layout follows the usual conference poster: title banner with authors and a QR code to the repository, the main
    finding in one sentence, then columns read left to right (question and method → main result → scores → findings),
    with the concrete outputs as a strip. Font sizes follow poster guides (title ≥ 72 pt, body 24–32 pt, readable from
    about 2 m: https://urc.ucdavis.edu/sites/g/files/dgvnsk3561/files/inline-files/General%20Poster%20Design%20Principles%20-%20Handout.pdf,
    https://knightadrc.wustl.edu/professionals-clinicians/poster-printing/fonts-posters/); every chart is the summary
    card's or the README's, drawn k times larger. Every number comes from `poster_content` (results/)."""
    import segno  # QR code matrix (https://segno.readthedocs.io/)
    from matplotlib.patches import FancyBboxPatch, Rectangle

    from vmi.config import P
    from vmi.grader.activations import SITES
    from vmi.grader.metrics import N_FOLDS
    from vmi.publish import GITHUB, HF_REPO
    W, H = POSTER_CM
    k = 3.0  # poster scale: the summary card's 9 pt text becomes 27 pt
    c = poster_content(max_round, target)
    card, rows = c["card"], {r["name"]: r for r in c["rows"]}
    owner, repo = GITHUB.rstrip("/").split("/")[-2:]
    site = f"{owner.lower()}.github.io/{repo}"
    rc = {"font.size": 9 * k, "axes.titlesize": 10 * k, "axes.linewidth": 0.8 * k, "grid.linewidth": 0.8 * k,
          "lines.linewidth": 2 * k, "lines.markersize": 6 * k, "xtick.major.width": 0.8 * k, "ytick.major.width": 0.8 * k,
          "xtick.major.size": 3.5 * k, "ytick.major.size": 3.5 * k, "legend.fontsize": 7 * k, "pdf.fonttype": 42}
    with plt.rc_context(rc):  # saving inside the context too: tick labels are made at draw time from rcParams
        fig = plt.figure(figsize=(W / 2.54, H / 2.54))

        def at(x, y, w, h):  # a rectangle in cm from the poster's top-left corner → add_axes fractions
            return [x / W, 1 - (y + h) / H, w / W, h / H]

        def head(x, y, text):  # a section heading at (x, y) cm; returns the figure-fraction y below it
            return _write(fig, x / W, 1 - y / H, text, 15 * k, fontweight="bold", gap=0.35)

        def body(x, y_frac, text, width=60, size=9.5 * k, **kw):
            return _write(fig, x / W, y_frac, text, size, width, **kw)

        cm = lambda y_frac: (1 - y_frac) * H  # noqa: E731  figure-fraction y → cm from the top

        # banner: title, authors, QR code to the repository (zorder −1: figure patches draw after axes at equal zorder)
        fig.patches.append(Rectangle((0, 1 - 13 / H), 1, 13 / H, transform=fig.transFigure, color=GRID, zorder=-1))
        fig.text(2 / W, 1 - 1.5 / H, "Grading mechanistic explanations by weights-blind simulation", fontsize=27 * k,
                 fontweight="bold", va="top")
        fig.text(2 / W, 1 - 5.5 / H, "A preregistered test on the modular-addition transformer", fontsize=15 * k,
                 color=INK2, va="top")
        fig.text(2 / W, 1 - 8.2 / H, "Libor “Burny” Burian (Hypercurious Lab)  ·  Victor Levoso", fontsize=12 * k, va="top")
        fig.text(2 / W, 1 - 10.4 / H, "Developed in a mechanistic interpretability hackathon on automatically evaluating "
                 "explanations (mechinterp.com)", fontsize=8.5 * k, color=INK2, va="top")
        qr = np.array(list(segno.make(GITHUB, error="m").matrix_iter(scale=1, border=4)), float)  # ISO 4-module quiet zone
        ax = fig.add_axes(at(127.5, 0.6, 10, 10))
        ax.imshow(qr, cmap="gray_r", interpolation="nearest")
        ax.axis("off")
        fig.text(132.5 / W, 1 - 10.9 / H, "code · paper · data", fontsize=7 * k, ha="center", va="top", color=INK2)

        # main finding, one sentence with its numbers
        e1, e2 = card["jump"]
        wf, e3, wa = rows["W-freq"], rows["E3"], rows["W-alg"]
        ps = _json(RES / "paired" / "summary.json")
        paired_line = ""
        if ps and ps.get("closure") == "complete":
            pt = ps["targets"]
            paired_line = (f" In the Dec 2026 length-matched study (240 paired sessions), Pizza beat Clock on HS "
                           f"(T0 {pt['T0']['delta']:+.3f}, T1 {pt['T1']['delta']:+.3f}, T2 {pt['T2']['delta']:+.3f}) "
                           f"while Clock gave lower output KL.")
        fig.patches.append(FancyBboxPatch((2 / W, 1 - 18.4 / H), 136 / W, 4.4 / H, boxstyle="round,pad=0.004",
                                          transform=fig.transFigure, facecolor=SURFACE, edgecolor=TRUE, linewidth=1.5 * k))
        _write(fig, 3 / W, 1 - 14.5 / H,
               f"E2 added frequencies and target loss: mean HS rose {e1:.2f} → {e2:.2f}. Wrong-frequency builds reached "
               f"accuracy {wf['accuracy']:.6f} and KL {wf['kl_out']:.3f} with low HS ({wf['hs']:.2f})." + paired_line,
               11.2 * k, 185, lead=1.22)

        top, col_w, xs = 20.2, 32.9, (2, 36.4, 70.8, 105.2)  # columns: left edges in cm, width 32.9 cm, gaps 1.5 cm
        # column 1: question, method, scores
        y = head(xs[0], top, "1  Question")
        for t in ("AI agents now write explanations of how networks work. Checking them by hand does not scale.",
                  "Idea: give only the explanation to a second agent and ask it to rebuild the network, without the "
                  "original weights or the web. Grade the rebuild against the original.",
                  "Right answers can come from many mechanisms, so we also compare the insides: the hidden states.",
                  "Bills et al. (2023) score explanations of single neurons by simulating their activations; here the "
                  "agent rebuilds the whole network."):
            y = body(xs[0], y, "•  " + t, width=58, gap=0.3)
        y = head(xs[0], cm(y) + 0.5, "2  Method")
        _flow(fig.add_axes(at(xs[0], cm(y), col_w, 33)), card["model"], k=2.7)
        y = head(xs[0], cm(y) + 33.6, "3  Scores")
        y = body(xs[0], y, f"Output KL: KL(M ‖ M̂) between the output probabilities, averaged over all {P * P:,} "
                 "inputs (nats; 0 = identical).", width=58, gap=0.3)
        body(xs[0], y, f"HS: held-out R² of ridge maps between the two networks' hidden states, both directions "
             f"(harmonic mean), {N_FOLDS}-fold cross-validation, averaged over {len(SITES)} sites "
             f"({', '.join(SITES)}); 0–1, higher = more similar insides.", width=58)

        # column 2: the main result and the KL-vs-HS picture
        y = head(xs[1], top, "4  HS per explanation")
        ax = fig.add_axes(at(xs[1] + 3, cm(y) + 0.6, col_w - 3, 13.5))
        _hs_dots(ax, card, target, k=2.4, title=False)
        ax.set_ylabel("HS ↑ (0–1)")
        ax.get_legend().set_bbox_to_anchor((0.5, -0.33))  # below the rotated tick labels at this scale
        y = head(xs[1], 44, "5  Low output KL vs. low HS")
        ax = fig.add_axes(at(xs[1] + 3, cm(y) + 0.6, col_w - 3, 10.5))
        handles = _kl_hs_scatter(ax, load_runs(max_round), target, k=2.4)
        ax.set_xlabel("output KL(M ‖ M̂), nats, log  (← closer outputs)")
        ax.set_ylabel("HS ↑")
        # column 3: the eval-score table, then the KL-vs-HS legend under it
        y = head(xs[2], top, f"6  Eval scores on {target} (means)")
        _score_table(fig.add_axes(at(xs[2], cm(y), col_w, 27.5)), c["rows"], k=2.5)
        fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(xs[2] / W, 1 - 51.6 / H), fontsize=5.6 * k,
                   ncol=2, handletextpad=0.2, columnspacing=0.8, labelspacing=0.3, title="Markers in 5",
                   title_fontsize=5.6 * k, alignment="left")
        # columns 2–3, bottom: the archived output examples (`fig_outputs`, recorded in results/saved_report_inputs.json)
        y = head(xs[1], 62.4, "7  Concrete outputs next to the ground truth")
        img = plt.imread(OUT / f"outputs_{target}.png")
        ax = fig.add_axes(at(xs[1], cm(y), 2 * col_w + 1.5, 86.6 - cm(y)))
        ax.imshow(img, interpolation="lanczos")
        ax.axis("off")

        # column 4: findings, limitations, takeaway
        y = head(xs[3], top, "8  What works")
        y = _checklist(fig, xs[3] / W, y, [h for h in c["highlights"] if h["ok"]], 7.3 * k, 66, 1.3 / W, evidence=True)
        y = head(xs[3], cm(y) + 0.15, "9  What doesn't")
        y = _checklist(fig, xs[3] / W, y, [h for h in c["highlights"] if not h["ok"]], 7.3 * k, 66, 1.3 / W,
                       evidence=True)
        y = head(xs[3], cm(y) + 0.15, "10  Limitations")
        aa = _json(RES / "paired" / "antisymmetry_audit.json")
        pos_note = (f"Agents tune constants against task accuracy; in Dec Clock, "
                    f"{aa['summary']['clock_pos_broken']}/{aa['summary']['n_clock']} builds used positional routing."
                    if aa else "Agents tune constants against task accuracy, so a score reflects explanation plus repairs.")
        for t in (f"Historical N = {card['n_per_condition']}/cond (round 3 postponed); Dec matched study N = 40 pairs/target.",
                  "One task: one-layer modular-addition transformers.",
                  pos_note,
                  "HS covaries with frequency overlap and symmetry. The historical KL trend failed."):
            y = body(xs[3], y, "•  " + t, width=74, size=7.4 * k, gap=0.18)
        y = head(xs[3], cm(y) + 0.15, "Takeaway")
        body(xs[3], y, "Grade the particular claim an explanation makes: a frequency claim, a claim about single neurons "
             "and a claim about a causal computation need different evidence.", width=64, size=8.0 * k,
             fontweight="bold")

        fig.text(2 / W, 1 - 88.8 / H, f"{GITHUB.removeprefix('https://')}  ·  explorer: {site}  ·  "
                 f"huggingface.co/{HF_REPO}  ·  round {card['round']}; every number read from results/ by "
                 "figures.fig_poster", fontsize=6.5 * k, color=INK2, va="bottom")
        OUT.mkdir(parents=True, exist_ok=True)
        fig.savefig(OUT / "poster.pdf", metadata={"CreationDate": None})  # no timestamp: unchanged poster, unchanged file
        fig.savefig(OUT / "poster.png", dpi=60)
    plt.close(fig)
    return OUT / "poster.png"


def make_all(max_round: int, *, saved_only: bool = False) -> list[Path]:
    """Every figure whose inputs exist (missing inputs are skipped, never faked)."""
    figs = [fig_architecture(), fig_ladder(max_round), fig_kl_vs_hs(max_round), fig_planted(), fig_trajectory(),
            fig_length(max_round), fig_simulators(max_round), fig_summary_card(max_round)]
    if not saved_only:  # under saved_only the two example figures are archived displays of seed-zero network outputs
        from vmi.analysis.examples import panel_models
        panels = panel_models(max_round)  # load the example networks once for both example figures
        figs += [fig_examples(max_round, panels=panels), fig_outputs(max_round, panels=panels), anim_conditions(max_round)]
    figs.append(fig_poster(max_round))  # last: it embeds the output examples (drawn above, or archived)
    return [p for p in figs if p]
