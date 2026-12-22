"""Independent antisymmetry, prompt-symmetry, and compiler-identity audit across paired builds, targets, and controls.

Local explanation: computes the exact (a, b) <-> (b, a) antisymmetric variance fraction f_antisym at resid_mid,
mlp_post, and resid_post, plus positional symmetry breaking ||W_pos[0] - W_pos[1]||_2 and attention position
asymmetry, for the three trained target networks (T0, T1, T2), all 237 valid December paired agent builds, and all
six paired deterministic compiler controls. Compares measured soundness R^2(M -> M_hat) against the mathematical
upper bound 1 - f_antisym(M_hat) that holds when the target M is permutation-symmetric in (a, b). Also verifies
forward-pass equivalence between sandbox_template/forward.py and GrokTransformer on the targets, checks bitwise
pre-readout weight identity (W_E..b_in) and readout norm blow-up (||W_out||_F, ||W_U||_F) between paired Clock and
Pizza compiler controls, and records live-neuron bias statistics for the historical T0 E3 compiler build.
Global context: standalone reproducible evidence script for reports/reviews/independent-audit-2026-12-22.md and
reports/reviews/deep-independent-audit-2026-12-22.md; writes results/paired/antisymmetry_audit.json so every reported
number is script-generated from archived weights and scores.
Sources: orthogonality of symmetric and antisymmetric functions on Z_p x Z_p; Nanda et al. (2023) architecture
(https://arxiv.org/abs/2301.05217); Zhong et al. (2023) Clock/Pizza diagnostics (https://arxiv.org/abs/2306.17844);
sandbox_template/forward.py; src/vmi/reference/compile.py.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from vmi import config, targets, weights
from vmi.grader.activations import collect

REPO = config.REPO_ROOT
P = config.P
A = np.repeat(np.arange(P), P)
B = np.tile(np.arange(P), P)
TOKENS = np.stack([A, B, np.full(P * P, P)], axis=1)
SWAP_IDX = B * P + A  # index of (b, a) for each ordered pair (a, b)
SITES = ("resid_mid", "mlp_post", "resid_post")
TARGET_NAMES = ("T0", "T1", "T2")
PRE_READOUT_KEYS = ("W_E", "W_pos", "W_Q", "W_K", "W_V", "W_O", "W_in", "b_in")


def _antisym_fraction_torch(x: torch.Tensor, swap_idx: torch.Tensor) -> float:
    """Fraction of centered activation variance lying in the (a, b) <-> (b, a) antisymmetric subspace (GPU/CPU)."""
    xc = x - x.mean(dim=0, keepdim=True)
    tot = float((xc * xc).sum().item())
    if tot == 0.0:
        return 0.0
    xa = 0.5 * (xc - xc[swap_idx])
    return float((xa * xa).sum().item()) / tot


@torch.no_grad()
def _forward_sites_and_attn_torch(w: dict[str, np.ndarray], dev: str) -> tuple[dict[str, torch.Tensor], float]:
    """Float64 PyTorch forward pass at '=' on GPU/CPU returning the three graded sites and mean |pat(pos 0) - pat(pos 1)|."""
    m = weights.to_model(w, dev).double().eval()
    acts = collect(m, dev)
    pat_asym = float((acts.pattern[:, :, 0] - acts.pattern[:, :, 1]).abs().mean().item())
    return {"resid_mid": acts.resid_mid, "mlp_post": acts.mlp_post, "resid_post": acts.resid_post}, pat_asym


def _load_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as f:
        return {k: f[k].astype(np.float64) for k in f.files}


def _find_paired_weights(settings: config.Settings, run_id: str) -> Path:
    """Locate archived paired weights.npz in logs/paired-hub or VMI_RUNS_DIR."""
    candidates = [
        REPO / "logs" / "paired-hub" / "paired" / "replacements" / run_id / f"{run_id}-a1" / "work_out" / "weights.npz",
        settings.runs_dir / "paired" / run_id / f"{run_id}-a1" / "work_out" / "weights.npz",
    ]
    for p in candidates:
        if p.is_file():
            return p
    raise FileNotFoundError(f"Missing paired weights.npz for {run_id}; checked {candidates}")


def _embed_harmonic_ratio(w: dict[str, np.ndarray], freqs: list[int]) -> float:
    """Ratio of W_E Fourier energy at 2*k (mod 113) not in key_freqs to energy at key_freqs."""
    we = w["W_E"][:, :P]
    t = np.arange(P, dtype=np.float64)
    key_set = set(freqs)
    harmonics = {min((2 * k) % P, P - (2 * k) % P) for k in freqs} - key_set - {0}

    def energy(ks: set[int]) -> float:
        total = 0.0
        for k in ks:
            ang = 2.0 * np.pi * k * t / P
            c, s = np.cos(ang), np.sin(ang)
            total += float(np.sum((we @ c) ** 2) + np.sum((we @ s) ** 2))
        return total

    ek = energy(key_set)
    return energy(harmonics) / ek if ek > 0 else 0.0


def run_audit() -> dict:
    """Compute target, compiler, and 237-session paired antisymmetry statistics and forward-pass equivalence."""
    settings = config.load()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    swap_t = torch.as_tensor(SWAP_IDX, dtype=torch.long, device=dev)

    # Import sandbox_template/forward.py directly for independent forward-pass verification
    sys.path.insert(0, str(REPO / "sandbox_template"))
    import forward as sandbox_forward  # noqa: PLC0415

    # 1. Trained targets: exact antisymmetry, effective pre-activation harmonics, & forward.py vs GrokTransformer equivalence
    target_rows: dict[str, dict] = {}
    key_freqs: dict[str, list[int]] = {}
    for t in TARGET_NAMES:
        an = json.loads((REPO / "results" / "explanations" / t / "analysis.json").read_text(encoding="utf-8"))
        key_freqs[t] = an["key_freqs"]
        m = targets.load_model(settings, t).double().to(dev)
        acts_torch = collect(m, dev)
        arr = weights.from_model(m)
        # Verify forward.py vs GrokTransformer on all 12,769 inputs (numpy float64)
        acts_ref = sandbox_forward.forward(arr, TOKENS)
        max_diffs = {
            "resid_mid": float(np.max(np.abs(acts_torch.resid_mid.cpu().numpy() - acts_ref["resid_mid"][:, -1]))),
            "mlp_post": float(np.max(np.abs(acts_torch.mlp_post.cpu().numpy() - acts_ref["mlp_post"][:, -1]))),
            "resid_post": float(np.max(np.abs(acts_torch.resid_post.cpu().numpy() - acts_ref["resid_post"][:, -1]))),
            "logits": float(np.max(np.abs(acts_torch.logits.cpu().numpy() - acts_ref["logits"][:, -1, :P]))),
        }
        sites_t = {"resid_mid": acts_torch.resid_mid, "mlp_post": acts_torch.mlp_post, "resid_post": acts_torch.resid_post}
        pat_asym = float((acts_torch.pattern[:, :, 0] - acts_torch.pattern[:, :, 1]).abs().mean().item())
        wpos_d01 = float(np.linalg.norm(arr["W_pos"][0] - arr["W_pos"][1]))
        wpos_mean_norm = float(0.5 * (np.linalg.norm(arr["W_pos"][0]) + np.linalg.norm(arr["W_pos"][1])))
        key_set = set(key_freqs[t])
        live_neurons = [n for n in an["neurons"] if n.get("freq") in key_set and n.get("pre_fit_fve", 0.0) >= 0.85]
        # Distance of diff_phase from 0/180 deg (purely even cosine cos(w(a-b)) has 0 deg deviation from {0, 180})
        diff_even_err = [min(n["diff_phase"] % 180.0, 180.0 - (n["diff_phase"] % 180.0)) for n in live_neurons]
        target_rows[t] = {
            "key_freqs": key_freqs[t],
            "wpos_01_l2": wpos_d01,
            "wpos_01_rel": wpos_d01 / wpos_mean_norm if wpos_mean_norm > 0 else 0.0,
            "pat_pos_asym": pat_asym,
            "antisym": {s: _antisym_fraction_torch(sites_t[s], swap_t) for s in SITES},
            "raw_b_in_abs_median": float(np.median(np.abs(arr["b_in"]))),
            "raw_b_in_abs_max": float(np.max(np.abs(arr["b_in"]))),
            "live_key_neurons": {
                "n": len(live_neurons),
                "median_abs_effective_bias": float(np.median([abs(n["bias"]) for n in live_neurons])) if live_neurons else 0.0,
                "median_sum_amp": float(np.median([n["sum_amp"] for n in live_neurons])) if live_neurons else 0.0,
                "median_diff_amp": float(np.median([n["diff_amp"] for n in live_neurons])) if live_neurons else 0.0,
                "median_diff_phase_err_from_even_deg": float(np.median(diff_even_err)) if diff_even_err else 0.0,
            },
            "forward_py_max_abs_diff": max_diffs,
        }

    # 2. Paired deterministic compiler controls & Clock-vs-Pizza weight identity check
    compiler_rows: dict[str, dict] = {}
    compiler_weights: dict[str, dict[str, np.ndarray]] = {}
    compiler_scores: dict[str, dict] = {}
    for t in TARGET_NAMES:
        for arm in ("clock", "pizza"):
            key = f"{t}-{arm}"
            w = _load_npz(settings.runs_dir / "paired" / "compiler" / f"{key}.npz")
            score = json.loads((REPO / "results" / "paired" / "compiler" / f"{key}.json").read_text(encoding="utf-8"))
            compiler_weights[key] = w
            compiler_scores[key] = score
            acts_t, pat_asym = _forward_sites_and_attn_torch(w, dev)
            antisym = {s: _antisym_fraction_torch(acts_t[s], swap_t) for s in SITES}
            compiler_rows[key] = {
                "target": t,
                "arm": arm,
                "hs": score["hs"],
                "kl_out": score["kl_out"],
                "q": score["diagnostics"]["distance_irrelevance"],
                "wpos_01_l2": float(np.linalg.norm(w["W_pos"][0] - w["W_pos"][1])),
                "pat_pos_asym": pat_asym,
                "antisym": antisym,
                "wout_fro": float(np.linalg.norm(w["W_out"])),
                "wu_fro": float(np.linalg.norm(w["W_U"])),
                "soundness": {s: score["sites"][s]["soundness"] for s in SITES},
                "completeness": {s: score["sites"][s]["completeness"] for s in SITES},
            }

    compiler_pair_identity: dict[str, dict] = {}
    for t in TARGET_NAMES:
        wc, wp = compiler_weights[f"{t}-clock"], compiler_weights[f"{t}-pizza"]
        sc, sp = compiler_scores[f"{t}-clock"], compiler_scores[f"{t}-pizza"]
        pre_diffs = {k: float(np.max(np.abs(wc[k] - wp[k]))) for k in PRE_READOUT_KEYS}
        wout_c, wout_p = float(np.linalg.norm(wc["W_out"])), float(np.linalg.norm(wp["W_out"]))
        wu_c, wu_p = float(np.linalg.norm(wc["W_U"])), float(np.linalg.norm(wp["W_U"]))
        compiler_pair_identity[t] = {
            "pre_readout_max_abs_diff": max(pre_diffs.values()),
            "per_tensor_pre_readout_diff": pre_diffs,
            "wout_fro_clock": wout_c,
            "wout_fro_pizza": wout_p,
            "wout_fro_ratio": wout_c / wout_p if wout_p > 0 else 0.0,
            "wu_fro_clock": wu_c,
            "wu_fro_pizza": wu_p,
            "wu_fro_ratio": wu_c / wu_p if wu_p > 0 else 0.0,
            "resid_mid_hs_clock": sc["sites"]["resid_mid"]["harmonic"],
            "resid_mid_hs_pizza": sp["sites"]["resid_mid"]["harmonic"],
            "resid_mid_hs_diff": sc["sites"]["resid_mid"]["harmonic"] - sp["sites"]["resid_mid"]["harmonic"],
            "mlp_post_hs_clock": sc["sites"]["mlp_post"]["harmonic"],
            "mlp_post_hs_pizza": sp["sites"]["mlp_post"]["harmonic"],
            "mlp_post_hs_diff": sc["sites"]["mlp_post"]["harmonic"] - sp["sites"]["mlp_post"]["harmonic"],
            "resid_post_hs_clock": sc["sites"]["resid_post"]["harmonic"],
            "resid_post_hs_pizza": sp["sites"]["resid_post"]["harmonic"],
            "resid_post_hs_diff": sc["sites"]["resid_post"]["harmonic"] - sp["sites"]["resid_post"]["harmonic"],
            "q_clock": sc["diagnostics"]["distance_irrelevance"],
            "q_pizza": sp["diagnostics"]["distance_irrelevance"],
        }

    # Historical T0 E3 deterministic compiler b_in check (why E3 compiler also lands on Pizza side q = 0.18)
    historical_e3_b_in: dict = {}
    e3_path = settings.runs_dir / "_compiler" / "T0" / "E3.npz"
    if e3_path.is_file():
        w_e3 = _load_npz(e3_path)
        b_in = w_e3["b_in"]
        live = b_in > -0.1
        killed = np.isclose(b_in, -0.5)
        historical_e3_b_in = {
            "n_live_neurons": int(live.sum()),
            "n_killed_neurons": int(killed.sum()),
            "live_b_in_mean": float(b_in[live].mean()),
            "live_b_in_std": float(b_in[live].std()),
            "live_b_in_max_abs": float(np.max(np.abs(b_in[live]))),
        }

    # 3. All 237 valid paired agent builds
    session_rows: list[dict] = []
    score_files = sorted((REPO / "results" / "paired" / "scores").glob("*.json"))
    for sf in score_files:
        sc = json.loads(sf.read_text(encoding="utf-8"))
        if sc["failed"]:
            continue
        rid = sc["run_id"]
        w = _load_npz(_find_paired_weights(settings, rid))
        acts_t, pat_asym = _forward_sites_and_attn_torch(w, dev)
        antisym = {s: _antisym_fraction_torch(acts_t[s], swap_t) for s in SITES}
        wpos_diff = float(np.linalg.norm(w["W_pos"][0] - w["W_pos"][1]))
        sound = {s: sc["sites"][s]["soundness"] for s in SITES}
        comp = {s: sc["sites"][s]["completeness"] for s in SITES}
        # Exact theoretical bound residual: soundness - (1 - antisym)
        bound_excess = {s: sound[s] - (1.0 - antisym[s]) for s in SITES}
        session_rows.append({
            "run_id": rid,
            "pair": sc["pair"],
            "target": sc["target"],
            "arm": sc["arm"],
            "hs": sc["hs"],
            "kl_out": sc["kl_out"],
            "q": sc["diagnostics"]["distance_irrelevance"],
            "matched_neuron_corr": sc["matched_neuron_corr"],
            "cka_mid": sc["cka"]["resid_mid"],
            "procrustes_mid": sc["procrustes"]["resid_mid"],
            "wpos_01_l2": wpos_diff,
            "pos_broken": wpos_diff > 1e-6,
            "pat_pos_asym": pat_asym,
            "embed_2k_ratio": _embed_harmonic_ratio(w, key_freqs[sc["target"]]),
            "antisym": antisym,
            "soundness": sound,
            "completeness": comp,
            "bound_excess": bound_excess,
        })

    # 4. Aggregate summaries by (target, arm) and Clock structural regimes
    by_group: dict[str, dict] = {}
    for t in TARGET_NAMES:
        for arm in ("clock", "pizza"):
            sub = [r for r in session_rows if r["target"] == t and r["arm"] == arm]
            by_group[f"{t}-{arm}"] = {
                "n": len(sub),
                "pos_broken": sum(r["pos_broken"] for r in sub),
                "pos_symmetric": sum(not r["pos_broken"] for r in sub),
                "mean_hs": mean(r["hs"] for r in sub),
                "mean_kl_out": mean(r["kl_out"] for r in sub),
                "mean_q": mean(r["q"] for r in sub),
                "mean_matched_neuron_corr": mean(r["matched_neuron_corr"] for r in sub),
                "mean_cka_mid": mean(r["cka_mid"] for r in sub),
                "mean_procrustes_mid": mean(r["procrustes_mid"] for r in sub),
                "mean_pat_pos_asym": mean(r["pat_pos_asym"] for r in sub),
                "mean_antisym": {s: mean(r["antisym"][s] for r in sub) for s in SITES},
                "mean_soundness": {s: mean(r["soundness"][s] for r in sub) for s in SITES},
                "mean_completeness": {s: mean(r["completeness"][s] for r in sub) for s in SITES},
                "max_bound_excess": {s: max(r["bound_excess"][s] for r in sub) for s in SITES},
            }

    clock_rows = [r for r in session_rows if r["arm"] == "clock"]
    pizza_rows = [r for r in session_rows if r["arm"] == "pizza"]
    clock_sym = [r for r in clock_rows if not r["pos_broken"]]
    clock_3head = [r for r in clock_rows if r["pos_broken"] and r["antisym"]["resid_mid"] < 0.35]
    clock_2head = [r for r in clock_rows if r["pos_broken"] and r["antisym"]["resid_mid"] >= 0.35]

    # Pearson r between (1 - antisym_mid) and soundness_mid across all 120 Clock builds
    x_c = np.array([1.0 - r["antisym"]["resid_mid"] for r in clock_rows])
    y_c = np.array([r["soundness"]["resid_mid"] for r in clock_rows])
    x_m = np.array([1.0 - r["antisym"]["mlp_post"] for r in clock_rows])
    y_m = np.array([r["soundness"]["mlp_post"] for r in clock_rows])

    summary = {
        "n_valid_sessions": len(session_rows),
        "n_clock": len(clock_rows),
        "n_pizza": len(pizza_rows),
        "clock_pos_broken": sum(r["pos_broken"] for r in clock_rows),
        "clock_pos_symmetric": len(clock_sym),
        "pizza_pos_broken": sum(r["pos_broken"] for r in pizza_rows),
        "pizza_pos_symmetric": sum(not r["pos_broken"] for r in pizza_rows),
        "clock_regimes": {
            "two_head_positional": {
                "n": len(clock_2head),
                "mean_hs": mean(r["hs"] for r in clock_2head),
                "mean_antisym_mid": mean(r["antisym"]["resid_mid"] for r in clock_2head),
                "mean_antisym_mlp": mean(r["antisym"]["mlp_post"] for r in clock_2head),
                "mean_soundness_mid": mean(r["soundness"]["resid_mid"] for r in clock_2head),
                "mean_soundness_mlp": mean(r["soundness"]["mlp_post"] for r in clock_2head),
            },
            "three_head_positional": {
                "n": len(clock_3head),
                "run_ids": [r["run_id"] for r in clock_3head],
                "mean_hs": mean(r["hs"] for r in clock_3head),
                "mean_antisym_mid": mean(r["antisym"]["resid_mid"] for r in clock_3head),
                "mean_antisym_mlp": mean(r["antisym"]["mlp_post"] for r in clock_3head),
                "mean_soundness_mid": mean(r["soundness"]["resid_mid"] for r in clock_3head),
                "mean_soundness_mlp": mean(r["soundness"]["mlp_post"] for r in clock_3head),
            },
            "symmetric_2k_harmonic": {
                "n": len(clock_sym),
                "run_ids": [r["run_id"] for r in clock_sym],
                "mean_hs": mean(r["hs"] for r in clock_sym),
                "mean_antisym_mid": mean(r["antisym"]["resid_mid"] for r in clock_sym),
                "mean_antisym_mlp": mean(r["antisym"]["mlp_post"] for r in clock_sym),
                "mean_soundness_mid": mean(r["soundness"]["resid_mid"] for r in clock_sym),
                "mean_soundness_mlp": mean(r["soundness"]["mlp_post"] for r in clock_sym),
                "mean_embed_2k_ratio": mean(r["embed_2k_ratio"] for r in clock_sym),
            },
        },
        "clock_corr_1_minus_antisym_vs_soundness": {
            "resid_mid": float(np.corrcoef(x_c, y_c)[0, 1]),
            "mlp_post": float(np.corrcoef(x_m, y_m)[0, 1]),
        },
        "max_soundness_bound_excess_all_237": {
            s: max(r["bound_excess"][s] for r in session_rows) for s in SITES
        },
    }

    return {
        "summary": summary,
        "targets": target_rows,
        "compiler": compiler_rows,
        "compiler_pair_identity": compiler_pair_identity,
        "historical_e3_compiler_t0_b_in": historical_e3_b_in,
        "groups": by_group,
        "notable_clock_sessions": [r for r in clock_rows if not r["pos_broken"] or r["antisym"]["resid_mid"] < 0.35],
        "sessions": session_rows,
    }


def main() -> None:
    out = run_audit()
    dest = REPO / "results" / "paired" / "antisymmetry_audit.json"
    dest.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8", newline="\n")
    print("Wrote", dest.relative_to(REPO))
    print("\n=== TARGETS (true trained checkpoints) ===")
    for t, d in out["targets"].items():
        print(f"  {t}: wpos_01={d['wpos_01_l2']:.4f} pat_asym={d['pat_pos_asym']:.5f} "
              f"antisym={ {k: round(v, 6) for k, v in d['antisym'].items()} } "
              f"max_fwd_diff={max(d['forward_py_max_abs_diff'].values()):.2e}")
    print("\n=== SUMMARY ===")
    print(json.dumps(out["summary"], indent=2))
    print("\n=== COMPILER CLOCK VS PIZZA PRE-READOUT IDENTITY ===")
    for t, c in out["compiler_pair_identity"].items():
        print(f"  {t}: max|Δ(W_E..b_in)|={c['pre_readout_max_abs_diff']:.2e} "
              f"||W_out||_F clock={c['wout_fro_clock']:.2f} pizza={c['wout_fro_pizza']:.2f} ({c['wout_fro_ratio']:.2f}x) "
              f"||W_U||_F clock={c['wu_fro_clock']:.2f} pizza={c['wu_fro_pizza']:.2f} "
              f"resid_post_hs={c['resid_post_hs_clock']:.4f} vs {c['resid_post_hs_pizza']:.4f}")
    if out["historical_e3_compiler_t0_b_in"]:
        print("\n=== HISTORICAL T0 E3 COMPILER b_in ===")
        print(" ", out["historical_e3_compiler_t0_b_in"])
    print("\n=== BY GROUP ===")
    for k, g in out["groups"].items():
        print(f"  {k:8s}: n={g['n']:2d} broken={g['pos_broken']:2d} HS={g['mean_hs']:.4f} "
              f"antisym_mid={g['mean_antisym']['resid_mid']:.4f} sound_mid={g['mean_soundness']['resid_mid']:.4f} "
              f"comp_mid={g['mean_completeness']['resid_mid']:.4f} "
              f"antisym_mlp={g['mean_antisym']['mlp_post']:.4f} sound_mlp={g['mean_soundness']['mlp_post']:.4f} "
              f"comp_mlp={g['mean_completeness']['mlp_post']:.4f} "
              f"antisym_post={g['mean_antisym']['resid_post']:.4f} sound_post={g['mean_soundness']['resid_post']:.4f} "
              f"comp_post={g['mean_completeness']['resid_post']:.4f}")


if __name__ == "__main__":
    main()
