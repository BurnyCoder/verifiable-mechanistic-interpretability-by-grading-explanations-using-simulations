"""Rebuild both historical reports and the separately frozen comparison from archived inputs.

Run uv run --frozen python -m scripts.december.publication from the repository root.
No API calls or model loading. Reproduction of the raw metrics has separate entry points.
"""
from pathlib import Path
import subprocess
import sys

from vmi.analysis import report
from vmi.analysis.tables import inject
from vmi.paired.design import ROOT, FREEZE, TARGETS, ARMS, validate
from vmi.paired.run import read, write
from vmi.publish import GITHUB
from .collection import narrative, status
from .displays import render

BASE = GITHUB + "/blob/main"
EVIDENCE = Path("results/december")
REVIEW = Path("reports/reviews/independent-review-2026-12-18.md")
DOCS = [Path(p) for p in report.DOCS[:4]+["reports/experiments/04-paired/experiment.md"]] + [REVIEW]


def overview():
    from .grouped import summary as fold_check
    panel = read(EVIDENCE/"numeric_panel.json")["rows"]
    trajectory = read(EVIDENCE/"numeric_trajectory.json")
    series = trajectory["summary"]
    precision = [x["delta_rendered_minus_full"] for x in read(EVIDENCE/"compiler_precision.json")["rows"]]
    training = ""
    if (EVIDENCE/"training_short.json").is_file():
        from .training_report import summary
        training = (f"\n\n{summary()} [Training reproducibility]({BASE}/reports/reviews/training-2026-12-18.md)")
    audit = read(EVIDENCE/"integrity.json")
    r = read(EVIDENCE/"statistics.json")["rounds"]["2"]
    h = r["targets"]["T0"]["H1"]
    counts = audit["summary"]
    prompt = audit["prompts"]
    return (
        f"**What survived independent review.** On T0, the trend in hidden-state similarity (HS) across E1–E4 "
        f"met the registered criterion (one-sided p = {h['hs']['p']:.3g}). The decreasing output-divergence "
        f"trend failed (KL p = {h['neg_kl']['p']:.3f}). The group given no explanation (E0) scored higher "
        "than the group given the algorithm alone (E1). "
        "H1 therefore has mixed results. E2 disclosed both frequencies and target loss. "
        f"[Decisions and sensitivity]({BASE}/reports/reviews/statistics-2026-12-18.md)\n\n"
        f"The original W-alg text had {prompt['T0/W-alg']['length']['chars']:,} characters versus "
        f"{prompt['T0/E3']['length']['chars']:,} for E3. It mixed two formulas. At least "
        f"{counts['reported_multicandidate']} of {counts['reported_haiku']} reported Haiku sessions compared "
        "candidate settings, including all primary T0 E2 and E3 sessions. A strict prohibition on tuning "
        "would leave those cells empty. These measurements describe reconstruction with task feedback. "
        f"[Transcript and specification evidence]({BASE}/reports/reviews/integrity-2026-12-18.md)\n\n"
        f"An independent replay of {len(panel)} historical comparisons found a maximum absolute HS discrepancy "
        f"of {max(x['errors']['hs'] for x in panel):.3g}. For the E3 and E4 builds and negative controls, the replay covered "
        f"{len(series)*len(trajectory['rows']):,} H8 comparisons and reproduced the rank correlations. "
        f"[Regrading from weights]({BASE}/reports/reviews/numerics-2026-12-18.md)\n\n"
        f"{fold_check()} [Grouped comparisons]({BASE}/results/december/grouped.json)\n\n"
        "Using the rounded inputs shown to agents in the E3 and E4 compiler controls "
        f"changed HS by at most {max(abs(r['hs']) for r in precision):.3g} and KL by at most "
        f"{max(abs(r['kl_out']) for r in precision):.3g} nats. "
        f"[Precision sensitivity]({BASE}/reports/reviews/compiler-precision-2026-12-18.md)" + training)


def controls():
    match = read(FREEZE/"matching.json")
    table = []
    for t in TARGETS:
        for a in ARMS:
            key = t+"-"+a
            row = read(ROOT/"compiler"/(key+".json"))
            if row["target"]!=t or row["arm"]!=a or row["failed"]:
                raise ValueError(f"unverified comparator {key}")
            table.append(dict(target=t, arm=a, chars=match[key]["chars"], tokens=match[key]["tokens"],
                              hs=row["hs"], kl=row["kl_out"], accuracy=row["accuracy"],
                              q=row["diagnostics"]["distance_irrelevance"]))
    return table


def matched(snapshot, table):
    text = [
        f"**Matched comparison.** [Protocol]({BASE}/reports/paired/preregistration.md) · "
        f"[Collection incident]({BASE}/reports/paired/incident.md) · [Progress]({BASE}/reports/runs.md)",
        narrative(snapshot),
        "The deterministic references for both descriptions answer every sum correctly. All fall on the "
        "Pizza-like side of the distance-irrelevance diagnostic q. This check limits any claim about "
        f"mechanism discrimination. [Derivations and limitations]({BASE}/reports/reviews/algorithm-sources-2026-12-18.md)",
    ]
    if not all(r["accuracy"] == 1 and r["q"] < .4 for r in table):
        raise ValueError("update interpretation for changed controls")
    text.append("| Target | Compiler input | Characters | Tokens | HS | KL (nats) | q |\n"
                "|---|---|---:|---:|---:|---:|---:|\n" +
                "\n".join(f"| {r['target']} | {r['arm'].title()} | {r['chars']} | {r['tokens']} | "
                          f"{r['hs']:.4f} | {r['kl']:.5g} | {r['q']:.4f} |" for r in table))
    text.append("Lengths cover the explanation files alone. Tokens are provider estimates. "
                f"The compiler uses structured inputs. [Prompt checks]({BASE}/reports/paired/matching.json) · "
                f"[Saved compiler measurements]({GITHUB}/tree/main/results/paired/compiler)")
    return "\n\n".join(text)


def main():
    validate()
    subprocess.run([sys.executable,"-m","scripts.december.statistics_replay"],check=True)
    subprocess.run([sys.executable,"-m","scripts.december.grouped"],check=True)
    from .statistics_replay import summary
    inject(REVIEW, "independent-statistics", summary(read(EVIDENCE/"statistics.json")))
    if (EVIDENCE/"numeric_completion.json").exists():
        from .completion_replay import summary as supplementary
        inject(REVIEW, "supplementary-replay", supplementary())
    from .integrity import update_review
    update_review(read(EVIDENCE/"integrity.json"))
    if (EVIDENCE/"compiler_precision.json").is_file():
        from .compiler_precision import write_report
        write_report()
    if (EVIDENCE/"training_short.json").is_file():
        from .training_report import write_report
        write_report()
    if (EVIDENCE/"training_full.json").is_file():
        from .training_plot import render as training_figure
        training_figure()
    if (EVIDENCE/"numeric_sources.json").is_file() and not (EVIDENCE/"numeric_progress.json").exists():
        subprocess.run([sys.executable,"-m","scripts.december.numeric_summary"],check=True)
    render()
    for number in (1,2):
        report.regenerate(number, saved_only=True)
    snapshot = read(ROOT/"collection.json")
    status(snapshot)
    table = controls()
    view = dict(overview=overview(), progress=narrative(snapshot), controls=table)
    if (ROOT/"adjudication.json").is_file() and (EVIDENCE/"numeric_paired.json").is_file():
        from .paired_publication import generate, figure
        chart, results, metrics, brief = generate()
        subprocess.run([sys.executable,"-m","scripts.december.paired_numerics_report"],check=True)
        from .paired_refit import write_report as refit_report
        refit_report()
        from .paired_direction import write_report as direction_report, summary as direction_summary
        direction_report()
        results += (f"\n\n{direction_summary()} [Directional scores and construction choices]"
                    f"({BASE}/reports/reviews/direction-2026-12-18.md)\n\n"
                    "The shared amplitudes came from a Clock fit on the full grid. Allowing each equation "
                    "to refit every amplitude separately left Clock closer to each target in sample. "
                    f"[Amplitude sensitivity]({BASE}/reports/reviews/refit-2026-12-18.md) · "
                    f"[Independent numerical checks]({BASE}/reports/reviews/paired-numerics-2026-12-18.md)")
        aa_note = ""
        aa_path = ROOT / "antisymmetry_audit.json"
        if aa_path.is_file():
            aa = read(aa_path)
            s = aa["summary"]
            sym = s["clock_regimes"]["symmetric_2k_harmonic"]
            max_tgt = max(v for t in aa["targets"].values() for v in t["antisym"].values())
            cpi = aa.get("compiler_pair_identity", {})
            max_pre = max((c["pre_readout_max_abs_diff"] for c in cpi.values()), default=0.0)
            ratios = [c["wout_fro_ratio"] for c in cpi.values()]
            comp_clause = (
                f" Separately, the paired deterministic compiler controls share bitwise-identical pre-readout weights "
                f"(W_E through b_in; max |Δ| = {max_pre:.1e}, uniform attention and zero-bias Pizza MLP features) across "
                f"Clock and Pizza arms on every target; forcing ridge regression to match Clock logits inflates ‖W_out‖_F "
                f"by {min(ratios):.1f}×–{max(ratios):.1f}× while leaving q < 0.4."
                if ratios else ""
            )
            aa_note = (
                f"\n\nAn independent antisymmetry and prompt-construct audit (2026-12-22) explains this soundness drop "
                f"quantitatively. All three trained targets are permutation-symmetric in (a, b) (antisymmetric variance "
                f"≤ {max_tgt:.1e} at every site, realizing Clock symmetrically via even content-driven attention products "
                f"and nonzero effective MLP biases), so linear soundness obeys R²_sound(M → M̂) ≤ 1 − f_antisym(M̂) "
                f"(satisfied on all {s['n_valid_sessions'] * 3} site scores). Because no permutation-symmetric 1-layer "
                f"attention head can emit odd operand differences v(a) − v(b), the matched Clock prompt's cue to put "
                f"\"sums and differences into separate channels\" mathematically required breaking positional symmetry: "
                f"{s['clock_pos_broken']} of {s['n_clock']} Clock builds set W_pos[0] ≠ W_pos[1] (vs. "
                f"{s['pizza_pos_broken']} of {s['n_pizza']} valid Pizza builds), injecting ~50% antisymmetry at "
                f"resid_mid and ~48.5% at mlp_post (Pearson r = "
                f"{s['clock_corr_1_minus_antisym_vs_soundness']['mlp_post']:.4f} with mlp_post soundness). In the "
                f"{sym['n']} symmetric Clock builds ({', '.join(sym['run_ids'])}), mlp_post soundness rose to "
                f"{sym['mean_soundness_mlp']:.3f} and HS reached {sym['mean_hs']:.3f} (remaining resid_mid loss came "
                f"from explicit 2ω_k embedding harmonics).{comp_clause} "
                f"[Deep independent audit (2026-12-22)]({BASE}/reports/reviews/deep-independent-audit-2026-12-22.md) · "
                f"[Antisymmetry audit]({BASE}/reports/reviews/independent-audit-2026-12-22.md) · "
                f"[Measurements]({BASE}/results/paired/antisymmetry_audit.json)"
            )
        figure(chart)
        view["results"] = chart
    elif (ROOT/"summary.json").exists():
        raise ValueError("published estimates lack signed adjudication or independent replay")
    write(Path("docs/paired.json"),view)
    for path in DOCS:
        inject(path, "december", overview())
        body = matched(snapshot,table)
        if "results" in view:
            if path.name!="experiment.md":
                inject(path,"matched-summary",brief)
            relative = Path("reports/figures/paired-differences.png").relative_to(path.parent,walk_up=True)
            plot = ("![Clock minus Pizza HS by cycle and mean with 95% paired bootstrap intervals. "
                    f"Diamonds show the first cycle.]({relative.as_posix()})")
            extra = aa_note if path != REVIEW else ""
            body += "\n\n"+results+extra+"\n\n"+plot
            if path.name=="experiment.md":
                body += "\n\n"+metrics
        inject(path, "paired", body)
    print(report.build_paper())


if __name__ == "__main__":
    main()
