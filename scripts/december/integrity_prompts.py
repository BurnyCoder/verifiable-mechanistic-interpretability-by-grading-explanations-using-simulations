"""Reconcile archived treatments with the underlying measurements and frozen text.

The renderer is used only to check reproducibility. The field checks and analytical
counterexample below use the raw records, independently of that renderer or any grader.
"""

import csv
import gzip
import hashlib
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXPLANATIONS = ROOT / "results/explanations"
sys.path.insert(0, str(ROOT / "src"))
from vmi.explainer import paper, render  # noqa: E402 (pure text only)


def read(path):
    """Canonical text form accepts CRLF checkouts but preserves the final newline."""
    return path.read_text(encoding="utf-8")


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def same(actual, expected, label):
    """Fail closed on mismatched inputs instead of silently publishing stale counts."""
    if actual != expected:
        raise ValueError(f"{label} mismatch")


def pizza_fve(p):
    """Clock projection of the exact Pizza formula, for odd prime p and distinct k ≤ p//2.

    At fixed a,b, the waves of different k are orthogonal over c. The magnitude
    of each Pizza component has the same distribution as |cos(πd/p)| over d.
    See Zhong et al. §3.1–3.3, https://arxiv.org/abs/2306.17844.
    """
    d = [abs(math.cos(math.pi * i / p)) for i in range(p)]
    return math.fsum(d) ** 2 / (p * math.fsum(x * x for x in d))


def paper_comparison(target, published, text):
    """Keep Nanda et al. Tables 1–2 and the checkpoint fit as separate evidence.

    https://arxiv.org/html/2301.05217v3#S4.SS2 and Appendix C.1.3.
    The pinned grokviz source uses unit vectors over p² input pairs. An unscaled
    cosine has norm p/√2, so divide the unit-direction coefficient by that norm.
    """
    p = target["p"]
    readouts = re.findall(r"k=(\d+) (cos|sin): ≈ ([\d.]+)·", text)
    same(len(readouts), len(target["readoff"]), "Table 1 rows")
    converted = []
    for (freq, fn, amplitude), actual in zip(readouts, target["readoff"], strict=True):
        same((int(freq), fn), (actual["freq"], actual["component"]), "Table 1 index")
        converted.append({"freq": int(freq), "component": fn, "unit_grid": actual["coef_unit_dir"],
                          "ordinary": actual["coef_unit_dir"] * math.sqrt(2) / p,
                          "published": float(amplitude)})
    heads = []
    for ref, actual in zip(published["heads"], target["heads"], strict=True):
        same((ref["head"], ref["freq"]), (actual["head"], actual["freq"]), "Table 2 index")
        heads.append({"head": ref["head"], "freq": ref["freq"],
                      "published": [ref[k] for k in ("alpha", "beta", "pattern_fve")],
                      "measured": [actual[k] for k in ("alpha", "beta", "pattern_fve")]})
    return {
        "heads_alpha_beta_fve": heads,
        "opposite_signs": sum(r["published"][i] * r["measured"][i] < 0 for r in heads for i in (0, 1)),
        "unit_grid_to_cosine": converted,
        "squared_norm_fraction": target["wl_residual_sq_frac"],
        "norm_fraction": math.sqrt(target["wl_residual_sq_frac"]),
        "compiler_cluster_total": sum(published["neuron_clusters"].values()),
        "stated_cluster_total": int(re.search(r"(\d+) of the 512 MLP neurons", text)[1]),
        "measured_cluster_total": sum(target["neuron_clusters"].values()),
    }


def check_neurons(spec, target, table, row):
    """Compare every CSV number, including unmodified fields in the scrambled control."""
    counts = Counter()
    precision = Counter()
    changed = Counter()
    phase = {"a_phase", "b_phase", "sum_phase", "diff_phase", "out_phase"}
    for actual, ref, csv_row in zip(spec["neurons"], target["neurons"], csv.DictReader(table.splitlines()), strict=True):
        counts[str(actual["freq"])] += 1
        same(set(csv_row), set(actual), "CSV columns")
        for field, value in actual.items():
            digits = str(value) if field in {"freq", "neuron"} else f"{value:.4g}"
            same(csv_row[field], digits, "CSV rounding " + field)
            if float(digits) != value:
                precision[field] += 1
            if value != ref[field]:
                changed[field] += 1
    same(sum(counts.values()), 512, "neuron rows")
    allowed = phase | {"freq"} if spec["level"] == "W-scramble" else set()
    same(set(changed) - allowed, set(), "unexpected corruption")
    row.update(csv_rows=sum(counts.values()), csv_changed_by_corruption=dict(changed),
               csv_precision_lost=dict(precision), csv_frequency_counts=dict(counts),
               cluster_deficit={k: n - counts[k] for k, n in spec["neuron_clusters"].items() if n > counts[k]})


def check_fields(spec, target, row):
    """Verify every retained measurement against the target, allowing declared remaps."""
    level = spec["level"]
    if level in ("E0", "E-paper"):
        return
    keys = target["key_freqs"]
    same(spec["n_key"], len(keys), "key count")
    if level == "E1":
        return
    for field in ("embed_freqs", "mlp_freqs"):
        changed = level == "W-freq" or (level == "W-role" and field == "mlp_freqs")
        if changed:
            same(len(set(spec[field]) - set(keys)), len(keys), "disjoint alternative")
        else:
            same(spec[field], keys, field)
    if level == "W-freq":
        same(spec["embed_freqs"], spec["mlp_freqs"], "common remap")
    for field in ("loss_all_inputs", "logit_std", "logit_fit_fve", "logit_offset", "mean_correct_logprob",
                  "neurons_unclustered", "neuron_fve_threshold", "wl_residual_sq_frac"):
        if field in spec:
            same(spec[field], target[field], field)
    if level == "E2":
        return
    # Each remap preserves source order. W-role changes the readout but leaves the embedding unchanged.
    embed = dict(zip(keys, spec["embed_freqs"], strict=True))
    mlp = dict(zip(keys, spec["mlp_freqs"], strict=True))
    for name in ("logit_amplitudes", "neuron_clusters", "embedding_norm_by_freq"):
        rename = embed if name == "embedding_norm_by_freq" else mlp
        same(spec[name], {str(rename[int(k)]): v for k, v in target[name].items()}, name)
    same(sum(spec["neuron_clusters"].values()) + spec["neurons_unclustered"], 512, "cluster accounting")
    if level == "W-alg":
        same(spec["heads"], None, "Pizza attention")
        row["unmodulated_fit"] = spec["logit_fit_fve"]
    else:
        for head, source in zip(spec["heads"], target["heads"], strict=True):
            for name in head:
                expected = source[name]
                if name == "freq":
                    expected = embed.get(expected, expected)
                same(head[name], expected, "attention " + name)
        same(spec["readoff"], [{**r, "freq": mlp[r["freq"]]} for r in target["readoff"]], "readout")
    # Precision of the simulator's copy of logit amplitude, never the coefficient on disk.
    convert = (lambda x: round(x, 3)) if "format" in spec else (lambda x: float(f"{x:.3g}"))
    row["max_abs_logit_amplitude_rounding"] = max(abs(x - convert(x)) for x in spec["logit_amplitudes"].values())


def compare_explanations():
    """Rebuild only human-readable text from saved specifications, never weights."""
    out = {"prompts": {}, "exact_pizza_clock_fit": pizza_fve(113)}
    for file in sorted(EXPLANATIONS.glob("*/*/EXPLANATION.md")):
        folder = file.parent
        name = folder.relative_to(EXPLANATIONS).as_posix()
        spec_str = read(folder / "spec.json")
        spec = json.loads(spec_str)
        target = json.loads(read(folder.parent / "analysis.json"))
        text = read(file)
        if spec["level"] == "E-paper":
            same(json.loads(json.dumps(paper.spec())), spec, name)
            rendered, extra = paper.text(), {}
            out["paper"] = paper_comparison(target, spec, text)
        elif "format" in spec:
            rendered, extra = render.render_format(spec, spec["format"])
            same({k: v for k, v in spec.items() if k != "format"},
                 json.loads(read(folder.parent / "E3/spec.json")), "base E3")
        else:
            rendered, extra = render.render(spec)
        same(rendered, text, name)
        same(extra, {p.name: read(p) for p in folder.glob("*.csv")}, name + " tables")
        full = text + "".join(extra.values())
        lengths = json.loads(read(folder / "length.json"))
        same(len(full), lengths["chars"], "characters")
        same(len(re.findall(r"-?\d+(?:\.\d+)?(?:e-?\d+)?", full)), lengths["numbers"], "number tokens")
        # gzip size depends on zlib version. Preserve the historical value for cross-runtime comparisons.
        row = out["prompts"][name] = {
            "text_sha256": sha(text), "spec_sha256": sha(spec_str), "length": lengths,
            "gzip_matches": len(gzip.compress(full.encode(), compresslevel=9, mtime=0)) == lengths["gzip_bytes"],
            "compiler_grade": (ROOT / "results/compiler" / (name + ".json")).is_file(),
        }
        same(row["compiler_grade"], "format" not in spec, "compiler coverage")
        if "format" in spec:
            row["omits_from_prose"] = ["embedding_norm_by_freq", "logit_std", "mean_correct_logprob"]
            if spec["format"] == "code":
                row["omits_from_prose"].append("neuron_fve_threshold")
        if "neurons.csv" in extra:
            row["csv_sha256"] = sha(extra["neurons.csv"])
            check_neurons(spec, target, extra["neurons.csv"], row)
        check_fields(spec, target, row)
    same(len(out["prompts"]), 67, "treatment inventory")
    return out
