"""Replay the archived numerical evidence without invoking the submitted scripts or project grader.

Run from the root with python -m scripts.december.numeric_regrade --archive D:/AI/vmi-sim --device cuda.
The resume file is bound to the code, frozen comparison data, device and SHA-256 of every weight file.
"""

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import platform

import numpy as np
from scipy.stats import spearmanr
import torch

from .numeric_inputs import Archive, BASE, IDS, ROOT, digest, fourier_reference, frozen, random_reference
from .numeric_fourier import verify_explainer
from .numeric_metrics import (
    P, basis_example, blocks, clock_diagnostics, forward, hidden, kl, output_metrics, restricted, secondary, spectrum, tail,
)

OUT = ROOT / "results/december"
TOL = 1e-7


def save(name, value):
    """Atomic document replacement also makes interrupting and resuming safe."""
    dest = OUT / f"numeric_{name}.json"
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False)+"\n", encoding="utf-8", newline="\n")
    tmp.replace(dest)


def log(*words):
    print(datetime.now(timezone.utc).isoformat(timespec="seconds"), *words, flush=True)


def compare(actual, expected):
    """Return absolute errors, explicitly marking unavailable nonfinite historical fields."""
    errors = {}
    for k in actual.keys() & expected.keys():
        if isinstance(actual[k], dict):
            errors.update({k+"."+field: error for field, error in compare(actual[k], expected[k]).items()})
        elif isinstance(actual[k], list):
            errors[k] = int(actual[k] != expected[k])
        elif not math.isfinite(expected[k]):
            errors[k] = None
        else:
            errors[k] = abs(actual[k]-expected[k])
    return dict(sorted(errors.items()))


def stored_errors(scores, reference, logit_table, target, kind, label):
    """Keep the T0-only logit table scoped to T0, even when another compiler level has the same label."""
    for key in ("hs", "sites", "kl_out", "accuracy", "target_accuracy", "argmax_agreement"):
        if key not in reference:
            raise ValueError(f"{target}/{kind}/{label} lacks {key}")
    errors = compare(scores, reference)
    if target == "T0" and (kind, label) in logit_table:
        extra = compare(scores, logit_table[kind, label])
        errors.update({k: max(value, errors.get(k, 0)) for k, value in extra.items()})
    return errors


def references(src, data, key):
    """Reconstruct baselines including both student objectives and the spectral restriction."""
    ref = data["baselines/T0.json"]
    for r in ref["retrains"]:
        yield "retrain", r["run"], src.target(r["run"]), r
    for field, tag, prefix, directory in (("students", "student_kl", "student", "students_T0"),
                                           ("students_logit", "student_logit", "student_logit", "students_logit_T0")):
        for r in ref[field]:
            seed = r["seed"]
            name = f"{prefix}_T0_s{seed}"
            w = src.weights(f"data/trained/{name}/step_020000.npz", f"trained/{directory}/student_s{seed}.npz")
            yield tag, name, w, r
    for r in data["controls/random_init_T0.json"]:
        seed = 1000+r["seed"]
        yield "random_init", f"seed {seed}", random_reference(seed), r
    w = src.target("T0")
    yield "fourier_restricted", "T0", fourier_reference(w, key), ref["fourier_restricted"]
    yield "weights_dump", "T0", w, ref["weights_dump"]


def replay_panel(src, data, device, record):
    """Compute each grade from raw arrays and compare with its saved values after scoring."""
    agents = {r["run_id"]: r for k, r in data.items() if k.startswith("runs/")}
    compilers = [r for k, r in data.items() if k.startswith("compiler/")]
    frequency = {r["run_id"]: r for r in data["frequencies_round2.json"]["rows"]}
    clock = {(r["kind"], r.get("run_id", r["name"])): r for r in data["controls/clock_pizza.json"]["rows"]}
    errors = {(r["kind"], r["name"]): r for r in data["controls/logit_fvu_T0.json"]["rows"]}
    if (len(agents), len(compilers), len(frequency)) != (116, 55, 101):
        raise ValueError("Incomplete frozen panel")
    panel, targets = record["panel"], record["targets"]
    for name in [*IDS, "T-paper"]:
        if name in targets:
            continue
        log("Grading", name)
        m = forward(src.target(name), device)
        regular = blocks(m)
        grouped = blocks(m, True) if name == "T0" else None
        key, embedding, *_ = spectrum(m)
        target = {"key_freqs": key, "embedding_freqs": embedding}
        target["errors"] = compare(target, data[f"explanations/{name}/analysis.json"])
        target["explainer"] = verify_explainer(m, data[f"explanations/{name}/analysis.json"])
        if ("target", name) in clock:
            target["diagnostics"] = clock_diagnostics(m)
            target["errors"].update(compare(target["diagnostics"], clock["target", name]))
        targets[name] = target

        def grade(kind, label, w, reference):
            """Keep the original row order and test reversed-pair grouping on the complete T0 panel."""
            r = forward(w, device)
            scores, stitched = hidden(regular, blocks(r), stitch="stitching_kl" in reference)
            scores.update(output_metrics(m, r))
            if stitched is not None:
                scores.update(secondary(m, r, stitched))
            check = stored_errors(scores, reference, errors, name, kind, label)
            entry = {"target": name, "kind": kind, "name": label, "scores": scores, "errors": check}
            panel.append(entry)
            if grouped is not None:
                group_score, mid = hidden(grouped, blocks(r, True), stitch=True)
                entry["unordered_hs"] = group_score["hs"]
                entry["unordered_stitching_kl"] = kl(m["logits"], tail(mid, m["w"])["logits"])
            identity = (kind, f"T0 {label}" if kind == "compiler" else label)
            if name == "T0" and identity in clock:
                entry["diagnostics"] = clock_diagnostics(r)
                check.update(compare(entry["diagnostics"], clock[identity]))
            if kind == "agent" and label in frequency:
                used, _, energy, _ = spectrum(r)
                def share(freqs):
                    return float(energy[np.array(freqs)-1].sum()/energy.sum()) if energy.sum() else 0.
                freq = {"used_freqs": used, "target_freqs": key, "target_norm_share": share(key),
                        "paper_norm_share": share([14, 35, 41, 42, 52])}
                if "hs_vs_paper" in frequency[label]:
                    for alias, column in (("T-paper", "hs_vs_paper"), ("T0", "hs_vs_T0")):
                        freq[column] = hidden(blocks(forward(src.target(alias), device)), blocks(r))[0]["hs"]
                entry["spectrum"] = freq
                check.update(compare(freq, frequency[label]))
            return entry

        for rid, row in agents.items():
            if row["target"] == name:
                grade("agent", rid, src.agent(row), row)
        for row in compilers:
            if row["target"] == name:
                level = row["level"]
                w = src.weights(f"runs/_compiler/{name}/{level}.npz", f"compiler/{name}/{level}.npz")
                grade("compiler", level, w, row)
        if name == "T0":
            for args in references(src, data, key):
                grade(*args)
        del regular, grouped, m
        save("progress", record)
        log(len(panel), "panel comparisons complete")
    if len(panel) != 193:
        raise ValueError("Grading panel count mismatch")
    return {"targets": targets, "rows": panel, "ridge_counterexample": basis_example()}


def controls(src, data, device):
    """H4b snapshot direction and full 6 × 12 H7 matrix, including all negative-control targets."""
    def planted(step):
        key = f"trained/planted_T0/step_{step:06}.npz"
        return forward(src.weights("data/"+key, key), device)
    zero = planted(0)
    results = []
    for row in data["controls/planted_calibration_T0.json"]["rows"]:
        m = planted(row["step"])
        scores = output_metrics(m, zero)
        actual = {"hs": hidden(blocks(m), blocks(zero))[0]["hs"], "kl_out": scores["kl_out"],
                  "snapshot_accuracy": scores["target_accuracy"]}
        results.append({"step": row["step"], **actual, "errors": compare(actual, row)})
    wrong = data["controls/wrong_targets_T0.json"]["rows"]
    wrong_panel = {row["run_id"]: {} for row in wrong}
    for key in wrong[0]["hs_wrong"]:
        target = blocks(forward(src.target(key), device))
        for rid, record in wrong_panel.items():
            replica = forward(src.agent(data[f"runs/{rid}.json"]), device)
            record[key] = hidden(target, blocks(replica))[0]["hs"]
    if len(wrong_panel) != 6 or any(len(row) != 12 for row in wrong_panel.values()):
        raise ValueError("Incomplete specificity panel")
    return {"planted": results, "wrong": [{"run_id": row["run_id"], "hs": wrong_panel[row["run_id"]],
             "errors": compare(wrong_panel[row["run_id"]], row["hs_wrong"])} for row in wrong]}


def trajectory(src, data, device, record):
    """Checkpoint-level reconstruction with an atomic resume record after each five checkpoints."""
    old = data["controls/trajectory_T0.json"]
    historical = [data[f"controls/trajectory_T0_{suffix}.json"] for suffix in ("round1_historical", "superseded")]
    series = {row["run_id"]: row for row in old["replacements"]+old["negative_controls"]}
    steps = list(range(0, 40001, 100))
    if old["steps"] != steps or len(series) != 15 or len(old["replacements"]) != 6:
        raise ValueError("Missing or repeated checkpoint or trial")
    replicas = {rid: forward(src.agent(data[f"runs/{rid}.json"]), device) for rid in series}
    cached = {rid: blocks(v) for rid, v in replicas.items()}
    # Keep only logits for historical KL comparisons, avoiding duplicate storage of all hidden states.
    output = {rid: v["logits"] for rid, v in replicas.items()}
    del replicas
    key = spectrum(forward(src.target("T0"), device))[0]
    ids = torch.arange(P*P, device=device)
    truth = (ids//P + ids%P) % P
    def loss(model):
        return float(torch.nn.functional.cross_entropy(restricted(model["logits"], key), truth))
    rows = record["rows"]
    if [r["step"] for r in rows] != steps[:len(rows)]:
        raise ValueError("Invalid resume sequence")
    # Alternate order for an independent precision check, including the first historical FP32 path.
    anchors = {i: loss(forward(src.target("T0", i), device)) for i in [400, 200, 0]}
    first_single = loss(forward(src.target("T0", 0), device, dtype=torch.float32))
    for i in range(len(rows), len(steps)):
        m = forward(src.target("T0", i), device)
        target = blocks(m)
        scores = {rid: hidden(target, v)[0]["hs"] for rid, v in cached.items()}
        row = {"step": steps[i], "restricted_loss": loss(m), "hs": scores}
        for hist in historical:
            saved = next((r for r in hist["rows"] if r["step"] == steps[i]), None)
            if saved:
                rid = hist["replacement"]
                values = {"hs": scores[rid], "kl_out": kl(m["logits"], output[rid]), "restricted_loss": row["restricted_loss"]}
                row.setdefault("historical_errors", {})[rid] = compare(values, saved)
        rows.append(row)
        if i%5 == 0:
            save("progress", record)
            log("H8 checkpoint", i+1, "/", len(steps))
    error = lambda a, b: float(np.abs(np.asarray(a)-np.asarray(b)).max())  # noqa: E731
    losses = [r["restricted_loss"] for r in rows]
    report = {}
    for rid, old_series in series.items():
        scores = [r["hs"][rid] for r in rows]
        rho = float(spearmanr(scores, -np.log(losses)).statistic)
        report[rid] = {"rho": rho, "rho_error": abs(rho-old_series["rho"]), "max_hs_error": error(scores, old_series["hs"])}
    return {"summary": report, "max_loss_error": error(losses, old["restricted_loss"]),
            "order_error": max(abs(losses[i]-a) for i, a in anchors.items()),
            "first_loss_fp32": first_single, "first_loss_saved": old["restricted_loss"][0], "rows": rows}


@torch.no_grad()
def main():
    """Fail closed on changed resume inputs. Keep all discrepancies, including development-only values."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--device", choices=["cpu", "cuda"], required=True)
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True, parents=True)
    if args.device == "cuda":
        torch.cuda.set_per_process_memory_fraction(.64)
        torch.backends.cuda.matmul.allow_tf32 = False
    info = {"base": BASE, "python": platform.python_version(), "torch": str(torch.__version__), "numpy": np.__version__,
            "device": torch.cuda.get_device_name() if args.device == "cuda" else "cpu",
            "source": {p.name: digest(p) for p in sorted(Path(__file__).parent.glob("numeric_*.py"))}}
    data = frozen()
    src = Archive(args.archive)
    progress = OUT/"numeric_progress.json"
    if progress.exists():
        record = json.loads(progress.read_bytes())
        if info != record["config"] or any(digest(args.archive/k) != h for k, h in record["sha"].items()):
            raise ValueError("Resume inputs changed. Preserve the old progress file separately and start a fresh run.")
        src.sha = record["sha"]
    else:
        record = {"config": info, "sha": src.sha, "rows": [], "panel": [], "targets": {}}
    if "files" not in record:
        panel = replay_panel(src, data, args.device, record)
        log("Grading planted and wrong-target controls")
        controls_result = controls(src, data, args.device)
        save("panel", panel)
        save("controls", controls_result)
        del record["panel"], record["targets"]
        record["files"] = {p: digest(OUT/p) for p in ("numeric_panel.json", "numeric_controls.json")}
        save("progress", record)
    if any(digest(OUT/k) != h for k, h in record["files"].items()):
        raise ValueError("Panel evidence changed since checkpoint")
    result = trajectory(src, data, args.device, record)
    save("trajectory", result)
    save("provenance", {"config": info, "sha": src.sha, "absolute_tolerance": TOL,
                        "archive_files": len(src.sha), "max_allocated_bytes":
                        torch.cuda.max_memory_allocated() if args.device == "cuda" else None})
    progress.unlink()
    log("Finished", len(result["rows"]), "checkpoints")


if __name__ == "__main__":
    main()
