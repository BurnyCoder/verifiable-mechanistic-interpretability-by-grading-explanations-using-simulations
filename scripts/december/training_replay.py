"""Diagnose T0 training reproducibility with the pinned Grokviz trainer, outside both historical run stores.

See reports/reviews/training-protocol-2026-12-18.md for decision rules, sources and limitations.
All training requires an explicit mode. Checking the saved JSON or importing this module never trains.
"""

import argparse
import ast
from dataclasses import asdict, replace
from datetime import datetime, timezone
import hashlib
import json
import logging
import os
from pathlib import Path
import time

import numpy as np
from safetensors import safe_open

from vmi import config as settings

log = logging.getLogger(__name__)
FOCUS = ("wd1_s0", "wd1_s1", "wd1_s10")
BASE = Path("D:/AI/vmi-sim")
EXPECTED = settings.REPO_ROOT / "results/december/training_expected.json"
# SHA256 of Python 3.12 ast.dump after replacing standalone strings, derived from the training revision.
# https://github.com/BurnyCoder/visualizing-grokking-modular-addition-in-transformer/tree/1f23b658e5c73c82cfa4a404504ead271e19645d/src/grokviz
TRAINING_AST = {
    "model": "a9f884c3df754010946998f9f162da8679989ed15cc1dc336bf74b090b09502f",
    "task": "93979f3b3ae2c320b60f9fb04da78b986dd7f8fe95e9c3aa29beaf39fe149fd8",
    "train": "29aa04289ff063505badfcd7e999dcad45d2cf7a3be4da316080b5a60270269e",
    "losses": "34cbfb6fe9b16f66cadbe663906bc65ec08d702483f96510ba4d63d5f2160aa7",
}


def sources():
    """Verify the installed training logic against the archived source. Comments and docstrings may differ."""
    import grokviz

    hashes = {}
    for name in TRAINING_AST:
        text = Path(grokviz.__file__).with_name(name + ".py").read_text(encoding="utf-8")
        tree = ast.parse(text)
        for node in ast.walk(tree):
            if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                node.value.value = "docstring"
        hashes[name] = hashlib.sha256(ast.dump(tree).encode()).hexdigest()
    if hashes != TRAINING_AST:
        raise ValueError(f"Grokviz training logic differs from the original source: {hashes}")
    return hashes


def archived_hashes(base):
    """Pin the two local histories separately from the same identifiers on the public upstream Hub."""
    manifest = {}
    for seed in FOCUS[1:]:
        for name in ("meta.json", "curves.npz", "checkpoints.safetensors", "optim.safetensors"):
            path = base / "data/trained" / seed / name
            with path.open("rb") as stream:
                manifest[path.relative_to(base).as_posix()] = hashlib.file_digest(stream, "sha256").hexdigest()
    return manifest


def config():
    """Use VMI's unmodified recipe and specify the historical Grokviz run matrix."""
    from vmi.training import grokviz_config

    return replace(grokviz_config(settings.load()), wd1_seeds=list(range(11)), wd0_seeds=list(range(5)),
                   rand_seeds=list(range(3)), split0_init_seeds=[100, 101, 102])


def groups():
    """The two historical groups, then two controls keeping the first two slots fixed across widths."""
    from grokviz.train import run_matrix

    published = run_matrix(config())
    pair = published[:2]
    tiled = pair + [replace(pair[i % 2], run_id=f"copy_{i}") for i in range(2, 22)]
    return {"published": published, "local": [published[1], published[10]], "pair": pair, "tiled": tiled}


def destination(base, mode):
    """Never reuse an old output, symlink or partial training state."""
    root = base.resolve() / "december-training"
    if root.resolve() != root or mode not in ("short", "full"):
        raise ValueError("Invalid training output directory")
    dest = root / mode
    dest.mkdir(parents=True, exist_ok=False)
    return dest


def validate_metadata(folder, specs, cfg):
    """Reject a changed archive, missing control, or wrong training order."""
    from grokviz.model import ModelShape

    common = dict(num_steps=cfg.num_steps, ckpt_steps=list(range(0, cfg.num_steps+1, cfg.ckpt_every)),
                  lr=cfg.lr, warmup_steps=cfg.warmup_steps, betas=[cfg.beta1, cfg.beta2], deterministic=True,
                  frac_train=cfg.frac_train, model_shape=asdict(ModelShape.from_config(cfg)),
                  trained_with=[spec.run_id for spec in specs])
    for spec in specs:
        meta = json.loads((folder / spec.run_id / "meta.json").read_bytes())
        for k, v in (common | asdict(spec)).items():
            if meta[k] != v:
                raise ValueError(f"{folder}/{spec.run_id} has unexpected {k}")
    return {"environment": meta["environment"], "seconds": meta["train_seconds_all_runs"], **common}


def batch_hashes(cfg, specs):
    """Reconstruct the shuffled input order and labels using the actual trainer's data function."""
    from grokviz.train import _data

    batches = _data(cfg, specs, "cpu")
    return {s.run_id: {k: hashlib.sha256(x[i].numpy().tobytes()).hexdigest()
                       for k, x in zip(("train_x", "train_y", "test_x", "test_y"), batches, strict=True)}
            for i, s in enumerate(specs)}


def delta(a, b):
    """Bitwise comparisons include the sign of zero. Compare raw numbers, independent of file metadata."""
    if a.dtype != b.dtype or a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Non-finite or inconsistent archived arrays")
    a_bytes = np.ascontiguousarray(a).view(np.uint8).reshape(len(a), -1)
    b_bytes = np.ascontiguousarray(b).view(np.uint8).reshape(len(b), -1)
    diff = np.flatnonzero((a_bytes != b_bytes).any(axis=1))
    return {"first_index": int(diff[0]) if len(diff) else None, "rows_changed": len(diff),
            "max_abs": float(np.max(np.abs(a.astype(np.float64) - b))) if len(diff) else 0.}


def stack_delta(left, right, steps, filename="checkpoints.safetensors"):
    """Use lazy slices so the full replay need not retain any extra copy of a checkpoint stack."""
    with safe_open(left / filename, framework="np") as a, safe_open(right / filename, framework="np") as b:
        if a.keys() != b.keys() or not a.keys():
            raise ValueError("Mismatched or missing checkpoint fields")
        deltas = {}
        for k in a.keys():
            x, y = a.get_slice(k)[:len(steps)], b.get_slice(k)[:len(steps)]
            if len(x) != len(steps):
                raise ValueError(f"Truncated {k}")
            d = delta(x, y)
            i = d.pop("first_index")
            deltas[k] = {"first_step": steps[i] if i is not None else None, **d}
    return deltas


def compare(left, right, steps, *, optimizer=False):
    """Compare every logged curve through the specified prefix and each saved weight tensor."""
    weights = stack_delta(left, right, list(range(0, steps+1, 100)))
    sizes = {k: steps for k in ("train_loss", "train_acc", "lr", "train_loss_steps")}
    sizes.update({k: steps//10 for k in ("test_loss", "test_acc", "test_loss_steps", "norms_steps",
                                          "weight_norm", "grad_norm", "update_norm")})
    with np.load(left / "curves.npz") as a, np.load(right / "curves.npz") as b:
        if set(a.files) != sizes.keys() or set(b.files) != sizes.keys() or any(len(a[k]) < n for k, n in sizes.items()):
            raise ValueError("Incomplete or unexpected training curves")
        curves = {k: delta(a[k][:n], b[k][:n]) for k, n in sizes.items()}
        losses = [a["train_loss"][:3].tolist(), b["train_loss"][:3].tolist()]
    out = {"initial_equal": all(d["first_step"] != 0 for d in weights.values()),
           "weights_equal": all(d["first_step"] is None for d in weights.values()),
           "curves_equal": all(d["first_index"] is None for d in curves.values()),
           "first_losses": losses, "curves": curves, "weights": weights}
    if optimizer:
        slots = [100] if steps == 100 else list(range(1000, steps+1, 1000))
        moments = stack_delta(left, right, slots, "optim.safetensors")
        out.update(moments=moments, moments_equal=all(d["first_step"] is None for d in moments.values()))
    return out


def exact(row):
    """Unrounded trajectory agreement, including all available optimizer states when requested."""
    return row["initial_equal"] and row["weights_equal"] and row["curves_equal"] and row.get("moments_equal", True)


def frequencies(folder):
    """Report the full normalized W_L spectrum beside Grokviz's thresholded set at the last checkpoint."""
    from grokviz import fourier, metrics
    from grokviz.runstore import RunStore

    model = RunStore(folder).load_model(-1)
    basis, _ = fourier.fourier_basis(settings.P)
    norms = fourier.frequency_norms(metrics.wl_fourier_norms(model, basis))
    return {"key": metrics.key_frequencies(model, basis, tau=.25), "norm_over_max": (norms / norms.max()).tolist()}


def run(base, mode):
    """Train only in a fresh directory, preserving completed evidence if a comparison fails."""
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    import torch
    from grokviz.train import train_runs

    cfg, matrix = config(), groups()
    hashes = archived_hashes(base)
    if hashes != json.loads(EXPECTED.read_bytes()):
        raise ValueError("Local training history differs from the frozen files")
    saved = {"published": base / "data/grokking-runs", "local": base / "data/trained"}
    evidence = {"mode": mode, "sources": sources(), "archived_sha256": hashes,
                "started_utc": datetime.now(timezone.utc).isoformat(),
                "historical": {k: validate_metadata(path, matrix[k], cfg) for k, path in saved.items()}}
    if not torch.cuda.is_available():
        raise RuntimeError("The archived runs used CUDA")
    steps = 100 if mode == "short" else cfg.num_steps
    # At 100 steps only, log Adam moments early. Historical runs first logged them after 1,000 updates.
    cfg = replace(cfg, num_steps=steps, optim_every=min(steps, cfg.optim_every))
    output = destination(base, mode)
    batches, new = {}, {}
    for k in matrix if mode == "short" else ["local"]:
        specs = matrix[k]
        batches[k] = batch_hashes(cfg, specs)
        new[k] = output / k
        log.info("Starting %s, %d runs for %d full-batch updates", k, len(specs), steps)
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        train_runs(cfg, specs, torch.device("cuda"), new[k])
        evidence[k] = {**validate_metadata(new[k], specs, cfg), "elapsed": time.perf_counter()-start,
                       "peak_cuda_bytes_allocated": torch.cuda.max_memory_allocated()}
        log.info("Finished %s in %.1f seconds", k, evidence[k]["elapsed"])
    evidence.update(batch_sha256=batches, n_train=int(cfg.p**2 * cfg.frac_train),
                    n_test=cfg.p**2 - int(cfg.p**2 * cfg.frac_train))
    for key in FOCUS:
        if len({tuple(run[key].values()) for run in batches.values() if key in run}) > 1:
            raise ValueError(f"Different reconstructed batches for {key}")
    for k in sorted(saved.keys() & new.keys()):
        evidence[k]["replay"] = {s.run_id: compare(saved[k]/s.run_id, new[k]/s.run_id, steps,
                                                    optimizer=mode == "full") for s in matrix[k]}
        evidence[k]["exact_replay"] = all(exact(row) for row in evidence[k]["replay"].values())
    if mode == "short":
        for a, b, names in [("published", "local", FOCUS[1:]), ("pair", "tiled", FOCUS[:2]),
                            ("published", "tiled", FOCUS[:2]), ("pair", "local", FOCUS[1:2])]:
            evidence[a+"_"+b] = {key: compare(new[a]/key, new[b]/key, steps, optimizer=True) for key in names}
        evidence["width_changes_both"] = all(row["initial_equal"] and not row["weights_equal"]
                                             for row in evidence["pair_tiled"].values())
        evidence["consistent_with_width"] = (
            evidence["width_changes_both"] and evidence["published"]["exact_replay"]
            and evidence["local"]["exact_replay"] and exact(evidence["pair_local"]["wd1_s1"])
            and all(exact(row) for row in evidence["published_tiled"].values())
            and all(row["initial_equal"] and not row["weights_equal"] for row in evidence["published_local"].values())
        )
    else:
        evidence["frequencies"] = {s: {k: frequencies(path / s) for k, path in
                                    (saved | {"new_local": new["local"]}).items()} for s in FOCUS[1:]}
    evidence["finished_utc"] = datetime.now(timezone.utc).isoformat()
    (output / "evidence.json").write_text(json.dumps(evidence, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    log.info("Saved comparison under %s", output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["short", "full"])
    parser.add_argument("--base", type=Path, default=BASE)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    run(args.base.resolve(), args.mode)
