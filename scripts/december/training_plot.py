"""Reproduce the two-seed diagnostic figure with no model or GPU access.

Run `uv run --frozen python -m scripts.december.training_plot` from the saved evidence.
To recapture the full-resolution series, add `--capture D:/AI/vmi-sim` with the protocol layout.
The first two array axes are model identifier and historical/replay source, in the order stored.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "results/december/training_full.json"
CURVES = SOURCE.with_name("training_curves.npz")
PLOT = ROOT / "reports/figures/training-replay.png"
SEEDS = ["wd1_s1", "wd1_s10"]
FOLDERS = {"published": "data/grokking-runs", "local": "data/trained", "new_local": "december-training/full/local"}
# Upstream LFS SHA-256 from the immutable Hub revision.
# https://huggingface.co/api/models/BurnyCoder/grokking-modular-addition-runs/revision/98c61de0c6e6219be70bb7eef60390ab510164f2?blobs=true
PUBLISHED = ["0fbf90e4506642cbc33a18a8e156096888f81e162c8ed8021db75b8ce4e9bcdc",
             "aa83b2095c6a613c8ba20ce3e61ef66b8687a5c85f8f7484762d43e55013ff39"]
COLORS = ("#1559a5", "#c2440a")
INK, MUTED = "#122845", "#405670"


def capture(base):
    """Keep all loss and accuracy observations, including the duplicate local replay for direct checks."""
    data = json.loads(SOURCE.read_bytes())
    items = {"seeds": SEEDS, "groups": list(FOLDERS)}
    for seed in SEEDS:
        for group, folder in FOLDERS.items():
            path = base / folder / seed / "curves.npz"
            items.setdefault("sha256", []).append(hashlib.sha256(path.read_bytes()).hexdigest())
            with np.load(path, allow_pickle=False) as history:
                for split in ("train", "test"):
                    steps = split+"_loss_steps"
                    if not np.array_equal(items.setdefault(steps, history[steps]), history[steps]):
                        raise ValueError(f"Different update grids in {path}")
                    for metric in ("loss", "acc"):
                        k = split+"_"+metric
                        items.setdefault(k, []).append(history[k])
            items.setdefault("spectrum", []).append(data["frequencies"][seed][group]["norm_over_max"])
    arrays = {k: np.asarray(v) if k in ("seeds", "groups") or k.endswith("steps")
              else np.asarray(v).reshape(len(SEEDS), len(FOLDERS), -1) for k, v in items.items()}
    arrays["sha256"] = arrays["sha256"][..., 0]
    validate(arrays)
    # https://numpy.org/doc/stable/reference/generated/numpy.savez_compressed.html
    np.savez_compressed(CURVES, allow_pickle=False, **arrays)


def validate(a):
    """Never collapse distinct trajectories or compute a sample statistic over a duplicate run."""
    full = json.loads(SOURCE.read_bytes())
    if (a["seeds"].tolist() != SEEDS or a["groups"].tolist() != list(FOLDERS)
            or not full["local"]["exact_replay"] or full["mode"] != "full"):
        raise ValueError("Unexpected seed order, source order or replay mismatch")
    for i, seed in enumerate(SEEDS):
        digest = full["archived_sha256"][f"data/trained/{seed}/curves.npz"]
        if a["sha256"][i].tolist() != [PUBLISHED[i], digest, digest]:
            raise ValueError(f"Unexpected source digest for {seed}")
        for j, group in enumerate(FOLDERS):
            spectrum = full["frequencies"][seed][group]
            row = a["spectrum"][i, j]
            if (not np.array_equal(row, spectrum["norm_over_max"]) or row.shape != (56,)
                    or (np.flatnonzero(row >= .25)+1).tolist() != spectrum["key"]):
                raise ValueError(f"Invalid spectrum for {seed}/{group}")
    for split, stride in [("train", 1), ("test", 10)]:
        steps = np.arange(0, full["local"]["num_steps"], stride)
        if not np.array_equal(a[split+"_loss_steps"], steps):
            raise ValueError("Changed update grid")
        for metric in ("acc", "loss"):
            field = split+"_"+metric
            x = a[field]
            if (x.shape != (len(SEEDS), len(FOLDERS), len(steps)) or not np.isfinite(x).all()
                    or x.min() < 0 or (metric == "loss" and x.min() == 0) or (metric == "acc" and x.max() > 1)):
                raise ValueError(f"Incomplete or invalid series {field}")
    for k in ("train_loss", "test_loss", "train_acc", "test_acc", "spectrum"):
        if a[k][:, 1].tobytes() != a[k][:, 2].tobytes():
            raise ValueError(f"Local replay differs in {k}")
    return full


def read():
    """Use only the committed files for routine figure regeneration."""
    with np.load(CURVES, allow_pickle=False) as saved:
        arrays = dict(saved)
    validate(arrays)
    return arrays


def trajectories(ax, a, i, metric):
    """The wider stroke underneath keeps the public curve visible when two traces meet."""
    for j, color in enumerate(COLORS):
        for split, style in [("test", "-"), ("train", (0, (3, 2)))]:
            ax.plot(a[split+"_loss_steps"], a[split+"_"+metric][i, j], color=color, ls=style,
                    lw=2.65 if j == 0 else 1.4)
    if metric == "loss":
        ax.set_yscale("log")
        ax.set_yticks([1e-8, 1e-5, .01, 10])
        ax.set_ylim(1e-8, 100)
        ax.set_xticks([0, 10000, 20000, 30000, 40000], ["0", "10k", "20k", "30k", "40k"])
    else:
        # A linear region includes the untrained model. Later steps use a log scale to retain the early rise.
        ax.set_xscale("symlog", linthresh=200, linscale=.65)
        ax.set_xticks([0, 200, 1000, 5000, 40000], ["0", "200", "1k", "5k", "40k"])
        ax.set_yticks([0, .25, .5, .75, 1], ["0", "25", "50", "75", "100"])
        ax.set_ylim(-.03, 1.04)
    ax.set_xlim(0, 40000)


def spectrum(ax, a, i):
    """Display every positive, non-aliased frequency on the same within-run normalized scale."""
    k = np.arange(1, a["spectrum"].shape[-1]+1)
    ax.axhline(.25, color=MUTED, ls=":", lw=1.2)
    for j, color in enumerate(COLORS):
        norms = a["spectrum"][i, j]
        ax.bar(k+(j-.5)*.44, norms, width=.43, color=color)
    # Label the union of selected indices. Color a label only when just one history selects that frequency.
    peak = a["spectrum"][i, :2].max(axis=0)
    for q in np.flatnonzero(peak >= .25):
        hits = a["spectrum"][i, :2, q] >= .25
        shade = INK if hits.all() else COLORS[hits.argmax()]
        ax.text(k[q], peak[q]+.018, str(k[q]), ha="center", va="bottom", color=shade, fontsize=9, weight="bold")
    ax.set_xlim(.4, k[-1]+.6)
    ax.set_xticks([1, 10, 20, 30, 40, 50, 56])
    ax.set_yticks([0, .25, .50, .75, 1], ["0", "0.25", "0.50", "0.75", "1"])
    ax.set_ylim(0, 1.13)


def render():
    """Draw both models on common axes, using one mark for the two identical local histories."""
    import matplotlib as mpl
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D

    a = read()
    full = json.loads(SOURCE.read_bytes())
    sizes = [len(full["historical"][k]["trained_with"]) for k in ("published", "local")]
    # Disable Matplotlib's line simplification, https://matplotlib.org/stable/users/explain/artists/performance.html
    # Reset inherited styles from earlier stages of the multi-figure report build.
    with mpl.rc_context():
        mpl.rcdefaults()
        mpl.rcParams.update({"path.simplify": False, "font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#c3ceda",
                         "text.color": INK, "xtick.color": MUTED, "ytick.color": MUTED})
        fig = Figure(figsize=(14, 7.6), facecolor="white")
        axes = fig.subplots(2, 3, width_ratios=[1, 1, 1.12])
        fig.subplots_adjust(left=.101, right=.978, top=.725, bottom=.155, hspace=.45, wspace=.23)
        fig.text(.028, .938, "Training the same seeds in different groups", fontsize=20, weight="bold")
        fig.text(.029, .889, f"Each update used {full['n_train']:,} examples per model. The local replay matches every "
                 "point shown for the original local run, so they share one trace.", fontsize=11, color=MUTED)
        handles = [Line2D([], [], lw=3, color=c, label=f"{name}  ·  {n} models together")
                   for name, n, c in zip(["Published", "Local + replay"], sizes, COLORS, strict=True)]
        handles += [Line2D([], [], color=INK, ls=ls, lw=1.8, label=label)
                    for ls, label in [((0, (3, 2)), "Train"), ("-", "Test"), (":", "Selection threshold  0.25")]]
        fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(.021, .865), ncol=5, frameon=False,
                   fontsize=10.6, columnspacing=2, handlelength=2.65)
        titles = ["Cross-entropy (nats)", "Accuracy (%)", r"Final $W_L$ spectrum"]
        for i, (loss, acc, freq) in enumerate(axes):
            y = (loss.get_position().y0 + loss.get_position().y1)/2
            fig.text(.017, y+.014, "T0" if i == 0 else "Dev", weight="bold", fontsize=13)
            fig.text(.017, y-.014, "Seed "+SEEDS[i].split("_s")[1], fontsize=10, color=MUTED)
            for j, ax in enumerate((loss, acc, freq)):
                ax.set_axisbelow(True)
                ax.grid(axis="y", color="#e0e7f0", linewidth=.7)
                ax.tick_params(which="both", length=0, pad=5, labelsize=9.6)
                if i == 0:
                    ax.set_title(titles[j], loc="left", fontsize=12.7, pad=10, weight="bold")
            trajectories(loss, a, i, "loss")
            trajectories(acc, a, i, "acc")
            spectrum(freq, a, i)
        for ax, label in zip(axes[-1], ["Completed updates", "Updates  ·  logarithmic above 200", "Frequency index k"]):
            ax.set_xlabel(label, color=MUTED, labelpad=7)
        fig.text(.029, .031, f"Train metrics were logged every update and test metrics every 10. Spectra show sine/cosine "
                 f"norms relative to each model’s maximum after {full['local']['num_steps']:,} updates.", color=MUTED, fontsize=10.1)
        fig.savefig(PLOT, dpi=160)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path)
    args = parser.parse_args()
    if args.capture:
        capture(args.capture)
    render()
