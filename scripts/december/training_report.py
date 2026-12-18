"""Rebuild the post hoc diagnostic and publication paragraph from archived JSON only."""

import argparse
import json
from pathlib import Path
import shutil

from .training_replay import BASE, EXPECTED, FOCUS, TRAINING_AST, exact

RESULTS = EXPECTED.parent
REPORT = RESULTS.parents[1] / "reports/reviews/training-2026-12-18.md"
SHORT = RESULTS / "training_short.json"
FULL = RESULTS / "training_full.json"
HUB = ("https://huggingface.co/BurnyCoder/grading-explanations-by-simulation/tree/"
       "10c27355958d677d05cea42464e29e698bb5419e/training-replay")


def verify_comparison(row, *, moments):
    """Reconstruct equality from the per-array comparison records, rejecting contradictory summaries."""
    for field, count, index in [("weights", 12, "first_step"), ("curves", 11, "first_index"),
                                ("moments", 22, "first_step")]:
        if field == "moments" and not moments:
            continue
        arrays = row[field]
        if len(arrays) != count:
            raise ValueError(f"Missing arrays in {field}")
        if row[field+"_equal"] != all(d[index] is None for d in arrays.values()):
            raise ValueError(f"Wrong equality flag in {field}")
        for diff in arrays.values():
            unchanged = diff["rows_changed"] == 0
            if unchanged != (diff[index] is None) or (unchanged and diff["max_abs"]):
                raise ValueError(f"Contradictory differences in {field}")
    if row["initial_equal"] != all(d["first_step"] != 0 for d in row["weights"].values()):
        raise ValueError("Wrong initial-state flag")


def load():
    """Reject inconsistent provenance, partial panels, and altered pass/fail fields before publication."""
    short = json.loads(SHORT.read_bytes())
    full = json.loads(FULL.read_bytes()) if FULL.is_file() else None
    for mode, data, sizes in [("short", short, {"published": 22, "local": 2}), ("full", full, {"local": 2})]:
        if data is None:
            continue
        if (data["mode"] != mode or data["archived_sha256"] != json.loads(EXPECTED.read_bytes())
                or data["sources"] != TRAINING_AST):
            raise ValueError(f"{mode} has inconsistent provenance")
        for group, n in sizes.items():
            case = data[group]
            expected_steps = 100 if mode == "short" else 40000
            if case["num_steps"] != expected_steps or case["ckpt_steps"] != list(range(0, expected_steps+1, 100)):
                raise ValueError(f"Wrong horizon for {mode} {group}")
            for row in case["replay"].values():
                verify_comparison(row, moments=mode == "full")
            if (case["trained_with"] != data["historical"][group]["trained_with"]
                    or len(case["replay"]) != n or set(case["replay"]) != set(case["trained_with"])
                    or case["exact_replay"] != all(map(exact, case["replay"].values()))):
                raise ValueError(f"Incomplete or inconsistent {mode} {group} replay")
    for group, seeds in [("pair_tiled", FOCUS[:2]), ("published_local", FOCUS[1:]),
                         ("published_tiled", FOCUS[:2]), ("pair_local", FOCUS[1:2])]:
        if set(short[group]) != set(seeds):
            raise ValueError(f"Incomplete {group} comparison")
        for row in short[group].values():
            verify_comparison(row, moments=True)

    def changes(row):
        return row["initial_equal"] and not row["weights_equal"]

    both = all(map(changes, short["pair_tiled"].values()))
    attribution = (both and short["published"]["exact_replay"] and short["local"]["exact_replay"]
                   and all(map(exact, short["pair_local"].values()))
                   and all(map(exact, short["published_tiled"].values()))
                   and all(map(changes, short["published_local"].values())))
    if both != short["width_changes_both"] or attribution != short["consistent_with_width"]:
        raise ValueError("Inconsistent width decision")
    return short, full


def text(short, full):
    """Report each decision at its actual horizon."""
    msg = []
    for k in ("published", "local"):
        rows = short[k]["replay"]
        msg.append(f"{sum(map(exact, rows.values()))}/{len(rows)} {k}")
    answer = (f"The first {short['local']['num_steps']} updates matched all archived weights and curves for "
              f"{' and '.join(msg)} runs. ")
    if short["width_changes_both"]:
        answer += (f"Changing the number of models trained together altered both controlled weight trajectories "
                   f"at a fixed batch of {short['n_train']:,} examples per model. ")
    if not short["consistent_with_width"]:
        reason = " because a same-width control differed in recorded losses" if not (
            short["pair_local"][FOCUS[1]]["curves_equal"]) else ""
        answer += f"The stricter attribution rule failed{reason}. "
    if full:
        n = len(full["local"]["replay"])
        passed = sum(map(exact, full["local"]["replay"].values()))
        answer += (f"Over {full['local']['num_steps']:,} updates, {passed}/{n} local repeats matched "
                   "every saved parameter, curve and Adam moment. ")
    return answer + f"The published group was replayed only through update {short['published']['num_steps']}."


def summary():
    """One paragraph for the cross-study publication builder."""
    return text(*load())


def difference(label, seed, row):
    """Include the first nonzero scalar difference and the largest discrepancy at the short horizon."""
    i = row["curves"]["train_loss"]["first_index"]
    loss = "equal" if i is None else str(i)
    if i is not None and i < len(row["first_losses"][0]):
        a, b = row["first_losses"]
        loss += f" ({b[i]-a[i]:+.4g})"
    weight_diff = max(x["max_abs"] for x in row["weights"].values())
    return (f"| {label} | {seed} | {row['initial_equal']} | {loss} | {weight_diff:.7g} | "
            f"{row['curves_equal']} | {row['moments_equal']} |")


def changed_frequencies(full):
    """Distinguish threshold crossings from sizable changes in the underlying spectrum."""
    rows = []
    for seed, spectra in full["frequencies"].items():
        for spectrum in spectra.values():
            norms = spectrum["norm_over_max"]
            if len(norms) != 56 or max(norms) != 1. or spectrum["key"] != [i for i, v in enumerate(norms, 1) if v >= .25]:
                raise ValueError(f"Incorrect frequency set for {seed}")
        for k in sorted(set(spectra["published"]["key"]) ^ set(spectra["local"]["key"])):
            values = [f"{spectra[g]['norm_over_max'][k-1]:.5g}" for g in ("published", "local", "new_local")]
            rows.append(f"| {seed} | {k} | {' | '.join(values)} |")
    if not rows:
        return "Published and local key sets agree."
    return ("For every changed frequency, these are the combined sine and cosine norms divided by the "
            "largest nonconstant norm in that run. Values at least 0.25 enter the selected set.\n\n"
            "| Model | Frequency | Published | Historical local | Replay |\n|---|---:|---:|---:|---:|\n"
            + "\n".join(rows))


def write_report():
    """Rebuild the review without training or running a model."""
    short, full = load()
    rows = []
    for key, label in [("published_local", "Published → local"), ("pair_tiled", "Pair → tiled"),
                       ("published_tiled", "Published → tiled"), ("pair_local", "Pair → local")]:
        rows += [difference(label, k, row) for k, row in short[key].items()]
    table = "\n".join(rows)
    control = short["pair_local"][FOCUS[1]]
    train, test = [control["curves"][k+"_loss"] for k in ("train", "test")]
    changed = ", ".join(key for key, row in control["curves"].items() if row["rows_changed"]) or "none"
    wide = short["published_tiled"]
    matched = sum(map(exact, wide.values()))
    cases = {k.title(): short[k] for k in ("published", "local", "pair", "tiled")}
    second = "The optional full replay has no saved result in this evidence snapshot."
    if full:
        cases["Full local"] = full["local"]
        lines = []
        for seed in FOCUS[1:]:
            row = full["local"]["replay"][seed]
            keys = [" ".join(map(str, full["frequencies"][seed][k]["key"]))
                    for k in ("published", "local", "new_local")]
            lines.append(f"| {seed} | {' | '.join(keys)} | {row['weights_equal']} | "
                         f"{row['curves_equal']} | {row['moments_equal']} |")
        second = f"""[Full local comparisons and complete spectra](../../results/december/training_full.json)

| Model | Published frequencies | Historical local | Replay | Weights equal | Curves equal | Moments equal |
|---|---|---|---|---|---|---|
{chr(10).join(lines)}

Equality compares the new two-model run to the historical **local** run across all {len(full['local']['ckpt_steps'])} saved checkpoints. Frequencies use the [Grokviz rule](training-protocol-2026-12-18.md) on the final neuron-to-logit map. The two histories can agree on selected frequencies even when their weights differ.

{changed_frequencies(full)}"""
    resources = "\n".join(f"| {name} | {len(case['trained_with'])} | {case['num_steps']:,} | "
                          f"{case['elapsed']:.1f} | {case['peak_cuda_bytes_allocated']/2**30:.2f} |"
                          for name, case in cases.items())
    env = short["local"]["environment"]
    result = f"""# Is a fixed seed enough to reproduce T0?

18 December 2026 · Post hoc training diagnosis

{text(short, full)}

[Pre-run rules and source review](training-protocol-2026-12-18.md) · [Short replay evidence](../../results/december/training_short.json) · [Original discrepancy](../../results/training/reproduction_check.json) · [Local archive hashes](../../results/december/training_expected.json)

## What changed during training

![Training and test curves, with normalized frequency spectra for both seeds](../figures/training-replay.png)

The center panels expand early updates with a nonlinear horizontal axis. [Saved curves](../../results/december/training_curves.npz) · [Plot and validation](../../scripts/december/training_plot.py).

The public setup trains {len(short['published']['trained_with'])} independent models in parallel. The local check trains {len(short['local']['trained_with'])}. Pair and tiled hold the first two models and their positions fixed and vary how many times the pair appears. Each training split and each label vector are fixed within seed. The evidence includes SHA-256 digests of the reconstructed ordered inputs and labels. Test pairs number {short['n_test']:,} per model. No test loss enters the gradient.

The first training loss difference is indexed by completed updates. Parentheses give the second loss minus the first where the corresponding values are stored. Maximum absolute weight changes compare the two trajectories at matched saved steps. A zero learning rate on the first update leaves the starting parameters unchanged. Moment equality here compares **new** optimizer states at step {short['pair']['num_steps']}. Neither archive logged moments that early.

| Comparison | Model | Initial state equal | First loss difference | Max absolute weight difference | Curves equal | Moments equal |
|---|---|---|---|---:|---|---|
{table}

**Same-width controls.** At the larger width, {matched}/{len(wide)} shared slots match exactly. At the smaller width, seed 1 changes position and companion together. The changed curve fields were {changed}. The comparison found {train['rows_changed']} unequal training losses and {test['rows_changed']} unequal test losses. The largest absolute differences were {train['max_abs']:.3g} and {test['max_abs']:.3g} respectively. Even a difference confined to a logged scalar violates the predeclared exact requirement, regardless of agreement on weights and moments. The control cannot separate slot from companion effects.

## Longer horizon

{second}

## Scope and reproducibility

The numerical comparison uses {env['gpu_name']}, PyTorch {env['torch']}, CUDA build {env['cuda_build']} and cuBLAS workspace setting `{env['cublas_workspace_config']}`. The [training code](../../scripts/december/training_replay.py) checks historical order, optimizer settings, architecture and archived training logic. The public and local runs use the same number of training examples. Batched arithmetic can round differently even when individual operations are deterministic, as [PyTorch documents](https://docs.pytorch.org/docs/2.14/notes/numerical_accuracy.html#batched-computations-or-slice-computations). These checks cannot identify the responsible GPU operation or prove that vectorization alone caused the final published frequencies. The original targets, grades and hypothesis tests remain unchanged.

Elapsed times include per-group setup and saving. Peak GPU allocation measures tensors tracked by PyTorch and excludes other processes. These figures describe this replay only.

| Group | Models | Updates | Seconds | Peak GPU allocation (GiB) |
|---|---:|---:|---:|---:|
{resources}

Rebuild with `uv run --frozen python -m scripts.december.training_report` from the saved evidence. For new training, place the [historical local pair]({HUB}/historical) under `data/trained` and follow the [protocol](training-protocol-2026-12-18.md). The [short replay archives]({HUB}/short) and [full local replay](https://huggingface.co/BurnyCoder/grading-explanations-by-simulation/tree/6432ae85f4cb36f4858a892e358ed2fb16a0b1e3/training-replay/full) contain raw curves, checkpoints and optimizer moments.
"""
    REPORT.write_text(result, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", choices=["short", "full"])
    parser.add_argument("--base", type=Path, default=BASE)
    args = parser.parse_args()
    if args.archive:
        source = args.base / "december-training" / args.archive / "evidence.json"
        target = RESULTS / f"training_{args.archive}.json"
        if target.exists() and json.loads(target.read_bytes()) != json.loads(source.read_bytes()):
            raise FileExistsError(target)
        shutil.copyfile(source, target)
    write_report()
