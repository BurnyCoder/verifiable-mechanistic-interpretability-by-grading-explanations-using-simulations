"""Freeze the arrays needed to reproduce both historical heatmaps and all animation frames offline."""
import json
from pathlib import Path

import numpy as np
from vmi.analysis import examples, figures

PATH = Path("results/december/display_arrays.npz")
ARRAYS = ("act", "prob", "norms")


def extract():
    """Only this step needs model archives. Keep the pre-existing fixed seed and input order."""
    panels = figures.display_arrays(examples.animation_models(2))
    if len(panels) != len(examples.ANIMATION_PANELS)+1:
        raise ValueError("archive incomplete")
    arrays = {key:np.stack([p.pop(key) for p in panels]) for key in ARRAYS}
    np.savez_compressed(PATH, metadata=json.dumps(panels, allow_nan=False), **arrays)


def render():
    """Recreate all three displays without a model, including the paper's multipage PDF."""
    with np.load(PATH,allow_pickle=False) as data:
        rows = json.loads(str(data["metadata"]))
        for key in ARRAYS:
            for p, values in zip(rows, data[key], strict=True):
                p[key] = values
    by_name = {r["name"]:r for r in rows}
    if len(rows) != len(examples.ANIMATION_PANELS)+1 or len(rows) != len(by_name):
        raise ValueError("missing or duplicate display")
    panels = [rows[0], *(by_name["agent, "+level] for level, _ in examples.PANELS),
              by_name["retrain (wd1_s2)"], dict(by_name["random init (index 0)"], name="random init")]
    figures.fig_examples(2, panels=panels)
    figures.fig_outputs(2, panels=panels)
    figures.anim_conditions(2, panels=rows)


if __name__ == "__main__":
    extract()
    render()
