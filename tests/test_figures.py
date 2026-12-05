"""README figures that summarise the study: the one-image summary card and the per-condition animation.

Local explanation: the card's text and numbers must be exactly those of the README highlights table and of the graded
runs in results/, and the image must have the 16:9 size used for posts on X; the animation must have one frame per
listed condition plus the target. The animation test needs the agent run folders and is skipped without them.
Global context: `figures.make_all` draws both for `vmi analyse`; README embeds them (no hand-typed numbers).
"""

import numpy as np
import pytest

from vmi.analysis import figures, predictions
from vmi.analysis.hypotheses import _select, load_runs


def test_summary_card_content_matches_results():
    """Highlights come from `predictions.highlight_rows`, per-explanation HS from the graded runs (same selection)."""
    c = figures.summary_card_content(2)
    rows = predictions.highlight_rows(2)
    assert [(h["ok"], h["title"]) for h in c["highlights"]] == [(r["ok"], r["title"]) for r in rows]
    runs = [r for r in load_runs(2) if not r.get("failed")]
    for lv in c["levels"]:
        vals = [r["hs"] for r in _select(runs, target="T0", level=lv["level"])]
        assert lv["hs"] == vals and lv["mean"] == pytest.approx(np.mean(vals))
    assert c["n_per_condition"] == min(len(lv["hs"]) for lv in c["levels"])
    assert c["jump"] == (next(lv["mean"] for lv in c["levels"] if lv["level"] == "E1"),
                         next(lv["mean"] for lv in c["levels"] if lv["level"] == "E2"))


def test_summary_card_is_a_16_9_post_image(tmp_path, monkeypatch):
    """2400×1350 px (12 × 6.75 in at 200 dpi, no tight bounding box, so the size is exact)."""
    from PIL import Image  # Pillow ships with matplotlib
    monkeypatch.setattr(figures, "OUT", tmp_path)
    p = figures.fig_summary_card(2)
    with Image.open(p) as im:
        assert im.size == (2400, 1350)


def test_animation_has_one_frame_per_condition(tmp_path, monkeypatch):
    from PIL import Image

    from vmi.analysis.examples import ANIMATION_PANELS
    from vmi.config import load
    if not load().runs_dir.exists():
        pytest.skip("agent run folders not available")
    monkeypatch.setattr(figures, "OUT", tmp_path)
    p = figures.anim_conditions(2)
    with Image.open(p) as im:
        assert im.n_frames == len(ANIMATION_PANELS) + 1  # the target itself is the first frame
