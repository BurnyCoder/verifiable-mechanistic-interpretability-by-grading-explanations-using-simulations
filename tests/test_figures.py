"""Figures that summarise the study: the one-image summary card and the per-condition animation.

Local explanation: the card's text and numbers must be exactly those of the README highlights table and of the graded
runs in results/, and the image must have the 16:9 size used for posts on X; the animation (GIF, and the multipage PDF
the paper plays) must have one frame per listed condition plus the target. The animation test needs the agent run
folders and is skipped without them. The paper and the GitHub Pages site must embed both, the site from its own copies.
Global context: `figures.make_all` draws both for `vmi analyse`; README, paper and site embed them (no hand-typed numbers).
"""

import re

import numpy as np
import pytest

from vmi.analysis import figures, predictions, site
from vmi.analysis.hypotheses import _select, load_runs
from vmi.config import REPO_ROOT


def test_summary_card_content_matches_results():
    """Highlights come from `predictions.highlight_rows`, per-explanation HS from the graded runs (same selection)."""
    c = figures.summary_card_content(2)
    rows = predictions.highlight_rows(2)
    assert [(h["ok"], h["title"]) for h in c["highlights"]] == [(r["ok"], r["title"]) for r in rows]
    runs = load_runs(2)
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


def test_poster_rows_match_the_readme_tables():
    """The poster's eval-score rows use the README tables' selections: scoreboard (registered failures included),
    no-agent baselines, and E3 ablations (failed runs left out)."""
    rows = {r["name"]: r for r in figures.poster_content(2)["rows"]}
    runs = load_runs(2)
    for lv in ("E1", "E2", "E3", "E4", "E0", "W-freq", "W-alg", "W-role", "W-scramble"):
        rs = _select(runs, target="T0", level=lv)
        assert rows[lv]["n"] == len(rs) and rows[lv]["hs"] == pytest.approx(np.mean([r["hs"] for r in rs]))
        assert rows[lv]["kl_out"] == pytest.approx(np.mean([r["kl_out"] for r in rs]))
    for name, refs in figures._references("T0").items():
        assert rows[name]["n"] == len(refs) and rows[name]["accuracy"] == pytest.approx(np.mean([r["accuracy"] for r in refs]))
    low = [r for r in _select(runs, target="T0", level="E3", variant="effort-low") if not r.get("failed")]
    assert rows["effort low"]["hs"] == pytest.approx(np.mean([r["hs"] for r in low]))
    groups = [r["group"] for r in figures.poster_content(2)["rows"]]
    assert groups == sorted(groups, key=["method", "control", "baseline", "ablation"].index)  # drawn in this order


def test_poster_is_the_neurips_size(tmp_path, monkeypatch):
    """A one-page PDF of 140 × 90 cm (the NeurIPS 2026 main-conference size) and a 60 dpi PNG of the same page."""
    from PIL import Image
    archived = figures.OUT / "outputs_T0.png"  # the poster embeds the archived output examples
    monkeypatch.setattr(figures, "OUT", tmp_path)
    (tmp_path / archived.name).write_bytes(archived.read_bytes())
    p = figures.fig_poster(2)
    w_in, h_in = (x / 2.54 for x in figures.POSTER_CM)
    with Image.open(p) as im:  # matplotlib rounds the pixel size down or to nearest: allow one pixel
        assert abs(im.size[0] - w_in * 60) <= 1 and abs(im.size[1] - h_in * 60) <= 1
    pdf = p.with_suffix(".pdf").read_bytes()
    assert len(re.findall(rb"/Type /Page\b", pdf)) == 1
    box = [float(x) for x in re.search(rb"/MediaBox \[ *([\d. ]+)\]", pdf).group(1).split()]
    assert box[2:] == pytest.approx([w_in * 72, h_in * 72], abs=0.5)  # PDF points: 1/72 in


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
    pages = re.findall(rb"/Type /Page\b", p.with_suffix(".pdf").read_bytes())  # the paper's frames, one page each
    assert len(pages) == len(ANIMATION_PANELS) + 1


def test_site_copies_the_figures_it_shows(tmp_path):
    """GitHub Pages serves only docs/, so the page's figures are copied there, byte for byte."""
    for p in site.copy_figures(tmp_path):
        assert p.read_bytes() == (figures.OUT / p.name).read_bytes()
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(site.FIGURES)


def test_paper_and_site_show_the_summary_and_the_animation():
    paper = (REPO_ROOT / "reports" / "paper" / "paper.md").read_text(encoding="utf-8")
    assert "(../figures/summary_card.png)" in paper
    assert re.search(r"\\animategraphics\[[^\]]*\]\{[\d.]+\}\{\.\./figures/conditions_T0\}\{\}\{\}", paper)
    assert r"\usepackage{animate}" in paper
    page = (REPO_ROOT / "docs" / "index.html").read_text(encoding="utf-8")
    for name in site.FIGURES:
        assert f'src="figures/{name}"' in page
        assert (REPO_ROOT / "docs" / "figures" / name).read_bytes() == (figures.OUT / name).read_bytes()


def test_fig_simulators_labels_partial_models_accurately(tmp_path, monkeypatch):
    """Models that ran only a subset of the capability-ablation grid (qwen3.5-9b: E2 only) must say so in the legend."""
    import matplotlib.pyplot as plt
    seen: list[str] = []
    real_legend = plt.Axes.legend

    def capture(self, *args, **kwargs):
        leg = real_legend(self, *args, **kwargs)
        seen.extend(t.get_text() for t in leg.get_texts())
        return leg

    monkeypatch.setattr(figures, "OUT", tmp_path)
    monkeypatch.setattr(plt.Axes, "legend", capture)
    p = figures.fig_simulators(2)
    assert p is not None and p.exists()
    assert "qwen3.5-9b (N = 1, E2 only)" in seen
    assert "qwen3.5-9b (N = 1 per condition)" not in seen
    assert "qwen3.5-4b (N = 1 per condition)" in seen


def test_logit_matched_reference_excludes_unconverged_students():
    """Deviation 16(a) & audit 2026-12-22: only converged logit-matched students (FVU < 0.05) enter `_references`."""
    refs = figures._references("T0")
    sl_keys = [k for k in refs if "logit-matched" in k]
    assert len(sl_keys) == 1
    assert all(r.get("converged") for r in refs[sl_keys[0]])
    unconv = figures._unconverged_logit_students("T0")
    assert len(unconv) == 2 and all(not r.get("converged") for r in unconv)


def test_poster_section5_heading_does_not_overlap_column3(tmp_path, monkeypatch):
    """Audit 2026-12-22: Section 5 heading in column 2 must not overflow into column 3's score table."""
    import matplotlib.pyplot as plt

    captured: list[tuple[str, float]] = []
    orig_save = plt.Figure.savefig

    def inspect_and_save(self, *args, **kwargs):
        if str(args[0]).endswith("poster.png"):
            self.canvas.draw()
            ren = self.canvas.get_renderer()
            w_px = self.get_window_extent(renderer=ren).width
            for t in self.texts:
                if t.get_text().startswith("5  "):
                    bb = t.get_window_extent(renderer=ren)
                    captured.append((t.get_text(), bb.x1 / w_px))
        return orig_save(self, *args, **kwargs)

    archived = figures.OUT / "outputs_T0.png"
    monkeypatch.setattr(figures, "OUT", tmp_path)
    (tmp_path / archived.name).write_bytes(archived.read_bytes())
    monkeypatch.setattr(plt.Figure, "savefig", inspect_and_save)
    figures.fig_poster(2)
    assert captured, "Section 5 heading not found"
    col3_left = 70.8 / figures.POSTER_CM[0]
    assert captured[0][1] < col3_left - 0.01, f"Section 5 heading overflows into column 3: {captured[0]}"


def test_poster_score_table_labels_clear_n_column(tmp_path, monkeypatch):
    """Audit 2026-12-22: condition names in Section 6 must not collide with the N column."""
    import matplotlib.pyplot as plt

    overlaps: list[tuple[str, float, float]] = []
    orig_save = plt.Figure.savefig

    def inspect_and_save(self, *args, **kwargs):
        if str(args[0]).endswith("poster.png"):
            self.canvas.draw()
            ren = self.canvas.get_renderer()
            for ax in self.axes:
                texts = ax.texts
                if any(t.get_text() == "condition" for t in texts):
                    n_head = next(t for t in texts if t.get_text() == "N")
                    n_x0 = n_head.get_window_extent(renderer=ren).x0
                    for t in texts:
                        x_data = t.get_position()[0]
                        if abs(x_data - 0.015) < 1e-6:
                            bb = t.get_window_extent(renderer=ren)
                            if bb.x1 >= n_x0 - 2.0:
                                overlaps.append((t.get_text(), bb.x1, n_x0))
        return orig_save(self, *args, **kwargs)

    archived = figures.OUT / "outputs_T0.png"
    monkeypatch.setattr(figures, "OUT", tmp_path)
    (tmp_path / archived.name).write_bytes(archived.read_bytes())
    monkeypatch.setattr(plt.Figure, "savefig", inspect_and_save)
    figures.fig_poster(2)
    assert not overlaps, f"Section 6 condition labels overlap N column: {overlaps}"
