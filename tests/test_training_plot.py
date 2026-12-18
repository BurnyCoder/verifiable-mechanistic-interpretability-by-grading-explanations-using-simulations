"""Verify the model-free plot source and prevent invisible mismatches in the local overlay."""

import numpy as np
import pytest

from scripts.december import training_plot as plot


def test_render_does_not_inherit_other_figure_styles(tmp_path,monkeypatch):
    import matplotlib as mpl
    monkeypatch.setattr(plot,"PLOT",tmp_path/"figure.png")
    with mpl.rc_context({"axes.grid":False,"savefig.facecolor":"white"}):
        plot.render()
    expected = plot.PLOT.read_bytes()
    with mpl.rc_context({"axes.grid":True,"savefig.facecolor":"red"}):
        plot.render()
    assert plot.PLOT.read_bytes()==expected


def test_unthinned_data_and_replay():
    archive = plot.read()
    assert archive["train_loss"].shape == (2, 3, 40000)
    assert archive["test_loss_steps"][-1] == 39990
    for k in ("train_acc", "test_acc", "train_loss", "test_loss", "spectrum"):
        assert archive[k][:, 1].tobytes() == archive[k][:, 2].tobytes()
        assert not np.array_equal(archive[k][:, 0], archive[k][:, 1])


@pytest.mark.parametrize("name", ["train_loss", "test_acc", "spectrum", "train_loss_steps", "seeds"])
def test_invalid_overlay_or_axis(name):
    a = plot.read()
    if name == "seeds":
        a[name] = a[name][::-1]
    elif name.endswith("_steps"):
        a[name][-1] += 1
    else:
        a[name][1, 2, 50] += .01
    with pytest.raises(ValueError):
        plot.validate(a)
