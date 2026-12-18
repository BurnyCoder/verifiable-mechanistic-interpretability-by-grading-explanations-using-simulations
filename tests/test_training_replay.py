"""Model-free checks for fixed run groups, byte comparisons and replay decisions."""

import numpy as np
import pytest

from scripts.december import training_replay as tr


def test_pinned_sources():
    assert tr.sources() == tr.TRAINING_AST


def test_order_and_control():
    groups = tr.groups()
    assert [len(g) for g in groups.values()] == [22, 2, 2, 22]
    assert groups["local"] == [groups["published"][1], groups["published"][10]]
    for i, spec in enumerate(groups["tiled"]):
        assert spec.init_seed == spec.split_seed == i % 2
        assert spec.fn_name == "add" and spec.weight_decay == 1
    assert len({s.run_id for s in groups["tiled"]}) == 22
    assert groups["published"][11].weight_decay == 0
    assert groups["published"][17].label_seed == 1
    assert groups["published"][-1].split_seed == 0


def test_byte_difference_preserves_signed_zero_and_detects_missing_data():
    a = np.array([0., 1., 2.], dtype=np.float64)
    b = a.copy()
    b[0] = -0.
    assert tr.delta(a, a)["first_index"] is None
    assert tr.delta(a, b)["first_index"] == 0
    for bad in [a.astype("float32"), a[1:], np.array([0., 1., np.nan])]:
        with pytest.raises(ValueError):
            tr.delta(a, bad)


def test_training_batch_matches_original_shuffle_and_labels():
    import random
    from grokviz.train import _data

    cfg = tr.config()
    batch = _data(cfg, tr.groups()["pair"], "cpu")
    for seed in range(2):
        all_pairs = [(a, b, 113) for a in range(113) for b in range(113)]
        random.Random(seed).shuffle(all_pairs)
        assert batch[0][seed].tolist() == [list(pair) for pair in all_pairs[:3830]]
        assert batch[1][seed].tolist() == [(a + b) % 113 for a, b, _ in all_pairs[:3830]]
        assert len(batch[2][seed]) == 8939


def test_no_overwrite(tmp_path):
    dest = tr.destination(tmp_path, "short")
    assert dest == tmp_path.resolve() / "december-training" / "short"
    with pytest.raises(FileExistsError):
        tr.destination(tmp_path, "short")


def test_exact_replay_requires_all_checkpoints_and_curves():
    row = {"initial_equal": True, "weights_equal": True, "curves_equal": True}
    assert tr.exact(row)
    for k in row:
        assert not tr.exact({**row, k: False})
    assert not tr.exact({**row, "moments_equal": False})


def test_saved_prefix_and_adam_moments(tmp_path):
    from safetensors.numpy import save_file

    left, right = tmp_path / "left", tmp_path / "right"
    for path in (left, right):
        path.mkdir()
        save_file({"w": np.zeros((2, 4), dtype=np.float32)}, path / "checkpoints.safetensors")
        save_file({"m": np.zeros((1, 4), dtype=np.float32)}, path / "optim.safetensors")
        np.savez(path / "curves.npz", **{k: np.zeros(100) for k in (
            "train_loss", "train_acc", "lr", "train_loss_steps", "test_loss", "test_acc", "test_loss_steps",
            "norms_steps", "weight_norm", "grad_norm", "update_norm")})
    assert tr.exact(tr.compare(left, right, 100, optimizer=True))
    save_file({"w": np.eye(2, 4, dtype=np.float32)*np.array([[0.], [1.]], dtype=np.float32)},
              right / "checkpoints.safetensors")
    row = tr.compare(left, right, 100, optimizer=True)
    assert row["initial_equal"] and row["moments_equal"] and not row["weights_equal"]
    assert row["weights"]["w"]["first_step"] == 100


def test_report_rechecks_raw_decision_flags():
    from copy import deepcopy
    from scripts.december.training_report import load, verify_comparison

    short, _ = load()
    row = deepcopy(short["pair_tiled"]["wd1_s1"])
    row["weights_equal"] = not row["weights_equal"]
    with pytest.raises(ValueError, match="flag"):
        verify_comparison(row, moments=True)


def test_spectrum_threshold_includes_the_boundary():
    from scripts.december.training_report import changed_frequencies

    public = {"key": [1, 2], "norm_over_max": [1., .25] + [0.] * 54}
    local = {"key": [1], "norm_over_max": [1., .24] + [0.] * 54}
    data = {"frequencies": {"s": {"published": public, "local": local, "new_local": local}}}
    assert "| s | 2 | 0.25 | 0.24 | 0.24 |" in changed_frequencies(data)
    public["key"] = [1]
    with pytest.raises(ValueError, match="Incorrect"):
        changed_frequencies(data)
