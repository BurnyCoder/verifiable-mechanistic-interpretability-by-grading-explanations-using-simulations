"""Analytical and small-array checks for the independent December regrade."""

import numpy as np
import pytest
import torch

from scripts.december.numeric_metrics import (
    P, alignment, basis_example, fold_rows, frequency_power, kl, restricted, split_by_fold,
)


def test_grouped_cv_preserves_both_orders_without_leaking_them():
    """Every row occurs once, and transpose-equivalent rows always share a grouped fold."""
    for grouped in (False, True):
        labels = np.zeros(P * P, dtype=int)
        parts = fold_rows(grouped)
        assert np.array_equal(np.sort(np.concatenate(parts)), np.arange(P * P))
        for i, rows in enumerate(parts):
            labels[rows] = i
        square = labels.reshape(P, P)
        assert np.count_nonzero(square != square.T) == (0 if grouped else 10236)


def test_block_moments_match_train_only_direct_solve():
    """Compare the fast fold calculation with an augmented least-squares system, including collinearity."""
    rng = np.random.default_rng(411)
    x = rng.normal(size=(107, 5))
    x[:, 2] = 2 * x[:, 0]
    y = (x @ rng.normal(size=(5, 6))) + rng.normal(size=(107, 6)) + 6
    folds = np.array_split(rng.permutation(len(y)), 5)
    site_x, site_y = [split_by_fold(torch.from_numpy(z), folds) for z in (x, y)]
    result, predicted = alignment(site_x, site_y, predict=True)
    errors = variance = 0
    for rows in folds:
        train = np.setdiff1d(np.arange(len(y)), rows)
        mx, my = x[train].mean(axis=0), y[train].mean(axis=0)
        a = x[train] - mx
        ridge = 1e-6 * np.square(a).sum() / a.shape[1] + 1e-12
        reg = np.sqrt(ridge) * np.eye(a.shape[1])
        weights = np.linalg.lstsq(np.vstack([a, reg]), np.vstack([y[train]-my, np.zeros((5, 6))]), rcond=None)[0]
        ref = (x[rows]-mx) @ weights + my
        np.testing.assert_allclose(predicted[rows].numpy(), ref, rtol=1e-8, atol=1e-9)
        errors += np.square(ref-y[rows]).sum()
        variance += np.square(y[rows]-my).sum()
    assert result == pytest.approx(1-errors/variance, abs=1e-10)
    zero = split_by_fold(torch.zeros_like(torch.from_numpy(y)), folds)
    assert alignment(site_x, zero)[0] == 0


def test_invertible_scaling_can_change_the_ridge_stitch():
    """Exactly the same predictor span can yield different logits under the fitted map."""
    case = basis_example()
    assert case["ordinary_shrinkage_factor"] > .999
    assert case["rescaled_shrinkage_factor"] < .02
    assert case["kl_between_predictions"] > 0


def test_fourier_projection_and_output_invariances():
    """DFT oracle containing only a DC component and two known frequencies."""
    a = torch.arange(P, dtype=torch.float64)
    phase = 2 * np.pi * a / P
    functions = torch.stack([phase.mul(3).cos(), phase.mul(11).sin()]).T
    power = frequency_power(functions)
    assert np.array_equal(np.where(power > 1e-9)[0]+1, [3, 11])
    summed = (a[:, None]+a).remainder(P).long().flatten()
    logits = functions[summed]+3
    actual = restricted(logits, [3])
    torch.testing.assert_close(actual[:, 0], logits[:, 0])
    torch.testing.assert_close(actual[:, 1], torch.full_like(logits[:, 1], 3))
    assert kl(logits, logits+torch.sin(a[summed])[:, None]) == pytest.approx(0, abs=1e-13)
    assert kl(logits, actual) > 0


def test_nonagent_replay_rejects_missing_weights(monkeypatch, tmp_path):
    """Broken archives do not turn a previously successful trial into an artificial zero."""
    from vmi import nonagent
    monkeypatch.setattr(nonagent, "grade_npz", lambda *a, **k: {"hs": 0., "failed": True, "error": "missing"})
    with pytest.raises(ValueError, match="missing"):
        nonagent._archived_hs(None, tmp_path/"lost.npz")


def test_loss_always_uses_fp64_before_and_after_grading(monkeypatch):
    """A reused iterator object must give the same result whichever checkpoint is read first."""
    from types import SimpleNamespace
    from grokviz import metrics
    from vmi.nonagent import _checkpoint_loss
    grid = SimpleNamespace(F=torch.ones(1))
    monkeypatch.setattr(metrics, "evaluate", lambda x, grid: SimpleNamespace(logits=x))
    monkeypatch.setattr(metrics, "restricted_loss", lambda x, grid, key: x.dtype)
    sample = torch.ones(3, dtype=torch.float32)
    assert _checkpoint_loss(sample, grid, []) == _checkpoint_loss(sample.double(), grid, []) == torch.float64


def test_logit_comparator_never_borrows_a_different_target():
    """Compiler labels repeat across targets. Only T0 has a secondary scale-fit archive."""
    from scripts.december.numeric_regrade import stored_errors
    expected = dict(hs=0., sites={}, kl_out=0., accuracy=1., target_accuracy=1.,
                    argmax_agreement=1., centred_logit_fvu=.5)
    extra = {("compiler", "E2"): {"centred_logit_fvu": .31, "scale": 222.}}
    scores = dict(expected, scale=1.)
    results = stored_errors(scores, expected, extra, "T1", "compiler", "E2")
    assert results["centred_logit_fvu"] == 0 and "scale" not in results
    assert stored_errors(scores, expected, extra, "T0", "compiler", "E2")["scale"] == 221


def test_neuron_coefficients_for_sine_with_negative_phase():
    """One exact sinusoid recovers its frequency, phase and variance in every neuron projection."""
    from scripts.december.numeric_fourier import neuron_terms
    t = np.arange(P)*7*(2*np.pi/P)
    pre = np.sin(t[:, None]+t).reshape(-1, 1)
    neuron = dict(freq=7, bias=0., pre_fit_fve=1., out_fit_fve=1.)
    for name in ("a", "b", "sum", "diff", "out"):
        neuron[name+"_amp"] = int(name in ("sum", "out"))
        neuron[name+"_phase"] = -270
    case = neuron_terms(pre+1, pre, np.sin(t[:, None]), [7], [neuron])
    assert case["clusters"] == {"7": 1}
    assert max(case["max_complex_coefficient_error"].values()) < 1e-12
