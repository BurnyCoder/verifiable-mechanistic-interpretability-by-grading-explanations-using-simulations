"""Counterexamples to identifying a mechanism from Zhong et al. Definition 4.2."""
import numpy as np
from vmi.analysis.clock_pizza import distance_irrelevance


def test_constant_correct_logits_have_no_side():
    with np.errstate(invalid="raise"):
        assert np.isnan(distance_irrelevance(np.full((113,113), 3.14)))


def test_logit_offsets_can_reverse_side_without_changing_decisions():
    a, b = np.indices((113, 113))
    # Add these same offsets to all classes within each input. Softmax cancels them.
    assert distance_irrelevance(np.cos((a - b) * 2*np.pi / 113)) < 1e-12
    assert abs(distance_irrelevance(np.cos(a * 2*np.pi / 113)) - 1) < 1e-12
