"""Synthetic comparison of orthogonal projections with simultaneous least squares."""
import numpy as np
import pytest
import torch

from scripts.december.paired_formula import equations
from scripts.december.paired_refit import refit


@pytest.mark.parametrize("arm", ["clock","pizza"])
def test_signed_coefficients_and_shared_offsets(arm):
    p = 7
    expected = {1:-1., 2:0., 3:2.}
    y = equations(expected,"cpu",p)[arm] + torch.arange(p*p)[:,None]
    fits = refit(y, list(expected))
    assert fits[arm]["coefficients"] == pytest.approx({str(k):a for k,a in expected.items()}, abs=1e-12)
    assert fits[arm]["fvu"] < 1e-25
    assert fits["pizza" if arm=="clock" else "clock"]["fvu"] > 0.1


def test_matches_joint_least_squares_on_nonideal_logits():
    p, ks = 11, [1,3,4]
    y = np.random.default_rng(42).normal(size=(p*p,p))
    fitted = refit(torch.from_numpy(y),ks)
    y = (y-y.mean(1,keepdims=True)).ravel()
    a,b,c = np.indices((p,p,p)).reshape(3,-1)
    w = 2*np.pi*np.array(ks)/p
    clock = np.cos(np.outer(a+b-c,w))
    for arm,design in [("clock",clock),("pizza",clock*abs(np.cos(np.outer(a-b,w/2))))]:
        coef = np.linalg.lstsq(design,y,rcond=None)[0]
        assert list(fitted[arm]["coefficients"].values()) == pytest.approx(coef, abs=1e-12)
        assert fitted[arm]["fvu"] == pytest.approx(np.sum((y-design@coef)**2)/(y@y), abs=1e-12)


def test_reject_undefined_or_duplicate_terms():
    with pytest.raises(ValueError):
        refit(torch.zeros(25,5,dtype=torch.float64),[1])
    for frequencies in ([], [0], [1,1], [1,4]):
        with pytest.raises(ValueError):
            refit(torch.randn(25,5,dtype=torch.float64),frequencies)
