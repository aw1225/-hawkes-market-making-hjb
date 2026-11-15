"""Independent analytical and numerical checks of the mean-matched comparator."""
import numpy as np
import pytest
from scipy.linalg import expm
from hawkes_mm.process import HawkesParameters
from hawkes_mm.hawkes_hjb import HJBConfig,HawkesHJB
from hawkes_mm.adverse_selection import poisson_adverse_history
from hawkes_mm.transient_poisson import expected_hawkes_intensity, transient_poisson_history


def test_poisson_limit_exactly_constant():
    p=HawkesParameters([.64,.51],np.zeros((2,2)),1.35)
    for t in [0,.2,1.,8.]:
        np.testing.assert_allclose(expected_hawkes_intensity(p,t),p.mu,atol=2e-14)


def test_mean_start_longrun_and_initial_derivative():
    p=HawkesParameters([1.05,.9],[[.48,.13],[.10,.42]],1.3)
    np.testing.assert_allclose(expected_hawkes_intensity(p,0),p.mu,atol=1e-15)
    np.testing.assert_allclose(expected_hawkes_intensity(p,30),p.stationary_mean,atol=1e-8)
    h=1e-6
    rate=(expected_hawkes_intensity(p,h)-expected_hawkes_intensity(p,0))/h
    np.testing.assert_allclose(rate,p.A@p.mu,atol=5e-7)


def test_transient_hjb_reduces_to_constant_rate_poisson_when_A_zero():
    p=HawkesParameters([.64,.51],np.zeros((2,2)),1.35)
    c=HJBConfig(p,1.2,2,(2.,2.1),.09,.038,5,5,(3.,3.),50,'lower',(-.14,.12))
    grid=HawkesHJB(c)
    a=transient_poisson_history(grid)
    b=poisson_adverse_history(c.T,c.Q,c.k,c.ell,c.risk,c.price_jumps,p.mu,c.steps)
    np.testing.assert_allclose(a,b,atol=2e-11,rtol=3e-11)


def test_mean_intensity_matches_direct_integral_of_matrix_ode():
    p=HawkesParameters([1.05,.9],[[.48,.13],[.10,.42]],1.3)
    M=p.A-p.beta*np.eye(2)
    t=.7
    actual=expected_hawkes_intensity(p,t)
    # Independent augmented matrix exponential of the forced affine ODE.
    aug=np.zeros((3,3));aug[:2,:2]=M;aug[:2,2]=p.beta*p.mu
    expected=(expm(aug*t)@np.r_[p.mu,1.])[:2]
    np.testing.assert_allclose(actual,expected,atol=3e-15)


def test_rejects_negative_time():
    p=HawkesParameters([.64,.51],np.zeros((2,2)),1.35)
    with pytest.raises(ValueError):expected_hawkes_intensity(p,-.1)
