import numpy as np
import pytest
from hawkes_mm.process import HawkesParameters
from hawkes_mm.simulation import simulate_ogata
from hawkes_mm.calibration import fit_fixed_beta
from hawkes_mm.likelihood import log_likelihood


def test_fixed_decay_fit_improves_over_naive_poisson_and_is_stable():
    p=HawkesParameters([.8,.6],[[.42,.08],[.09,.3]],1.5)
    path=simulate_ogata(p,350,49)
    fit=fit_fixed_beta(path,p.beta)
    assert fit.success, fit.message
    assert fit.params.spectral_radius<1
    assert np.max(fit.params.A.sum(axis=1))<.97*p.beta+1e-6
    naive=HawkesParameters(np.maximum(path.counts/path.horizon,1e-8),np.zeros((2,2)),p.beta)
    assert log_likelihood(path,fit.params)>log_likelihood(path,naive)
    assert np.linalg.norm(fit.params.mu-p.mu)<.5
    assert np.linalg.norm(fit.params.A-p.A)<.6


def test_zero_events_fit_fails_gracefully():
    from hawkes_mm.process import EventPath
    # Empty panel has no identification of excitation; no claim of parameter recovery.
    path=EventPath([],[],5)
    fit=fit_fixed_beta(path,1.0)
    assert fit.params.spectral_radius<1


def test_invalid_fit_parameters():
    p=HawkesParameters([.5,.5],[[0,0],[0,0]],1)
    path=simulate_ogata(p,3,2)
    with pytest.raises(ValueError):fit_fixed_beta(path,1.0,rho_max=1.5)
