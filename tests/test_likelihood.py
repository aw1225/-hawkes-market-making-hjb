import numpy as np
import pytest
from scipy.optimize._numdiff import approx_derivative
from hawkes_mm.process import HawkesParameters,EventPath
from hawkes_mm.simulation import simulate_ogata
from hawkes_mm.likelihood import (log_likelihood,integrated_intensity, neg_loglike_and_grad,
                                  memory_features,time_rescaled_intervals)


def sample():
    return HawkesParameters([.65,.48],[[.24,.08],[.07,.2]],1.2)


def test_poisson_likelihood_exact_formula():
    p=HawkesParameters([.7,1.4],np.zeros((2,2)),2)
    path=EventPath([.1,.35,.8],[0,1,0],1)
    assert log_likelihood(path,p)==pytest.approx(2*np.log(.7)+np.log(1.4)-2.1)
    np.testing.assert_allclose(integrated_intensity(path,p),[.7,1.4])


def test_excitation_increases_integrated_intensity():
    p=sample()
    path=EventPath([.5,.8],[0,1],2)
    exact=p.mu*2+p.A[:,0]*(1-np.exp(-p.beta*1.5))/p.beta+p.A[:,1]*(1-np.exp(-p.beta*1.2))/p.beta
    np.testing.assert_allclose(integrated_intensity(path,p),exact,rtol=2e-15)


def test_recursion_features():
    path=EventPath([.1,.4,.8],[0,1,0],1)
    H=memory_features(path,2)
    np.testing.assert_allclose(H[0],0)
    np.testing.assert_allclose(H[1],[np.exp(-.6),0])
    np.testing.assert_allclose(H[2],[np.exp(-1.4),np.exp(-.8)])


def test_likelihood_matches_recursive_gradient_objective():
    p=sample()
    path=simulate_ogata(p,50,42)
    theta=np.r_[p.mu,p.A.ravel()]
    neg,grad=neg_loglike_and_grad(theta,path,p.beta)
    assert neg==pytest.approx(-log_likelihood(path,p),abs=2e-12)
    finite=approx_derivative(lambda x:neg_loglike_and_grad(x,path,p.beta)[0],theta,method='3-point')
    np.testing.assert_allclose(grad,finite,rtol=3e-5,atol=2e-5)


def test_time_rescaling_exact_poisson():
    p=HawkesParameters([.9,.6],[[0,0],[0,0]],1)
    path=EventPath([.2,.5,.9],[0,1,0],1)
    np.testing.assert_allclose(time_rescaled_intervals(path,p),[.3,.45,.6])


def test_empty_path_compensator_and_likelihood():
    p=sample()
    path=EventPath([],[],8)
    assert log_likelihood(path,p)==pytest.approx(-p.mu.sum()*8)
    assert len(time_rescaled_intervals(path,p))==0


def test_time_rescaling_nonnegative():
    p=sample()
    path=simulate_ogata(p,200,9)
    res=time_rescaled_intervals(path,p)
    assert len(res)==len(path.times)
    assert (res>0).all()
