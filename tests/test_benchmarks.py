import numpy as np
import pytest
from scipy.integrate import quad
from scipy.optimize import minimize_scalar
from hawkes_mm.process import HawkesParameters
from hawkes_mm.benchmarks import (no_event_reference,expected_integrated_intensity,
    optimal_quote,optimal_gain,risk_neutral_reference, poisson_hjb_reference,
    poisson_inventory_rhs,poisson_euler)


def sample():
    return HawkesParameters([.8,.6],[[.25,.12],[.07,.2]],1.4)


def test_no_events_reference_and_terminal_condition():
    assert no_event_reference(3,2,.4,.15)==pytest.approx(-6.3)
    assert no_event_reference(-3,0,.4,.15)==pytest.approx(-3.6)
    assert no_event_reference(0,99,.4,.15)==0


@pytest.mark.parametrize('d,k',[(-2,1.1),(-.3,3),(.05,2),(.7,2),(6,3)])
def test_quote_analytic_vs_scalar_optimization(d,k):
    result=minimize_scalar(lambda quote:-np.exp(-k*quote)*(quote+d),bounds=(0,12),method="bounded",
                           options={'xatol':1e-11})
    assert optimal_gain(d,k)>=-result.fun-2e-8
    assert optimal_quote(d,k)>=0
    assert optimal_gain(d,k)>=0


def test_integrated_intensity_independent_quadrature():
    p=sample();T=6.3
    B=p.A-p.beta*np.eye(2)
    from scipy.linalg import expm
    m=lambda t:p.stationary_mean + expm(B*t)@(p.mu-p.stationary_mean)
    numerical=[quad(lambda t:m(t)[i],0,T,epsabs=1e-12)[0] for i in range(2)]
    np.testing.assert_allclose(expected_integrated_intensity(p,T),numerical,rtol=2e-12)


def test_poisson_no_excitation_integrated_counts():
    p=HawkesParameters([.7,.5],np.zeros((2,2)),1.5)
    np.testing.assert_allclose(expected_integrated_intensity(p,4.7),4.7*p.mu)
    assert risk_neutral_reference(p,4.7,k=(2,2)) == pytest.approx(4.7*p.mu.sum()/ (2*np.e))


def test_initial_intensity_affects_analytical_expected_counts():
    p=sample()
    a=expected_integrated_intensity(p,3)
    b=expected_integrated_intensity(p,3,initial=p.mu+np.array([1.0,.6]))
    assert (b>a).all()


def test_poisson_euler_converges_to_independent_reference():
    ref_q,ref=poisson_hjb_reference(Q=3,T=1.2)
    errors=[]
    for N in (20,40,80,160):
        q,V=poisson_euler(3,1.2,N)
        assert np.array_equal(q,ref_q)
        errors.append(float(np.max(np.abs(V-ref))))
    assert all(x>y for x,y in zip(errors,errors[1:])),errors
    assert errors[0]/errors[-1]>6
    assert errors[-1]<0.01


def test_poisson_penalty_drives_inventory_aware_quotes():
    q,V=poisson_hjb_reference(Q=3,T=1.1,terminal_penalty=.25,risk=.2)
    # Long inventory should discourage bid fills and encourage ask fills.
    i=4  # q=+1, with Q=3
    bid=optimal_quote(V[i+1]-V[i],2.0)
    ask=optimal_quote(V[i-1]-V[i],2.3)
    assert bid>ask


def test_poisson_boundary_disables_forbidden_fills():
    y=np.array([-1.,-.1,.3,-.1,-1.])
    r=poisson_inventory_rhs(y,(0,0),(2,2),.1)
    q=np.arange(-2,3)
    np.testing.assert_allclose(r,-.1*q*q)
