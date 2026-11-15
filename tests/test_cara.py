"""Native exponential-utility GLFT benchmark, independent nonlinear HJB."""
import numpy as np
import pytest
from scipy.optimize import minimize_scalar
from hawkes_mm.cara import (CARAParameters,glft_matrix,glft_reference,glft_quotes,
                           nonlinear_hjb,nonlinear_euler,cara_gain,cara_analytic_control)

@pytest.mark.parametrize('tau',[0,0.03,0.2,1,2])
def test_native_cara_linear_ode_matches_nonlinear_hjb(tau):
    p=CARAParameters(Q=3,A=.7,k=1.5,gamma=.2,sigma=.3)
    assert np.max(abs(glft_reference(p,tau)-nonlinear_hjb(p,tau)))<1e-10


def test_native_cara_quote_formula_matches_numeric_max():
    p=CARAParameters()
    h=glft_reference(p,1.4)
    b,a=glft_quotes(p,1.4)
    for j in range(-p.Q,p.Q):
        i=j+p.Q; d=h[i+1]-h[i]
        result=minimize_scalar(lambda z:-cara_gain(z,d,p),bounds=(-5,8),method='bounded',options={'xatol':1e-12})
        assert result.success and abs(result.x-b[i])<1e-6
    for j in range(-p.Q+1,p.Q+1):
        i=j+p.Q; d=h[i-1]-h[i]
        result=minimize_scalar(lambda z:-cara_gain(z,d,p),bounds=(-5,8),method='bounded',options={'xatol':1e-12})
        assert abs(result.x-a[i])<1e-6


def test_native_cara_first_order_euler():
    p=CARAParameters(Q=2)
    ref=glft_reference(p,1)
    errs=[np.max(abs(nonlinear_euler(p,1,m)-ref)) for m in [10,20,40,80,160]]
    assert all(errs[i+1]<errs[i] for i in range(len(errs)-1))
    assert 1.7 < errs[-2]/errs[-1] < 2.2


def test_cara_quote_signs_and_limits():
    p=CARAParameters(Q=3)
    b,a=glft_quotes(p,1)
    assert np.isnan(b[-1]) and np.isnan(a[0])
    assert b[4]>b[2] and a[4]<a[2]
    assert np.all(np.isfinite(b[:-1])) and np.all(np.isfinite(a[1:]))
    assert np.allclose(glft_quotes(p,0)[0][:-1],np.log1p(p.gamma/p.k)/p.gamma)


def test_cara_formula_first_order_and_matrix_symmetry():
    p=CARAParameters(Q=2)
    M=glft_matrix(p)
    assert np.allclose(M,M.T)
    for d in [-.4,0,0.8]:
        x=float(cara_analytic_control(d,p))
        step=1e-5
        deriv=(cara_gain(x+step,d,p)-cara_gain(x-step,d,p))/(2*step)
        assert abs(deriv)<1e-8


def test_cara_validation():
    for kwargs in [{'gamma':0},{'k':-1},{'A':0},{'Q':-1},{'sigma':-1}]:
        with pytest.raises(ValueError):CARAParameters(**kwargs)
    with pytest.raises(ValueError):glft_reference(CARAParameters(),-1)
