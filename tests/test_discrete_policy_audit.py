"""Independent finite-grid fixed-policy audit (Phase 10)."""
from dataclasses import replace
import numpy as np
import pytest

from hawkes_mm.process import HawkesParameters
from hawkes_mm.hawkes_hjb import HJBConfig,HawkesHJB
from hawkes_mm.discrete_policy_audit import (
    fixed_policy_step,discrete_optimal_policy,project_policy,certify_discrete_policy)


def config(*, A=((.25,.07),(.10,.18)), **overrides):
    d=dict(process=HawkesParameters(np.array([.8,.65]),np.array(A),1.5),
      T=.7,Q=2,k=(2.1,2.3),ell=.14,risk=.06,
      nx=11,ny=11,caps=(3.5,3.5),steps=30,boundary='lower',
      price_jumps=(-.18,.14))
    d.update(overrides)
    return HJBConfig(**d)


def test_exact_greedy_policy_value_matches_nonlinear_bellman():
    h=HawkesHJB(config())
    _,hist=h.solve(record=True)
    quotes=discrete_optimal_policy(h,hist)
    report=certify_discrete_policy(h,hist,quotes)
    assert report.dynamic_identity_residual<1e-13
    assert np.max(abs(report.statewise_regret))<2e-12
    assert report.cumulative_sup_gap<2e-12
    assert report.regret_recursion_residual<2e-12


def test_fixed_policy_regret_nonnegative_and_action_gap_certificate():
    h=HawkesHJB(config())
    _,hist=h.solve(record=True)
    quotes=discrete_optimal_policy(h,hist)
    # Deliberately inferior quotes; still feasible.
    quotes[:,0,:-1]=2.8
    quotes[:,1,1:]=2.8
    report=certify_discrete_policy(h,hist,quotes)
    assert report.initial_regret > .002
    assert report.lower_bound_violation<1e-12
    assert report.upper_bound_violation<1e-12
    assert report.initial_regret <= report.cumulative_sup_gap+1e-12
    assert report.regret_recursion_residual<2e-12


def test_cross_grid_projected_policy_regret_is_certified():
    c=config(nx=9,ny=9,steps=30)
    coarse=HawkesHJB(c)
    _,hc=coarse.solve(record=True)
    fine=HawkesHJB(replace(c,nx=19,ny=19,steps=60))
    _,hf=fine.solve(record=True)
    pi=project_policy(coarse,hc,fine)
    assert pi.shape==(fine.c.steps,2,5,19,19)
    report=certify_discrete_policy(fine,hf,pi)
    assert report.initial_regret>=-1e-12
    assert report.upper_bound_violation<1e-12
    assert report.lower_bound_violation<1e-12
    assert report.initial_regret<=report.cumulative_sup_gap+1e-12


def test_single_step_matrix_reward_identity_at_zero_inventory():
    c=config(A=((0.,0.),(0.,0.)),steps=1,T=.1,Q=1,ell=.23,risk=.11)
    h=HawkesHJB(c)
    V=-c.ell*c.q[:,None,None]**2*np.ones((1,c.nx,c.ny))
    quotes=np.full((2,3,c.nx,c.ny),np.nan)
    quotes[0,:-1]=.72
    quotes[1,1:]=.43
    val=fixed_policy_step(h,V,0.,quotes)[1,0,0]
    expected=sum(c.T*c.process.mu[r]*np.exp(-c.k[r]*off)*
                 (off + (c.price_jumps[0] if r==0 else -c.price_jumps[1])-c.ell)
                 for r,off in enumerate((.72,.43)))
    assert abs(val-expected)<1e-13


def test_zero_order_rate_any_policy_equal_no_trade_reference():
    c=config(A=((0.,0.),(0.,0.)),process=HawkesParameters(np.zeros(2),np.zeros((2,2)),1.4))
    h=HawkesHJB(c)
    _,hist=h.solve(record=True)
    quotes=discrete_optimal_policy(h,hist)
    quotes[:,0,:-1]=2.
    quotes[:,1,1:]=0.
    report=certify_discrete_policy(h,hist,quotes)
    # The grid includes hypothetical positive intensities even though the
    # true zero-intensity initial state never reaches them.
    assert abs(report.initial_regret)<1e-12


def test_projected_same_grid_is_greedy():
    h=HawkesHJB(config())
    _,history=h.solve(record=True)
    projected=project_policy(h,history,h)
    own=discrete_optimal_policy(h,history)
    assert np.nanmax(abs(projected-own))<1e-12


def test_enabled_invalid_quotes_rejected():
    h=HawkesHJB(config())
    V=h.solve()
    quotes=np.ones((2,5,h.c.nx,h.c.ny))
    quotes[0,0,0,0]=-1
    with pytest.raises(ValueError,match='nonnegative'):
        fixed_policy_step(h,V,0,quotes)
    quotes[0,0,0,0]=np.nan
    with pytest.raises(ValueError,match='finite'):
        fixed_policy_step(h,V,0,quotes)


def test_config_mismatch_is_rejected():
    c=config()
    h=HawkesHJB(c)
    _,history=h.solve(record=True)
    different=HawkesHJB(replace(c,k=(2.1,2.9)))
    with pytest.raises(ValueError,match='must match'):
        project_policy(h,history,different)


def test_upper_closure_cross_grid_policy_regret():
    c=config(boundary='upper', nx=9,ny=9,steps=30)
    coarse=HawkesHJB(c)
    _,hc=coarse.solve(record=True)
    fine=HawkesHJB(replace(c,nx=13,ny=13,steps=60))
    _,hf=fine.solve(record=True)
    r=certify_discrete_policy(fine,hf,project_policy(coarse,hc,fine))
    assert r.lower_bound_violation<2e-12
    assert r.upper_bound_violation<2e-12


def test_adverse_sign_control_matters():
    c=config(steps=20,nx=9,ny=9)
    h=HawkesHJB(c)
    _,hs=h.solve(record=True)
    bad=discrete_optimal_policy(h,hs)
    bad[:,0,:-1]=np.maximum(0,bad[:,0,:-1]-.12)
    bad[:,1,1:]=np.maximum(0,bad[:,1,1:]-.12)
    a=certify_discrete_policy(h,hs,bad)
    assert a.initial_regret>0


def test_truncated_policy_shape_is_rejected():
    h=HawkesHJB(config())
    _,history=h.solve(record=True)
    pi=discrete_optimal_policy(h,history)
    with pytest.raises(ValueError):
        certify_discrete_policy(h,history,pi[:-1])


def test_fixed_policy_linear_part_is_monotone():
    h=HawkesHJB(config())
    _,hist=h.solve(record=True)
    quotes=discrete_optimal_policy(h,hist)[5]
    rng=np.random.default_rng(2026)
    A=rng.normal(size=hist.shape[1:])
    B=A+rng.uniform(0,1,size=A.shape)
    assert np.min(fixed_policy_step(h,B,.1,quotes)-fixed_policy_step(h,A,.1,quotes))>=-1e-12


def test_time_interpolation_between_coarse_and_fine_steps():
    c=config(nx=9,ny=9,steps=20)
    h=HawkesHJB(c)
    _,history=h.solve(record=True)
    fine=HawkesHJB(replace(c,steps=37,nx=19,ny=19))
    _,fh=fine.solve(record=True)
    pi=project_policy(h,history,fine)
    r=certify_discrete_policy(fine,fh,pi)
    assert r.lower_bound_violation<1e-12
    assert r.upper_bound_violation<1e-12
    assert r.regret_recursion_residual<1e-12


def test_poisson_adverse_reference_exhibits_first_order_time_error():
    from hawkes_mm.adverse_selection import poisson_adverse_history
    p=HawkesParameters(np.array([.8,.65]),np.zeros((2,2)),1.5)
    c=config(process=p,nx=5,ny=5,steps=40,T=.7,caps=(3.5,3.5))
    exact=poisson_adverse_history(c.T,c.Q,c.k,c.ell,c.risk,
            c.price_jumps,c.process.mu,steps=40)[-1,c.Q]
    errors=[]
    for n in (40,80,160):
        hh=HawkesHJB(replace(c,steps=n))
        errors.append(abs(hh.value_at_initial(hh.solve())-exact))
    assert errors[0]>errors[1]>errors[2]>0
    assert 1.8<errors[0]/errors[1]<2.2
    assert 1.8<errors[1]/errors[2]<2.2
