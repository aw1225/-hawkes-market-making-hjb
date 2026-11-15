"""Phase 10B: analytic continuous Hawkes tail and finite-grid occupation tests."""
from dataclasses import replace
import math
import numpy as np
import pytest
from scipy.integrate import quad_vec
from scipy.linalg import expm

from hawkes_mm.process import HawkesParameters
from hawkes_mm.hawkes_hjb import HawkesHJB,HJBConfig
from hawkes_mm.discrete_policy_audit import (
    certify_discrete_policy,discrete_optimal_policy,project_policy)
from hawkes_mm.hawkes_tail_certificate import (
    generalized_poisson_tail,conditional_mean_event_counts,certify_continuous_exit)
from hawkes_mm.occupancy_regret import certify_occupation_regret


def cfg(**kw):
    c=dict(process=HawkesParameters(np.array([1.05,.9]),np.array([[.48,.13],[.10,.42]]),1.3),
           T=.7,Q=2,k=(2.1,2.2),ell=.09,risk=.038,
           nx=9,ny=9,caps=(5.,5.),steps=30,boundary='lower',price_jumps=(-.34,.30))
    c.update(kw)
    return HJBConfig(**c)


def test_generalized_poisson_one_and_two_tail_probabilities():
    a,c=.9,.31
    assert np.isclose(generalized_poisson_tail(a,c,1),-math.expm1(-a),atol=1e-15)
    p0=math.exp(-a);p1=a*math.exp(-a-c)
    assert np.isclose(generalized_poisson_tail(a,c,2),1-p0-p1,atol=2e-15)


def test_generalized_poisson_pure_poisson_limit():
    from scipy.stats import poisson
    a=2.7
    for k in (1,2,8,20):
        assert np.isclose(generalized_poisson_tail(a,0.,k),poisson.sf(k-1,a),atol=2e-13)


def test_generalized_poisson_tail_decreases_with_required_arrivals():
    vals=[generalized_poisson_tail(2.73,.44615,k) for k in range(1,26)]
    assert all(a>=b for a,b in zip(vals,vals[1:]))
    assert vals[-1]>=0


def test_generalized_poisson_invalid_parameters_rejected():
    for a,c,k in ((1,1.,4),(-1,.4,4),(1,-.01,4),(1,.4,0)):
        with pytest.raises(ValueError): generalized_poisson_tail(a,c,k)


def test_mean_event_counts_against_independent_matrix_quadrature():
    c=cfg()
    lam=np.array([4.1,4.8]);M=c.process.A-c.process.beta*np.eye(2)
    direct,_=quad_vec(lambda t: c.process.stationary_mean+expm(M*t)@(lam-c.process.stationary_mean),0,c.T,
                      epsabs=1e-12,epsrel=1e-12)
    np.testing.assert_allclose(conditional_mean_event_counts(c,lam),direct,rtol=1e-12,atol=2e-14)


def test_exact_no_excitation_no_exit():
    c=cfg(process=HawkesParameters(np.array([1.05,.9]),np.zeros((2,2)),1.3))
    bound=certify_continuous_exit(c)
    assert bound.required_total_events is None
    assert bound.exit_probability_upper==0 and bound.truncation_regret_upper==0


def test_continuous_exit_certificate_positive_and_declared_scope():
    c=cfg()
    b=certify_continuous_exit(c)
    assert b.immigrants_mean==pytest.approx(sum(c.process.mu)*c.T)
    assert b.required_total_events>=1
    assert 0<b.exit_probability_upper<1
    assert b.truncation_regret_upper>=0
    assert 'not a bound on discretised' in b.scope


def test_no_misapplication_when_column_sum_exceeds_one_but_stable():
    # Spectral radius is <1, yet column sum is >1. The Borel envelope used here is invalid.
    p=HawkesParameters(np.array([.8,.9]),np.array([[0.,2.],[0.,0.]]),1.)
    c=cfg(process=p,caps=(5.,5.))
    with pytest.raises(ValueError,match='column-sum'):
        certify_continuous_exit(c)


def test_exit_event_threshold_from_row_amplitudes():
    c=cfg(caps=(8.5,8.5),T=1.4,steps=280)
    b=certify_continuous_exit(c)
    assert b.required_total_events==16


def test_occupation_weighting_matches_direct_policy_regret():
    h=HawkesHJB(cfg())
    _,hist=h.solve(record=True)
    quote=discrete_optimal_policy(h,hist)
    quote[:,0,:-1]=np.maximum(0.,quote[:,0,:-1]-.18)
    quote[:,1,1:]+=0.11
    direct=certify_discrete_policy(h,hist,quote)
    occ=certify_occupation_regret(h,hist,quote)
    assert abs(occ.occupancy_weighted_regret-direct.initial_regret)<5e-12
    assert occ.min_gap>-2e-12
    assert min(occ.overflow_losses)>-1e-12
    assert 0<=occ.final_surviving_mass<=1.+1e-12
    assert direct.initial_regret<=direct.cumulative_sup_gap+1e-12


def test_occupation_greedy_zero_regret():
    h=HawkesHJB(cfg())
    _,hist=h.solve(record=True)
    occ=certify_occupation_regret(h,hist,discrete_optimal_policy(h,hist))
    assert abs(occ.occupancy_weighted_regret)<2e-12


def test_occupation_initial_non_grid_state_and_inventory():
    h=HawkesHJB(cfg())
    _,hist=h.solve(record=True)
    quotes=discrete_optimal_policy(h,hist)
    quotes[:,0,:-1]=1.5
    quotes[:,1,1:]=2.5
    initial=np.array([2.15,3.12]);q=1
    direct=certify_discrete_policy(h,hist,quotes)
    occ=certify_occupation_regret(h,hist,quotes,initial=initial,inventory=q)
    assert occ.occupancy_weighted_regret==pytest.approx(h.value_at_initial(direct.statewise_regret,initial=initial,inventory=q),abs=2e-12)


def test_occupation_outside_initial_intensity_rejected():
    h=HawkesHJB(cfg())
    _,hist=h.solve(record=True)
    with pytest.raises(ValueError,match='outside'):
        certify_occupation_regret(h,hist,discrete_optimal_policy(h,hist),initial=np.array([6.,1.]))


def test_coarse_to_fine_occupation_is_sharper_than_global_gap():
    coarse=HawkesHJB(cfg(nx=7,ny=7))
    _,histc=coarse.solve(record=True)
    fine=HawkesHJB(replace(coarse.c,nx=13,ny=13,steps=48))
    _,histf=fine.solve(record=True)
    quotes=project_policy(coarse,histc,fine)
    direct=certify_discrete_policy(fine,histf,quotes)
    occ=certify_occupation_regret(fine,histf,quotes)
    assert abs(occ.occupancy_weighted_regret-direct.initial_regret)<5e-12
    assert occ.occupancy_weighted_regret<=direct.cumulative_sup_gap+2e-12


def test_occupation_invalid_history_rejected():
    h=HawkesHJB(cfg())
    _,hist=h.solve(record=True)
    with pytest.raises(ValueError):
        certify_occupation_regret(h,hist[:-1],discrete_optimal_policy(h,hist))
