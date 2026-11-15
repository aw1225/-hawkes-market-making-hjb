"""Independent high precision checks of scalar directed gains and count super-solutions."""
import math
import numpy as np
import pytest
from decimal import Decimal
from scipy.stats import poisson
import mpmath as mp
from hawkes_mm.process import HawkesParameters
from hawkes_mm.phase10d_rounding import rounded_gain_affines
from hawkes_mm.phase10d_multitype import (
    _get_supersolution,type_count_chernoff,precompute_tilts,table_tail,
    union_type_tail)
from hawkes_mm.hawkes_tail_certificate import generalized_poisson_tail


def _mpfloat(x):
    return mp.mpf(str(Decimal.from_float(float(x))))


def test_outward_scalar_gain_affines_enclose_high_precision_g():
    rng=np.random.default_rng(3341)
    with mp.workdps(95):
        for _ in range(75):
            lo=float(rng.uniform(-4,1.));hi=lo+float(rng.uniform(.001,2.))
            k=float(rng.uniform(.5,4.))
            bounds=rounded_gain_affines(lo,hi,k)
            lk,hk=_mpfloat(lo),_mpfloat(hi);kk=_mpfloat(k)
            slo,blo,sup,bup=map(_mpfloat,[bounds.lower_slope,bounds.lower_intercept,
                                            bounds.upper_slope,bounds.upper_intercept])
            for n in range(21):
                dd=lk+(hk-lk)*n/20
                gain=dd if dd*kk>=1 else mp.exp(kk*dd-1)/kk
                assert slo*dd+blo<=gain
                assert gain<=sup*dd+bup


def test_outward_gain_rejects_invalid_input():
    for args in ((1.,0.,2.),(-1.,1.,0.),(0.,math.nan,2.)):
        with pytest.raises(ValueError):rounded_gain_affines(*args)


def test_multitype_exponential_moment_supersolution_satisfies_inequality():
    p=HawkesParameters(np.array([.7,.5]),np.array([[.30,.04],[.08,.32]]),1.3)
    K=p.A/p.beta
    for mark in (0,1):
        w=np.eye(2)[mark]
        for s in (.01,.03,.07,.12):
            v=_get_supersolution(K,w,s)
            assert v is not None
            # Independent high-precision computation verifies an honest
            # SUPERsolution, rather than the lower iterates of a fixed point.
            with mp.workdps(70):
                for j in (0,1):
                    right=mp.exp(_mpfloat(s)*_mpfloat(w[j])+sum(
                        _mpfloat(K[i,j])*(_mpfloat(v[i])-1) for i in (0,1)))
                    assert _mpfloat(v[j])>=right


def test_poisson_mark_count_chernoff_bounds_exact_tail():
    p=HawkesParameters(np.array([1.2,.7]),np.zeros((2,2)),1.3)
    for mark in (0,1):
        for k in (1,2,3,4,5,9):
            cert=type_count_chernoff(p,1.3,mark,k)
            actual=poisson.sf(k-1,p.mu[mark]*1.3)
            assert cert.bound+1e-12>=actual
    assert type_count_chernoff(p,0.,0,3).bound==0.


def test_tabulated_type_tail_matches_uncached_implementation():
    p=HawkesParameters(np.array([1.05,.9]),np.array([[.48,.13],[.10,.42]]),1.3)
    tab=precompute_tilts(p)
    for mark in (0,1):
        for k in (2,4,8,12):
            old=type_count_chernoff(p,1.4,mark,k).bound
            assert table_tail(tab,1.4,mark,k)==pytest.approx(old)
    assert 0<=union_type_tail(p,1.4,10)<=1


def test_multitype_residual_weighting_is_a_bound_not_implied_tighter():
    from hawkes_mm.phase10d_bernstein import certify_stopped_bernstein
    from hawkes_mm.hawkes_hjb import HJBConfig,HawkesHJB
    p=HawkesParameters(np.array([.72,.51]),np.array([[.28,.08],[.06,.21]]),1.5)
    c=HJBConfig(process=p,T=.6,Q=1,k=(2.,2.2),ell=.11,risk=.05,
                nx=4,ny=4,caps=(3.,3.),steps=8,boundary='lower',price_jumps=(-.12,.11))
    h=HawkesHJB(c);_,U=h.solve(record=True)
    total=certify_stopped_bernstein(h,U,weight_mode='total').result
    typed=certify_stopped_bernstein(h,U,weight_mode='multitype').result
    for r in (total,typed):
        assert r.exogenous_lower_padding>=0 and r.exogenous_upper_padding>=0
        assert r.exogenous_lower_padding<=r.lower_padding+1e-8
        assert r.exogenous_upper_padding<=r.upper_padding+1e-8


def test_branching_tail_total_is_not_always_improved_by_typed_union():
    p=HawkesParameters(np.array([1.05,.9]),np.array([[.48,.13],[.10,.42]]),1.3)
    a=1.4*sum(p.mu);c=max(np.sum(p.A,axis=0)/p.beta)
    # The two bounds answer DIFFERENT probability questions; this is a
    # methodological guard against incorrectly treating one as the other.
    tail=generalized_poisson_tail(a,c,4)
    typed=union_type_tail(p,1.4,4)
    assert tail<typed
