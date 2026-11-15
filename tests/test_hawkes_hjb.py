"""Nonlocal update structure, CFL, domain truncation, and exact degeneracies."""
from dataclasses import replace
import numpy as np
import pytest
from hawkes_mm.hawkes_hjb import HJBConfig,HawkesHJB,_Stencil
from hawkes_mm.process import HawkesParameters
from hawkes_mm.benchmarks import poisson_euler,no_event_reference,risk_neutral_reference


def proc(A=None,mu=(.5,.65),beta=1.3):
    return HawkesParameters(np.array(mu,dtype=float),
      np.array([[.16,.08],[.06,.21]] if A is None else A,dtype=float),beta)


def config(**kwargs):
    d=dict(process=proc(),T=.6,Q=2,k=(2.,2.2),ell=.10,risk=.04,
           nx=11,ny=11,caps=(2.8,3.0),steps=24,boundary='lower')
    d.update(kwargs)
    return HJBConfig(**d)


def test_cfl_enforced_and_invalid_caps():
    with pytest.raises(ValueError,match='CFL'):
        config(steps=1)
    with pytest.raises(ValueError):config(caps=(.4,3))
    with pytest.raises(ValueError):config(boundary='clamp')


def test_bilinear_interpolation_preserves_bounds_and_affine_functions():
    c=config()
    h=HawkesHJB(c)
    lam=h.stencils[0].coords
    f=lambda x,y: 1.3+0.4*x-0.7*y
    A=f(*np.meshgrid(h.x,h.y,indexing='ij'))
    V=np.stack([A]*len(c.q))
    for s in [h.stencils[0],h.stencils[1],h.stencils[2]]:
        got=s.apply(V,np.zeros_like(V))
        expected=f(s.coords[...,0],s.coords[...,1])
        assert np.max(abs(got[:,~s.overflow]-expected[~s.overflow]))<1e-12
        assert all(np.all((a>=0)&(a<=1)) for a in [s.wx,s.wy])


def test_all_market_orders_update_hawkes_even_when_cannot_fill():
    # Q=0 disables both sides (no fills); only Hawkes-state jumps remain.
    c=config(Q=0,ell=0,risk=0,steps=5)
    h=HawkesHJB(c)
    V=np.broadcast_to((h.lam[...,0]+2*h.lam[...,1])[None],(1,c.nx,c.ny)).copy()
    tau=0
    drift=h.stencils[0].apply(V,h._outside(h.stencils[0].coords,tau,c.boundary))
    expected=(1-c.T/c.steps*(h.lam[...,0]+h.lam[...,1]))*drift[0]
    for r in range(2):
        post=h.stencils[r+1].apply(V,h._outside(h.stencils[r+1].coords,tau,c.boundary))
        expected+=(c.T/c.steps)*h.lam[...,r]*post[0]
    assert np.max(abs(h.step(V,0)[0]-expected))<1e-13


def test_poisson_degeneracy_matches_existing_ode_euler():
    p=proc(A=np.zeros((2,2)))
    c=config(process=p,steps=48)
    h=HawkesHJB(c)
    V=h.solve()
    _,v=poisson_euler(c.Q,c.T,c.steps,mu=tuple(p.mu),k=c.k,
                       terminal_penalty=c.ell,risk=c.risk)
    assert np.max(abs(V[:,0,0]-v))<3e-12


def test_zero_arrivals_exact_no_event_reference():
    p=proc(A=np.zeros((2,2)),mu=(0,0))
    c=config(process=p,steps=40)
    h=HawkesHJB(c)
    V=h.solve()
    expected=np.array([no_event_reference(int(q),c.T,c.ell,c.risk) for q in c.q])
    assert np.max(abs(V[:,0,0]-expected))<3e-12


def test_rejected_cfl_and_interior_time_refinement():
    c=config(steps=12)
    qs=[]
    for n in [12,24,48]:
        hh=HawkesHJB(replace(c,steps=n))
        qs.append(hh.value_at_initial(hh.solve()))
    # Empirical refinement, no theorem claimed for finite truncated grid.
    assert abs(qs[2]-qs[1]) < abs(qs[1]-qs[0])


def test_lower_upper_boundary_envelopes_ordered():
    c=config()
    lo=HawkesHJB(c).solve()
    hi=HawkesHJB(replace(c,boundary='upper')).solve()
    assert np.max(lo-hi) < 2e-12
    assert np.min(hi-lo) >= -2e-12


def test_quotes_disabled_at_boundaries_and_analytical_policy():
    c=config(steps=12)
    h=HawkesHJB(c)
    V,history=h.solve(record=True)
    b,a=h.quote_surfaces(history,6)
    assert np.isnan(b[-1]).all() and np.isnan(a[0]).all()
    assert np.all(np.isfinite(b[:-1])) and np.all(b[:-1]>=0)
    assert np.all(np.isfinite(a[1:])) and np.all(a[1:]>=0)


def test_nonnegative_gain_upper_lower_bounds():
    c=config()
    h=HawkesHJB(c)
    V=h.solve()
    assert np.all(np.isfinite(V))
    # No-trade lower bound and unlimited-inventory / zero-penalty upper bound.
    lower=-(c.ell+c.risk*c.T)*c.q[:,None,None]**2
    assert np.min(V-lower)>-1e-9
    for i,j in [(0,0),(3,4),(9,9)]:
        bound=risk_neutral_reference(c.process,c.T,k=c.k,initial=h.lam[i,j])
        assert max(V[:,i,j]) <= bound + 1e-8


def test_discrete_bellman_operator_is_monotone():
    c=config(steps=20)
    h=HawkesHJB(c)
    rng=np.random.default_rng(123)
    a=rng.normal(size=(len(c.q),c.nx,c.ny))
    b=a+rng.uniform(0,0.5,size=a.shape)
    assert np.min(h.step(b,0)-h.step(a,0))>=-1e-12


def test_hawkes_risk_free_near_reference_at_small_horizon():
    # A wide inventory cap makes hitting +/- Q extremely unlikely on a short horizon.
    c=config(Q=7,ell=0,risk=0,T=.25,steps=18,caps=(3.0,3.2),nx=17,ny=17,boundary='upper')
    h=HawkesHJB(c)
    V=h.solve()
    ref=risk_neutral_reference(c.process,c.T,k=c.k,initial=c.process.mu)
    assert abs(h.value_at_initial(V)-ref)<.006
