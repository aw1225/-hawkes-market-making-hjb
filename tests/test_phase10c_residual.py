"""Phase 10C: independent checks on residual enclosures and counterexamples."""
from dataclasses import replace
import numpy as np
import pytest
from hawkes_mm.process import HawkesParameters
from hawkes_mm.hawkes_hjb import HJBConfig,HawkesHJB
from hawkes_mm.hawkes_tail_certificate import certify_continuous_exit
from hawkes_mm.phase10c_residual import (
    certify_stopped_hawkes, certify_poisson_ode, combine_with_exit_bound,
    _prism_range, _prod_interval)
from hawkes_mm.benchmarks import poisson_inventory_rhs, poisson_hjb_reference,optimal_gain


def config(Q=1,steps=14,n=5):
    return HJBConfig(
        process=HawkesParameters(np.array([.72,.51]),np.array([[.28,.08],[.06,.21]]),1.5),
        T=.6,Q=Q,k=(2.,2.2),ell=.11,risk=.05,nx=n,ny=n,
        caps=(3.,3.),steps=steps,boundary='lower',price_jumps=(-.12,.11))


def _interpolate(Us, h, t, lam, q):
    c=h.c;dt=c.T/c.steps
    index=min(int(t/dt),c.steps-1)
    alpha=(t-index*dt)/dt
    ui=(1-alpha)*Us[index]+alpha*Us[index+1]
    x=h.x;y=h.y
    i=int(np.clip(np.searchsorted(x,lam[0],side='right')-1,0,len(x)-2))
    j=int(np.clip(np.searchsorted(y,lam[1],side='right')-1,0,len(y)-2))
    a=(lam[0]-x[i])/(x[i+1]-x[i]);b=(lam[1]-y[j])/(y[j+1]-y[j])
    qix=q+c.Q;Z=ui[qix]
    out=(1-a)*(1-b)*Z[i,j]+a*(1-b)*Z[i+1,j]+(1-a)*b*Z[i,j+1]+a*b*Z[i+1,j+1]
    return float(out)


def _direct_residual(Us,h,t,lam,q):
    """Independently evaluate exact CONTINUOUS generator on interpolated candidate."""
    c=h.c;dt=c.T/c.steps
    idx=min(int(t/dt),c.steps-1);alpha=(t-idx*dt)/dt
    u=(1-alpha)*Us[idx]+alpha*Us[idx+1]
    x=h.x;y=h.y
    i=int(np.clip(np.searchsorted(x,lam[0],side='right')-1,0,len(x)-2))
    j=int(np.clip(np.searchsorted(y,lam[1],side='right')-1,0,len(y)-2))
    a=(lam[0]-x[i])/(x[i+1]-x[i]);b=(lam[1]-y[j])/(y[j+1]-y[j])
    qi=q+c.Q
    def I(Z):return (1-a)*(1-b)*Z[i,j]+a*(1-b)*Z[i+1,j]+(1-a)*b*Z[i,j+1]+a*b*Z[i+1,j+1]
    u0=I(u[qi]);uder=I((Us[idx+1,qi]-Us[idx,qi])/dt)
    ux=((1-b)*(u[qi,i+1,j]-u[qi,i,j])+b*(u[qi,i+1,j+1]-u[qi,i,j+1]))/(x[i+1]-x[i])
    uy=((1-a)*(u[qi,i,j+1]-u[qi,i,j])+a*(u[qi,i+1,j+1]-u[qi,i+1,j]))/(y[j+1]-y[j])
    f=-c.process.beta*sum((lam-c.process.mu)*np.array([ux,uy]))-c.risk*q*q
    for r,dq in ((0,1),(1,-1)):
        postlam=lam+c.process.A[:,r]
        def future(qj):
            if postlam[0]>x[-1] or postlam[1]>y[-1]:
                return -(c.ell+c.risk*t)*qj*qj
            return _interpolate(Us,h,t,postlam,qj)
        val=future(q)
        event=val-u0
        if -c.Q<=q+dq<=c.Q:
            event+=optimal_gain(future(q+dq)-val+dq*c.price_jumps[r],c.k[r])
        f+=lam[r]*event
    return float(uder-f)


def test_interval_multiplication_brackets_random_products():
    rng=np.random.default_rng(19)
    for _ in range(100):
        aa=sorted(rng.normal(size=2));bb=sorted(rng.normal(size=2))
        lo,hi=_prod_interval(aa,bb)
        assert lo-1e-14<=rng.uniform(*aa)*rng.uniform(*bb)<=hi+1e-14


def test_poisson_reference_always_inside_enclosure():
    Q=2;T=.8;mu=(.9,.7);k=(2.,2.2);ell=.1;risk=.06
    exact=poisson_hjb_reference(Q,T,mu,k,ell,risk)[1][Q]
    for n in (16,32,64,128):
        q=np.arange(-Q,Q+1);h=[-ell*q.astype(float)**2];dt=T/n
        for j in range(n):h.append(h[-1]+dt*poisson_inventory_rhs(h[-1],mu,k,risk))
        c=certify_poisson_ode(Q,T,mu,k,ell,risk,np.asarray(h),quadrature_subdiv=5)
        assert c.continuous_stopped_lower-1e-12<=exact<=c.continuous_stopped_upper+1e-12


def test_poisson_certificate_tightens_under_time_refinement():
    Q=2;T=.8;mu=(.9,.7);k=(2.,2.2);ell=.1;risk=.06
    widths=[]
    for n in (24,48,96):
        q=np.arange(-Q,Q+1);h=[-ell*q.astype(float)**2];dt=T/n
        for j in range(n):h.append(h[-1]+dt*poisson_inventory_rhs(h[-1],mu,k,risk))
        c=certify_poisson_ode(Q,T,mu,k,ell,risk,np.asarray(h),quadrature_subdiv=4)
        widths.append(c.continuous_stopped_upper-c.continuous_stopped_lower)
    assert widths[1]<.55*widths[0] and widths[2]<.55*widths[1]


def test_poisson_residual_quadrature_subdivision_tightens():
    Q=2;T=.8;mu=(.9,.7);k=(2.,2.2);ell=.1;risk=.06;n=24
    q=np.arange(-Q,Q+1);h=[-ell*q.astype(float)**2];dt=T/n
    for j in range(n):h.append(h[-1]+dt*poisson_inventory_rhs(h[-1],mu,k,risk))
    c1=certify_poisson_ode(Q,T,mu,k,ell,risk,np.asarray(h),quadrature_subdiv=1)
    c10=certify_poisson_ode(Q,T,mu,k,ell,risk,np.asarray(h),quadrature_subdiv=10)
    assert c10.upper_padding+c10.lower_padding < c1.upper_padding+c1.lower_padding


def test_hawkes_zero_inventory_has_exact_continuum_value():
    h=HawkesHJB(config(Q=0))
    _,history=h.solve(record=True)
    r=certify_stopped_hawkes(h,history)
    assert abs(r.continuous_stopped_lower)<1e-13
    assert abs(r.continuous_stopped_upper)<1e-13


def test_hawkes_residual_prism_contains_independent_random_point_residuals():
    h=HawkesHJB(config(Q=1,n=5,steps=14));_,history=h.solve(record=True)
    rng=np.random.default_rng(1995);dt=h.c.T/h.c.steps
    for _ in range(160):
        j=int(rng.integers(h.c.steps));i=int(rng.integers(h.c.nx-1));k=int(rng.integers(h.c.ny-1))
        qi=int(rng.integers(2*h.c.Q+1))
        xlo=h.x[i];xhi=h.x[i+1];ylo=h.y[k];yhi=h.y[k+1]
        lo,hi=_prism_range(history[j:j+2],h,i,k,xlo,xhi,ylo,yhi,j*dt,(j+1)*dt,qi)
        lam=np.array([rng.uniform(xlo,xhi),rng.uniform(ylo,yhi)])
        t=(j+rng.uniform(.02,.98))*dt
        residual=_direct_residual(history,h,t,lam,qi-h.c.Q)
        assert lo-3e-11<=residual<=hi+3e-11,(lo,residual,hi)


def test_hawkes_enclosure_shrinks_under_spatial_subdivision():
    h=HawkesHJB(config());_,history=h.solve(record=True)
    a=certify_stopped_hawkes(h,history,subdiv=1)
    b=certify_stopped_hawkes(h,history,subdiv=2)
    assert b.upper_padding<=a.upper_padding+1e-10
    assert b.lower_padding<=a.lower_padding+1e-10


def test_combined_unbounded_model_interval_grows_by_exit_allowance():
    h=HawkesHJB(config());_,history=h.solve(record=True)
    s=certify_stopped_hawkes(h,history,subdiv=1)
    e=certify_continuous_exit(h.c)
    combined=combine_with_exit_bound(s,e)
    assert combined.unbounded_lower==s.continuous_stopped_lower
    assert combined.unbounded_upper==pytest.approx(s.continuous_stopped_upper+e.truncation_regret_upper)


def test_rejects_upper_boundary_as_exact_stopping_continuation():
    h=HawkesHJB(replace(config(),boundary='upper'));_,hist=h.solve(record=True)
    with pytest.raises(ValueError,match='stopped'):certify_stopped_hawkes(h,hist)


def test_rejects_nonterminal_history():
    h=HawkesHJB(config());_,hist=h.solve(record=True);hist[0,0]+=0.01
    with pytest.raises(ValueError,match='terminal'):certify_stopped_hawkes(h,hist)


def test_poisson_all_initial_inventories_enclosed():
    Q=2;T=.8;mu=(.9,.7);k=(2.,2.2);ell=.1;risk=.06;n=64
    q=np.arange(-Q,Q+1);hist=[-ell*q.astype(float)**2];dt=T/n
    for j in range(n):hist.append(hist[-1]+dt*poisson_inventory_rhs(hist[-1],mu,k,risk))
    exact=poisson_hjb_reference(Q,T,mu,k,ell,risk)[1]
    for inv in range(-Q,Q+1):
        res=certify_poisson_ode(Q,T,mu,k,ell,risk,np.asarray(hist),inventory=inv)
        assert res.continuous_stopped_lower-1e-12<=exact[inv+Q]<=res.continuous_stopped_upper+1e-12


def test_poisson_adverse_selection_against_independent_solve_ivp():
    from scipy.integrate import solve_ivp
    Q=2;T=1.1;mu=(.9,.7);k=(2.,2.2);ell=.1;risk=.06;n=90
    q=np.arange(-Q,Q+1);initial=-ell*q.astype(float)**2;cost=(-.2,.15)
    def f(t,v):
        rhs=-risk*q.astype(float)**2
        rhs[:-1]+=mu[0]*optimal_gain(v[1:]-v[:-1]+cost[0],k[0])
        rhs[1:]+=mu[1]*optimal_gain(v[:-1]-v[1:]-cost[1],k[1])
        return rhs
    exact=solve_ivp(f,(0,T),initial,method='DOP853',rtol=2e-12,atol=2e-13).y[:,-1]
    hist=[initial];dt=T/n
    for j in range(n):hist.append(hist[-1]+dt*f(j*dt,hist[-1]))
    for inv in (-2,0,2):
        r=certify_poisson_ode(Q,T,mu,k,ell,risk,np.asarray(hist),inventory=inv,price_jumps=cost)
        assert r.continuous_stopped_lower<=exact[inv+Q]<=r.continuous_stopped_upper


def test_exogenous_count_weighted_residual_improves_global_enclosure():
    h=HawkesHJB(config());_,history=h.solve(record=True)
    r=certify_stopped_hawkes(h,history,subdiv=1,exogenous_weighting=True)
    assert 0<=r.exogenous_lower_padding<=r.lower_padding+1e-10
    assert 0<=r.exogenous_upper_padding<=r.upper_padding+1e-10
    assert (r.exogenous_lower_padding+r.exogenous_upper_padding <
            r.lower_padding+r.upper_padding)


def test_exogenous_weighting_respects_no_trading_exact_case():
    h=HawkesHJB(config(Q=0));_,history=h.solve(record=True)
    r=certify_stopped_hawkes(h,history,exogenous_weighting=True)
    assert abs(r.exogenous_lower_padding)<1e-13
    assert abs(r.exogenous_upper_padding)<1e-13


def test_full_continuous_certificate_stays_within_simple_analytic_envelopes():
    from hawkes_mm.phase10c_residual import certify_full_continuous_model
    h=HawkesHJB(config());_,history=h.solve(record=True)
    cert=certify_full_continuous_model(h,history,subdiv=1)
    assert cert.intersected_unbounded_lower >=cert.feasible_no_fill_lower
    assert cert.intersected_unbounded_upper<=cert.risk_free_expected_spread_upper
    assert cert.raw_unbounded_lower<=cert.raw_unbounded_upper
    assert cert.continuous_exit_bound.truncation_regret_upper>=0


def test_full_certificate_continuous_greedy_policy_regret_formula():
    from hawkes_mm.phase10c_residual import certify_full_continuous_model
    h=HawkesHJB(config());_,history=h.solve(record=True)
    c=certify_full_continuous_model(h,history)
    expected=(c.stopped.exogenous_lower_padding+c.stopped.exogenous_upper_padding+
              c.continuous_exit_bound.truncation_regret_upper)
    assert c.continuous_greedy_stopped_policy_regret_upper==pytest.approx(expected)


def test_reject_exogenous_branching_weights_for_nonbaseline_start():
    h=HawkesHJB(config());_,history=h.solve(record=True)
    with pytest.raises(ValueError,match='lambda_initial=mu'):
        certify_stopped_hawkes(h,history,initial=h.c.process.mu+.2,exogenous_weighting=True)
