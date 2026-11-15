"""Adversarial continuous-residual tests for the Phase 10D coupled polynomial bound."""
import numpy as np
import pytest
from dataclasses import replace
from scipy.integrate import solve_ivp
from hawkes_mm.process import HawkesParameters
from hawkes_mm.hawkes_hjb import HJBConfig,HawkesHJB
from hawkes_mm.benchmarks import optimal_gain
from hawkes_mm.phase10c_residual import certify_stopped_hawkes
from hawkes_mm.phase10d_bernstein import (
    _split_axis,_tensor_bernstein_range,_gain_affines,
    _prism_bernstein_bounds,certify_stopped_bernstein)


def example(*, Q=1,n=4,steps=8,A=None):
    if A is None:A=np.array([[.28,.08],[.06,.21]])
    c=HJBConfig(
        process=HawkesParameters(np.array([.72,.51]),np.asarray(A),1.5),
        T=.6,Q=Q,k=(2.,2.2),ell=.11,risk=.05,nx=n,ny=n,
        caps=(3.,3.),steps=steps,boundary='lower',price_jumps=(-.12,.11))
    return HawkesHJB(c)


def direct_residual(U,h,t,lam,q):
    """Independent direct gradient and event-generator calculation.

    This deliberately does NOT use the Bernstein or tangent/secant functions.
    """
    c=h.c; dt=c.T/c.steps;step=min(int(t/dt),c.steps-1)
    u=(t-step*dt)/dt
    x,y=lam
    i=int(np.clip(np.searchsorted(h.x,x,'right')-1,0,c.nx-2))
    j=int(np.clip(np.searchsorted(h.y,y,'right')-1,0,c.ny-2))
    a=(x-h.x[i])/(h.x[i+1]-h.x[i]);b=(y-h.y[j])/(h.y[j+1]-h.y[j])
    Ui=(1-u)*U[step]+u*U[step+1]
    def val(qj,loc):
        if loc[0]>h.x[-1] or loc[1]>h.y[-1]:
            return -(c.ell+c.risk*t)*qj*qj
        ii=int(np.clip(np.searchsorted(h.x,loc[0],'right')-1,0,c.nx-2))
        jj=int(np.clip(np.searchsorted(h.y,loc[1],'right')-1,0,c.ny-2))
        aa=(loc[0]-h.x[ii])/(h.x[ii+1]-h.x[ii]); bb=(loc[1]-h.y[jj])/(h.y[jj+1]-h.y[jj])
        # Construct directly from snapshots, avoiding shared production kernels.
        return sum(((1-u)*U[step,qj+c.Q,ii+dx,jj+dy]+u*U[step+1,qj+c.Q,ii+dx,jj+dy]) *
                   (aa if dx else (1-aa))*(bb if dy else (1-bb))
                   for dx in (0,1) for dy in (0,1))
    V=Ui[q+c.Q]
    def I(Z):return ((1-a)*(1-b)*Z[i,j]+a*(1-b)*Z[i+1,j]+(1-a)*b*Z[i,j+1]+a*b*Z[i+1,j+1])
    du=I((U[step+1,q+c.Q]-U[step,q+c.Q])/dt)
    ux=((1-b)*(V[i+1,j]-V[i,j])+b*(V[i+1,j+1]-V[i,j+1]))/(h.x[i+1]-h.x[i])
    uy=((1-a)*(V[i,j+1]-V[i,j])+a*(V[i+1,j+1]-V[i+1,j]))/(h.y[j+1]-h.y[j])
    f=-c.process.beta*((x-c.process.mu[0])*ux+(y-c.process.mu[1])*uy)-c.risk*q*q
    for r,dq in enumerate((1,-1)):
        dest=lam+c.process.A[:,r]
        p=val(q,dest);ev=p-val(q,lam)
        if abs(q+dq)<=c.Q:
            ev+=optimal_gain(val(q+dq,dest)-p+dq*c.price_jumps[r],c.k[r])
        f+=lam[r]*ev
    return float(du-f)


def test_exact_bernstein_bounds_for_random_polynomials():
    rng=np.random.default_rng(104)
    for _ in range(60):
        coeff=rng.normal(size=(2,3,3))
        def poly(t,x,y):
            return sum(coeff[k,i,j]*t**k*x**i*y**j
                       for k in range(2) for i in range(3) for j in range(3))
        z=np.array([[[poly(t,x,y) for y in (0,.5,1)]
                     for x in (0,.5,1)] for t in (0,1)])
        low,high=_tensor_bernstein_range(z)
        for _ in range(30):
            t,x,y=rng.uniform(size=3)
            assert low-1e-10<=poly(t,x,y)<=high+1e-10


def test_gain_chord_and_tangent_bound_exact_convex_gain():
    rng=np.random.default_rng(41)
    for _ in range(250):
        dlow=float(rng.uniform(-2.,1.)); dhi=dlow+float(rng.uniform(.01,2.))
        k=float(rng.uniform(.3,4))
        (a,b),(c,d)=_gain_affines(dlow,dhi,k)
        for x in np.linspace(dlow,dhi,15):
            g=optimal_gain(x,k)
            assert a*x+b <=g+3e-14
            assert g<=c*x+d+3e-14


def test_shifted_partition_contains_every_target_knot():
    rng=np.random.default_rng(11)
    for _ in range(100):
        g=np.linspace(1,6,7)
        s=int(rng.integers(len(g)-1)); lo,hi=g[s:s+2]
        amps=np.array([rng.uniform(0,.9),rng.uniform(0,.9)])
        cuts=_split_axis(g,lo,hi,amps,2)
        assert cuts[0]==pytest.approx(lo) and cuts[-1]==pytest.approx(hi)
        assert np.all(np.diff(cuts)>0)
        for a in amps:
            for knot in g-a:
                if lo+1e-10<knot<hi-1e-10:
                    assert np.min(np.abs(cuts-knot))<1e-10


def test_prism_bounds_cover_independent_residuals_including_shifted_knots():
    rng=np.random.default_rng(2047)
    h=example();_,U=h.solve(record=True);dt=h.c.T/h.c.steps
    for _ in range(350):
        step=int(rng.integers(h.c.steps));i=int(rng.integers(h.c.nx-1));j=int(rng.integers(h.c.ny-1))
        qi=int(rng.integers(2*h.c.Q+1))
        xx=_split_axis(h.x,h.x[i],h.x[i+1],h.c.process.A[0],1)
        yy=_split_axis(h.y,h.y[j],h.y[j+1],h.c.process.A[1],1)
        k=int(rng.integers(len(xx)-1));m=int(rng.integers(len(yy)-1))
        lo,hi=_prism_bernstein_bounds(U[step:step+2],h,i,j,
                              xx[k],xx[k+1],yy[m],yy[m+1],step*dt,(step+1)*dt,qi)
        lam=np.array([rng.uniform(xx[k],xx[k+1]),rng.uniform(yy[m],yy[m+1])])
        t=(step+rng.uniform(.01,.99))*dt
        exact=direct_residual(U,h,t,lam,qi-h.c.Q)
        assert lo-1e-10<=exact<=hi+1e-10,(lo,exact,hi,lam,t)


def test_coupled_enclosure_is_much_sharper_without_changing_value():
    h=example();_,U=h.solve(record=True)
    original=certify_stopped_hawkes(h,U,exogenous_weighting=True)
    refined=certify_stopped_bernstein(h,U,exogenous_weighting=True)
    assert refined.result.initial_approximation==pytest.approx(original.initial_approximation)
    a=original.exogenous_lower_padding+original.exogenous_upper_padding
    b=refined.result.exogenous_lower_padding+refined.result.exogenous_upper_padding
    assert b<.3*a,(a,b)
    assert refined.examined_prisms>0


def test_refinement_of_partition_cannot_widen_exact_interval_excessively():
    # This property is theoretically monotone in exact arithmetic when subboxes
    # nest. Small numerical changes are allowed because chord/tangent choices
    # and polynomial Bernstein coefficient bounds can change slightly.
    h=example(steps=6,n=3);_,U=h.solve(record=True)
    r1=certify_stopped_bernstein(h,U,subdiv=1).result
    r2=certify_stopped_bernstein(h,U,subdiv=2).result
    assert r2.lower_padding+r2.upper_padding<=r1.lower_padding+r1.upper_padding+1e-8


def test_no_fill_policy_has_tiny_interval_roundoff_not_fake_advantage():
    h=example(Q=0);_,U=h.solve(record=True)
    s=certify_stopped_bernstein(h,U,exogenous_weighting=True).result
    assert s.exogenous_lower_padding+s.exogenous_upper_padding<1e-9


def test_rejects_incompatible_boundary_and_corrupt_history():
    h=example();_,U=h.solve(record=True)
    with pytest.raises(ValueError,match='lower'):
        other=HawkesHJB(replace(h.c,boundary='upper'))
        certify_stopped_bernstein(other,U)
    with pytest.raises(ValueError,match='bad/nonfinite'):
        certify_stopped_bernstein(h,U[:2])
    bad=U.copy();bad[0]+=1
    with pytest.raises(ValueError,match='terminal'):
        certify_stopped_bernstein(h,bad)


def test_perturbed_candidate_history_independent_containment():
    rng=np.random.default_rng(905)
    h=example(steps=8,n=4)
    _,U=h.solve(record=True)
    # The polynomial bound must not secretly rely on an HJB solution: it is
    # valid for an arbitrary continuous piecewise-bilinear candidate.
    U=U.copy()
    U[1:]+=rng.normal(scale=.007,size=U[1:].shape)
    dt=h.c.T/h.c.steps
    for _ in range(250):
        step=int(rng.integers(h.c.steps));i=int(rng.integers(h.c.nx-1));j=int(rng.integers(h.c.ny-1))
        qi=int(rng.integers(2*h.c.Q+1))
        xx=_split_axis(h.x,h.x[i],h.x[i+1],h.c.process.A[0],1)
        yy=_split_axis(h.y,h.y[j],h.y[j+1],h.c.process.A[1],1)
        ii=int(rng.integers(len(xx)-1));jj=int(rng.integers(len(yy)-1))
        t=dt*(step+rng.uniform(.02,.98))
        lam=np.array([rng.uniform(xx[ii],xx[ii+1]),rng.uniform(yy[jj],yy[jj+1])])
        low,up=_prism_bernstein_bounds(U[step:step+2],h,i,j,
            xx[ii],xx[ii+1],yy[jj],yy[jj+1],step*dt,(step+1)*dt,qi)
        actual=direct_residual(U,h,t,lam,qi-h.c.Q)
        assert low-1e-10<=actual<=up+1e-10


def test_exact_jump_cap_start_boundary_requires_special_face_check():
    from hawkes_mm.process import HawkesParameters
    A=np.array([[.5,.1],[.04,.2]])
    p=HawkesParameters(np.array([1.,.7]),A,1.5)
    cfg=HJBConfig(process=p,T=.4,Q=1,k=(2.,2.2),ell=.1,risk=.04,
                  nx=3,ny=3,caps=(1.5,2.),steps=12,boundary='lower',price_jumps=(-.1,.1))
    h=HawkesHJB(cfg);_,U=h.solve(record=True)
    with pytest.raises(ValueError,match='degenerate jump-cap'):
        certify_stopped_bernstein(h,U)
