"""Independent, event-driven evaluation of finite-horizon market-making policies.

All market order events are simulated EXOGENOUSLY to the market maker. A
second, policy-independent array of uniform random numbers governs fills.
The evaluated expected-reward objective integrates a quadratic inventory cost,
adds per-fill quoted spread and subtracts terminal inventory penalty. The
reference-price Brownian stochastic integral has zero expectation because its
increments are independent of order events / predictable inventory controls;
we omit the mean-zero Brownian term, NOT its risk (represented by penalty).
This is synthetic policy evaluation, not exchange execution or realized P&L.
"""
from __future__ import annotations
import numpy as np
from scipy.integrate import solve_ivp
from .hawkes_hjb import HawkesHJB
from .benchmarks import optimal_quote,poisson_inventory_rhs
from .process import EventPath


# Local scalar bilinear evaluation kept separate from matrix stencils to
# independently validate interpolation and policy extraction.
def scalar_value(grid, arr, q, coords, tau):
    cfg=grid.c
    lx,ly=map(float,coords)
    if lx<grid.x[0] or lx>grid.x[-1] or ly<grid.y[0] or ly>grid.y[-1]:
        # Explicit and recorded overflow treatment in the caller.
        if cfg.boundary=='lower':
            return -(cfg.ell+cfg.risk*tau)*q*q
        p=cfg.process
        from .benchmarks import risk_neutral_reference
        return risk_neutral_reference(p,tau,cfg.k,initial=np.array([lx,ly]))
    ix=min(max(np.searchsorted(grid.x,lx,side='right')-1,0),cfg.nx-2)
    iy=min(max(np.searchsorted(grid.y,ly,side='right')-1,0),cfg.ny-2)
    ax=(lx-grid.x[ix])/(grid.x[ix+1]-grid.x[ix])
    ay=(ly-grid.y[iy])/(grid.y[iy+1]-grid.y[iy])
    v=arr[int(q+cfg.Q)]
    return float((1-ax)*(1-ay)*v[ix,iy]+ax*(1-ay)*v[ix+1,iy]+(1-ax)*ay*v[ix,iy+1]+ax*ay*v[ix+1,iy+1])


def hawkes_quote(grid: HawkesHJB, history, tau, q, mark, pre_intensity):
    """Quote predicted before event mark r, using post-arrival value differences."""
    cfg=grid.c
    dq=1 if mark==0 else -1
    if abs(q+dq)>cfg.Q:
        return np.inf, False
    post=np.asarray(pre_intensity)+cfg.process.A[:,mark]
    overflow=bool(np.any(post<cfg.process.mu-1e-12) or np.any(post>cfg.caps))
    i=min(int(tau/cfg.T*cfg.steps),cfg.steps-1)
    t0=i*cfg.T/cfg.steps
    t1=(i+1)*cfg.T/cfg.steps
    w=(tau-t0)/(t1-t0)
    def val(qvalue):
        return (1-w)*scalar_value(grid,history[i],qvalue,post,t0)+w*scalar_value(grid,history[i+1],qvalue,post,t1)
    d=val(q+dq)-val(q)+dq*cfg.price_jumps[mark]
    return float(optimal_quote(d,cfg.k[mark])),overflow


def poisson_value_history(grid: HawkesHJB):
    c=grid.c
    q=c.q.astype(float)
    y0=-c.ell*q*q
    ts=np.linspace(0,c.T,c.steps+1)
    sol=solve_ivp(lambda t,v:poisson_inventory_rhs(v,tuple(c.process.mu),c.k,c.risk),(0,c.T),y0,
                  t_eval=ts,atol=1e-12,rtol=1e-11,method='DOP853')
    if not sol.success:
        raise RuntimeError(sol.message)
    return sol.y.T


def poisson_quote(grid: HawkesHJB, pois_history, tau, q, mark):
    c=grid.c
    dq=1 if mark==0 else -1
    if abs(q+dq)>c.Q:
        return np.inf
    i=min(int(tau/c.T*c.steps),c.steps-1)
    w=(tau-i*c.T/c.steps)/(c.T/c.steps)
    pvec=(1-w)*pois_history[i]+w*pois_history[i+1]
    return float(optimal_quote(pvec[q+dq+c.Q]-pvec[q+c.Q],c.k[mark]))


def simulate_policy_rewards(grid,hawkes_history,poisson_history,paths,seed=1):
    """Paired MC: same market events and same fill-uniforms for both policies."""
    c=grid.c
    rng=np.random.default_rng(seed)
    rows=[]
    for path in paths:
        if abs(path.horizon-c.T)>1e-12 or path.pre_intensities is None:
            raise ValueError('A matching, marked Hawkes path with pre-event intensities is required')
        u=rng.random(len(path.times))
        rewards=[];counts=[]
        for method in ('hawkes','poisson'):
            q=0;prev=0.;reward=0.;fills=0;overflow_events=0
            for j,(t,r) in enumerate(zip(path.times,path.marks)):
                t=float(t);r=int(r)
                reward-=c.risk*q*q*(t-prev)
                tau=c.T-t
                if method=='hawkes':
                    delta,outside=hawkes_quote(grid,hawkes_history,tau,q,r,path.pre_intensities[j]);
                    overflow_events+=int(outside)
                else:
                    delta=poisson_quote(grid,poisson_history,tau,q,r)
                if np.isfinite(delta) and u[j]<np.exp(-c.k[r]*delta):
                    reward+=delta;q+=1 if r==0 else -1; fills+=1
                prev=t
            reward-=c.risk*q*q*(c.T-prev)+c.ell*q*q
            rewards.append(reward);counts.append((fills,overflow_events))
        rows.append({'hawkes_reward':rewards[0],'poisson_reward':rewards[1],
                     'hawkes_fills':counts[0][0],'poisson_fills':counts[1][0],
                     'post_event_overflow_count':counts[0][1]})
    return rows
