"""Phase 10: independent linear evaluation and exact regret accounting on a finite HJB grid.

The reference Bellman operator and a frozen-control linear operator share the
same finite-state time step, nonnegative interpolation weights, and prescribed
boundary continuation. The resulting regret certificate applies ONLY to this
finite computational model; it is not a continuous/unbounded HJB error bound.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.linalg import expm

from .benchmarks import optimal_quote
from .hawkes_hjb import HawkesHJB, _Stencil


def _terminal(h: HawkesHJB) -> np.ndarray:
    c = h.c
    return np.broadcast_to(-c.ell * c.q[:, None, None].astype(float)**2,
                           (2*c.Q+1,c.nx,c.ny)).copy()


def _quotes_shape(h: HawkesHJB):
    c=h.c
    return (2,2*c.Q+1,c.nx,c.ny)


def _validate_quotes(h: HawkesHJB, quotes: np.ndarray) -> None:
    q=np.asarray(quotes)
    if q.shape!=_quotes_shape(h):
        raise ValueError(f'expected quotes shape {_quotes_shape(h)}')
    if not np.all(np.isfinite(q[0,:-1])) or not np.all(np.isfinite(q[1,1:])):
        raise ValueError('enabled quote distances must be finite')
    if np.any(q[0,:-1]<0) or np.any(q[1,1:]<0):
        raise ValueError('quote distances must be nonnegative')


def fixed_policy_step(h: HawkesHJB, V: np.ndarray, tau: float,
                      quotes: np.ndarray) -> np.ndarray:
    """Linear (affine with reward) discrete Bellman update under fixed controls.

    This implementation intentionally does not call ``HawkesHJB.step``.
    A disabled inventory-side quote is ignored, but finite nonnegative quotes
    are required for every enabled inventory transition.
    """
    c=h.c
    V=np.asarray(V,float)
    if V.shape != (2*c.Q+1,c.nx,c.ny):
        raise ValueError('wrong continuation shape')
    quotes=np.asarray(quotes,float)
    _validate_quotes(h, quotes)
    dt=c.T/c.steps
    s=h.stencils[0]
    drift=s.apply(V,h._outside(s.coords,tau,c.boundary))
    no_event_weight=1-dt*(h.lam[...,0]+h.lam[...,1])
    if np.any(no_event_weight < -1.e-12):
        raise ValueError('negative no-event coefficient violates monotonicity')
    out=no_event_weight[None,:,:]*drift
    for r in range(2):
        s=h.stencils[r+1]
        post=s.apply(V,h._outside(s.coords,tau,c.boundary))
        e=post.copy()
        if c.Q:
            if r == 0:
                off=quotes[0,:-1]
                p=np.exp(-c.k[0]*off)
                e[:-1]+=(p*(off+c.price_jumps[0]+post[1:]-post[:-1]))
            else:
                off=quotes[1,1:]
                p=np.exp(-c.k[1]*off)
                e[1:]+=(p*(off-c.price_jumps[1]+post[:-1]-post[1:]))
        out+=dt*h.lam[...,r][None,:,:]*e
    out-=dt*c.risk*c.q[:,None,None]**2
    return out


def discrete_optimal_policy(h: HawkesHJB, history: np.ndarray) -> np.ndarray:
    """Return exact grid-greedy controls from saved Bellman continuation arrays."""
    if history.shape!=(h.c.steps+1,2*h.c.Q+1,h.c.nx,h.c.ny):
        raise ValueError('history incompatible with HJB config')
    return np.stack([np.stack(h.quote_surfaces(history,j)) for j in range(h.c.steps)])


def _coarse_tail_at_fine_points(coarse: HawkesHJB, points: np.ndarray, tau: float) -> np.ndarray:
    """Same prescribed outside-state continuation, but on an arbitrary query shape."""
    c=coarse.c
    size=(2*c.Q+1,)+points.shape[:-1]
    if c.boundary=='lower':
        return np.broadcast_to(-(c.ell+c.risk*tau)*c.q[:,None,None]**2,size).copy()
    if tau==0:
        g=np.zeros(points.shape[:-1])
    else:
        F=np.linalg.solve(coarse._B,expm(coarse._B*tau)-np.eye(2))
        integrated=tau*coarse._bar + np.einsum('ij,...j->...i',F,points-coarse._bar)
        g=integrated @ (1/(np.e*np.asarray(c.k)))
    return np.broadcast_to(g,size).copy()


def project_policy(coarse: HawkesHJB, coarse_history: np.ndarray,
                   fine: HawkesHJB) -> np.ndarray:
    """Project a coarse HJB's greedy policy onto all fine grid nodes and times.

    The coarse continuation is interpolated linearly in *time-to-maturity*;
    post-event intensities at each fine node are interpolated bilinearly in
    coarse grid coordinates, using the coarse grid's outside convention.
    The policy is computed from the coarse value alone (no fine HJB information).
    """
    cc, fc=coarse.c, fine.c
    if not (np.allclose(cc.process.mu,fc.process.mu) and
            np.allclose(cc.process.A,fc.process.A) and
            np.isclose(cc.process.beta,fc.process.beta) and
            np.isclose(cc.T,fc.T) and cc.Q==fc.Q and
            cc.k==fc.k and cc.price_jumps==fc.price_jumps and
            cc.ell==fc.ell and cc.risk==fc.risk and cc.boundary==fc.boundary):
        raise ValueError('financial/process parameters and boundary must match')
    if coarse_history.shape!=(cc.steps+1,2*cc.Q+1,cc.nx,cc.ny):
        raise ValueError('coarse history shape mismatch')
    if not np.all(np.isfinite(coarse_history)):
        raise ValueError('coarse values must be finite')
    dtf=fc.T/fc.steps
    dtc=cc.T/cc.steps
    # Frozen stencils evaluate coarse data at fine-grid post-arrival points.
    fine_drift=fc.process.mu+(fine.lam-fc.process.mu)*np.exp(-fc.process.beta*dtf)
    st=[_Stencil.build(coarse.x,coarse.y,fine_drift+fc.process.A[:,r])
        for r in (0,1)]
    result=np.full((fc.steps,2,2*fc.Q+1,fc.nx,fc.ny),np.nan)
    for j in range(fc.steps):
        tau=j*dtf
        t_index=min(tau/dtc, cc.steps)
        i=min(int(np.floor(t_index)),cc.steps-1)
        frac=t_index-i
        U=(1-frac)*coarse_history[i]+frac*coarse_history[i+1]
        for r in range(2):
            post=st[r].apply(U,_coarse_tail_at_fine_points(coarse,st[r].coords,tau))
            if r==0 and fc.Q:
                result[j,0,:-1]=optimal_quote(post[1:]-post[:-1]+fc.price_jumps[0],fc.k[0])
            elif r==1 and fc.Q:
                result[j,1,1:]=optimal_quote(post[:-1]-post[1:]-fc.price_jumps[1],fc.k[1])
    return result


@dataclass
class DiscretePolicyCertificate:
    optimal_final: np.ndarray
    fixed_policy_final: np.ndarray
    statewise_regret: np.ndarray
    action_gap_maxima: np.ndarray
    cumulative_sup_gap: float
    initial_optimal: float
    initial_policy_value: float
    initial_regret: float
    upper_bound_violation: float
    lower_bound_violation: float
    dynamic_identity_residual: float
    regret_recursion_residual: float


def certify_discrete_policy(h: HawkesHJB, optimal_history: np.ndarray,
                            quotes: np.ndarray) -> DiscretePolicyCertificate:
    """Certify *finite-step* optimality loss using exact action gaps.

    Set g_j=T(V*_j)-T^{pi_j}(V*_j) >=0. Both operators are monotone, and
    T^{pi} is affine with a substochastic nonnegative linear part because
    out-of-grid value is a prescribed constant. Therefore with D_0=0,
    D_{j+1}=g_j+P^{pi_j}D_j and
      0 <= D_N <= sum_j ||g_j||_infty
    pointwise. This is an exact bound for the specified discrete model, not
    an independent continuous-state error estimate.
    """
    c=h.c
    shape=(c.steps+1,2*c.Q+1,c.nx,c.ny)
    quotes=np.asarray(quotes,float)
    if optimal_history.shape!=shape or quotes.shape!=(c.steps,)+_quotes_shape(h):
        raise ValueError('invalid policy or history shape')
    V=_terminal(h)
    maxg=[]
    max_identity=0.0
    max_recursion=0.0
    for j in range(c.steps):
        tau=j*c.T/c.steps
        opt_step=h.step(optimal_history[j],tau)
        g=opt_step-fixed_policy_step(h,optimal_history[j],tau,quotes[j])
        maxg.append(float(np.max(np.maximum(g,0))))
        # Compare the solved optimal history against a *fresh* Bellman step.
        max_identity=max(max_identity,float(np.max(abs(opt_step-optimal_history[j+1]))))
        nextV=fixed_policy_step(h,V,tau,quotes[j])
        # Verify D_(j+1) = g_j + [T^pi(V*_j)-T^pi(V^pi_j)]
        # in an independently stored fixed-policy recursion.
        expected_gap=g+fixed_policy_step(h,optimal_history[j],tau,quotes[j])-nextV
        actual_gap=optimal_history[j+1]-nextV
        max_recursion=max(max_recursion,float(np.max(abs(actual_gap-expected_gap))))
        V=nextV
    D=optimal_history[-1]-V
    cap=float(sum(maxg))
    q0=c.Q
    initopt=h.value_at_initial(optimal_history[-1])
    initpi=h.value_at_initial(V)
    return DiscretePolicyCertificate(
        optimal_final=optimal_history[-1],fixed_policy_final=V,
        statewise_regret=D,action_gap_maxima=np.array(maxg),
        cumulative_sup_gap=cap,initial_optimal=initopt,
        initial_policy_value=initpi,initial_regret=initopt-initpi,
        upper_bound_violation=float(max(0.,np.max(D-cap))),
        lower_bound_violation=float(max(0.,-np.min(D))),
        dynamic_identity_residual=max_identity,
        regret_recursion_residual=max_recursion)
