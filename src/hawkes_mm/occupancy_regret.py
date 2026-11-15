"""Phase 10B: forward occupation weighting of finite-grid Bellman action gaps.

For the SAME prescribed finite-grid model as discrete_policy_audit.py, define
 g_j = T(V*_j)-T^{pi_j}(V*_j) >=0 and D_{j+1}=g_j+P^{pi_j}D_j.
Starting at the chosen initial state, reverse the time-to-maturity index and
propagate the substochastic transition P^{pi_j} forward. This computes
  D_N(initial) = sum_j <occupation_at_j, g_j>
exactly up to floating point, avoiding the pessimistic sum_j ||g_j||_infty.

The mass lost at an intensity overflow is sent to an implicit cemetery state
with prescribed continuation. The action gap there is zero *within this
finite scheme*. No bound on the true continuous-state HJB is implied.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np

from .hawkes_hjb import HawkesHJB, _Stencil
from .discrete_policy_audit import fixed_policy_step, _validate_quotes


def _interpolation_push(stencil: _Stencil, source: np.ndarray) -> np.ndarray:
    """Adjoint of _Stencil.apply's linear interpolation (outside mass killed)."""
    nq,nx,ny=source.shape
    plane=nx*ny
    accum=np.zeros(nq*plane,dtype=float)
    inside=(~stencil.overflow).astype(float)
    a,b=stencil.wx,stencil.wy
    offsets=np.arange(nq)[:,None,None]*plane
    for i,j,w in ((stencil.i0,stencil.j0,(1-a)*(1-b)),
                  (stencil.i0+1,stencil.j0,a*(1-b)),
                  (stencil.i0,stencil.j0+1,(1-a)*b),
                  (stencil.i0+1,stencil.j0+1,a*b)):
        ix=np.broadcast_to(offsets+i*ny+j,source.shape)
        z=np.bincount(ix.ravel(),weights=(source*w[None,:,:]*inside[None,:,:]).ravel(),minlength=nq*plane)
        accum+=z
    return accum.reshape(nq,nx,ny)


def _seed(h: HawkesHJB, initial: np.ndarray, inventory: int):
    c=h.c
    if inventory < -c.Q or inventory>c.Q:
        raise ValueError('initial inventory outside domain')
    initial=np.asarray(initial,float)
    if initial.shape!=(2,) or not np.all(np.isfinite(initial)):
        raise ValueError('initial must be two finite intensities')
    st=_Stencil.build(h.x,h.y,initial.reshape(1,1,2))
    if bool(st.overflow[0,0]):
        raise ValueError('initial intensity outside domain')
    i,j=int(st.i0[0,0]),int(st.j0[0,0]);a,b=float(st.wx[0,0]),float(st.wy[0,0])
    v=np.zeros((2*c.Q+1,c.nx,c.ny))
    q=inventory+c.Q
    for di,dj,w in ((0,0,(1-a)*(1-b)),(1,0,a*(1-b)),
                    (0,1,(1-a)*b),(1,1,a*b)):
        v[q,i+di,j+dj]+=w
    return v


def _transition(h: HawkesHJB, mass: np.ndarray, quotes: np.ndarray):
    c=h.c
    dt=c.T/c.steps
    no=1.-dt*np.sum(h.lam,axis=-1)
    if np.min(no)<-1e-12:
        raise ValueError('CFL violation')
    out=_interpolation_push(h.stencils[0],mass*no[None,:,:])
    for r in range(2):
        hazard=dt*h.lam[...,r][None,:,:]
        p=np.zeros_like(mass)
        if c.Q:
            if r==0:
                p[:-1]=np.exp(-c.k[r]*quotes[r,:-1])
            else:
                p[1:]=np.exp(-c.k[r]*quotes[r,1:])
        tmp=hazard*mass
        branch=tmp*(1-p)
        if r==0:
            branch[1:]+=tmp[:-1]*p[:-1]
        else:
            branch[:-1]+=tmp[1:]*p[1:]
        out+=_interpolation_push(h.stencils[r+1],branch)
    return out


@dataclass
class OccupationCertificate:
    action_gap_contributions: np.ndarray
    occupancy_survival: np.ndarray
    overflow_losses: np.ndarray
    occupancy_weighted_regret: float
    min_gap: float
    maximal_occupancy: float
    final_surviving_mass: float


def certify_occupation_regret(h: HawkesHJB, optimal_history: np.ndarray,
                               quotes: np.ndarray, initial: np.ndarray | None=None,
                               inventory: int=0) -> OccupationCertificate:
    """Initial-state exact finite-model regret via adjoint state distribution."""
    c=h.c
    shape=(c.steps+1,2*c.Q+1,c.nx,c.ny)
    quotes=np.asarray(quotes,float)
    if optimal_history.shape!=shape or quotes.shape!=(c.steps,2,2*c.Q+1,c.nx,c.ny):
        raise ValueError('history/quotes incompatible with grid')
    if not np.all(np.isfinite(optimal_history)):
        raise ValueError('nonfinite HJB history')
    for j in range(c.steps):
        _validate_quotes(h,quotes[j])
    mass=_seed(h,c.process.mu if initial is None else initial,inventory)
    terms=np.zeros(c.steps)
    survival=np.zeros(c.steps+1)
    lost=np.zeros(c.steps)
    survival[c.steps]=float(np.sum(mass))
    min_gap=float('inf')
    maxoccup=float(np.max(mass))
    for j in range(c.steps-1,-1,-1):
        tau=j*c.T/c.steps
        gap=h.step(optimal_history[j],tau)-fixed_policy_step(h,optimal_history[j],tau,quotes[j])
        min_gap=min(min_gap,float(np.min(gap)))
        terms[j]=float(np.sum(mass*gap))
        newmass=_transition(h,mass,quotes[j])
        lost[j]=float(np.sum(mass)-np.sum(newmass))
        survival[j]=float(np.sum(newmass))
        maxoccup=max(maxoccup,float(np.max(newmass)))
        mass=newmass
    return OccupationCertificate(
        action_gap_contributions=terms,occupancy_survival=survival,
        overflow_losses=lost,occupancy_weighted_regret=float(np.sum(terms)),
        min_gap=min_gap,maximal_occupancy=maxoccup,
        final_surviving_mass=float(np.sum(mass)))
