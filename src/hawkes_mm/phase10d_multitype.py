"""Conservative type-specific Hawkes event-count Chernoff envelopes.

For the nonnegative bivariate branching matrix K=A/beta, the total descendants
(including the ancestor) of an immigrant of type j have multitype pgf/mgf
 M_j(s;w)=exp(s w_j+sum_i K[i,j]*(M_i(s;w)-1)).
If a finite componentwise SUPERsolution v>=exp(s w+K.T@(v-1)) exists,
monotone branching-generation truncation implies M_j(s;w)<=v_j.
Poisson immigration rates mu_j during [0,t] then give
 E exp(s w.N(t)) <= exp(t*mu.(v-1)).
Thus P(w.N(t)>=k) <= exp(t*mu.(v-1)-s*k), any s>0.
This bounds the entire future family of every immigrant in [0,t], and hence
all actual arrivals before t. Empty prehistory and nonnegative linear Hawkes
kernels are essential. The bounding inequality is analytic; numerical checks
of the supersolution use floats and a safety margin, not interval arithmetic.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from .process import HawkesParameters


@dataclass(frozen=True)
class MultitypeTailBound:
    marked_type: int
    threshold: int
    horizon: float
    bound: float
    tilt: float
    supersolution: tuple[float,float] | None
    method: str


def _get_supersolution(K:np.ndarray,w:np.ndarray,s:float)->np.ndarray|None:
    if s<=0 or not np.isfinite(s):raise ValueError('positive finite tilt required')
    v=np.exp(s*w)
    if np.any(~np.isfinite(v)):return None
    for _ in range(1200):
        z=s*w+K.T@(v-1.)
        if np.any(z>60):return None
        new=np.exp(z)
        if np.any(~np.isfinite(new)):return None
        if np.max(np.abs(new-v)) <= 1e-13*max(1.,float(np.max(new))):
            v=new
            break
        v=new
    else:
        return None
    # A strict finite supersolution, rather than an iterated lower bound,
    # is essential; inflate and explicitly check v>=F(v) with a margin.
    inflate=1e-11
    for _ in range(30):
        candidate=v*(1.+inflate)+inflate
        exponent=s*w+K.T@(candidate-1.)
        if np.any(exponent>60):return None
        rhs=np.exp(exponent)
        if np.all(candidate >= rhs*(1.+2e-13)):
            return candidate
        inflate*=2.
    return None


def type_count_chernoff(p:HawkesParameters, t:float, mark:int, threshold:int,
                        *,tilts:tuple[float,...]|None=None)->MultitypeTailBound:
    if mark not in (0,1):raise ValueError('mark must be 0 or 1')
    if not isinstance(threshold,int) or threshold<1:raise ValueError('positive integer count threshold required')
    if t<0 or not np.isfinite(t):raise ValueError('nonnegative finite horizon required')
    if t==0 or np.sum(p.mu)==0:
        return MultitypeTailBound(mark,threshold,t,0.,0.,None,'exact zero immigration')
    if tilts is None:
        tilts=tuple(np.geomspace(.001,.45,50))
    K=p.A/p.beta
    w=np.eye(2)[mark]
    best=1.;best_s=0.;best_v=None
    for s in tilts:
        v=_get_supersolution(K,w,float(s))
        if v is None:continue
        log_bound=t*float(p.mu@(v-1.))-float(s)*threshold
        new=float(min(1.,np.exp(min(0.,log_bound))))
        if new<best:
            best=new;best_s=float(s);best_v=tuple(map(float,v))
    return MultitypeTailBound(mark,threshold,t,best,best_s,best_v,
        'finite exponential-moment supersolution; endpoint not directed-rounding verified')


def union_type_tail(p:HawkesParameters,t:float,n:int)->float:
    """P(max(N0(t),N1(t))>=n) <= min(1, tail0(n)+tail1(n))."""
    return min(1.,type_count_chernoff(p,t,0,n).bound+type_count_chernoff(p,t,1,n).bound)


def precompute_tilts(p:HawkesParameters, *, tilts=None)->dict[int,tuple[np.ndarray,np.ndarray]]:
    """Reusable finite supersolution table for repeated t, count-threshold queries."""
    if tilts is None:tilts=tuple(np.geomspace(.001,.45,50))
    tab={}
    for mark in (0,1):
        w=np.eye(2)[mark]; rows=[]
        for sval in tilts:
            v=_get_supersolution(p.A/p.beta,w,float(sval))
            if v is not None:rows.append((float(sval),float(p.mu@(v-1.))))
        tab[mark]=(np.array([a for a,b in rows]),np.array([b for a,b in rows]))
    return tab


def table_tail(table:dict[int,tuple[np.ndarray,np.ndarray]],
               t:float,mark:int,k:int)->float:
    """Conservative Chernoff envelope of type-r event count from table."""
    if t<0 or k<1 or mark not in (0,1):raise ValueError('invalid Chernoff query')
    tilts,logm=table[mark]
    if len(tilts)==0:return 1.
    return float(np.exp(min(0.,float(np.min(t*logm-k*tilts)))))
