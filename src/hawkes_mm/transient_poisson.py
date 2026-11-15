"""Phase 6: transient-expectation-matched price-aware Poisson control baseline.

The Hawkes paths begin at lambda_0=mu, not at stationary equilibrium. Hence
comparing against Poisson rates bar_lambda is a deliberate, but transiently
misaligned benchmark. Match the *unconditional* mean intensity trajectory
m(t)=E[lambda_t] instead, preserving no path-history information.
"""
from __future__ import annotations
import numpy as np
from scipy.linalg import expm
from scipy.integrate import solve_ivp
from .process import HawkesParameters
from .adverse_selection import AdversePolicy, poisson_adverse_rhs
from .hawkes_hjb import HawkesHJB


def expected_hawkes_intensity(process: HawkesParameters, t: float) -> np.ndarray:
    """Exact m(t) for deterministic start lambda_0=mu and a stable linear Hawkes."""
    if not np.isfinite(t) or t<0:
        raise ValueError('t must be nonnegative and finite')
    M=process.A-process.beta*np.eye(2)
    stationary=process.stationary_mean
    return stationary+expm(t*M)@(process.mu-stationary)


def transient_poisson_history(grid: HawkesHJB, *, process: HawkesParameters | None = None):
    """Solve a time-inhomogeneous, price-aware inventory HJB without Hawkes memory.

    At time-to-maturity tau, the calendar time is T-tau. The deterministic
    Poisson rate is the exact unconditional Hawkes expected rate at that time.
    The policy knows the true process's parameters but not realised marks.
    """
    c=grid.c
    p=c.process if process is None else process
    q=c.q.astype(float)
    times=np.linspace(0,c.T,c.steps+1)
    def rhs(tau, values):
        rates=expected_hawkes_intensity(p,c.T-tau)
        return poisson_adverse_rhs(values,rates,c.k,c.risk,c.price_jumps)
    ans=solve_ivp(rhs,(0,c.T),-c.ell*q*q,t_eval=times,
                  rtol=1e-11,atol=1e-12,method='DOP853')
    if not ans.success:raise RuntimeError(ans.message)
    return ans.y.T


def make_transient_poisson_policy(name: str, grid: HawkesHJB, process: HawkesParameters | None = None):
    history=transient_poisson_history(grid,process=process)
    return AdversePolicy(name=name,kind='poisson',jumps_assumed=grid.c.price_jumps,
                         grid=grid,poisson_history=history)
