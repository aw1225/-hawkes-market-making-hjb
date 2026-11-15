"""Phase 10B: *continuous-process* exit bound for nonstationary linear Hawkes flow.

No statement here bounds the error of time discretisation, intensity interpolation,
or the semi-Lagrangian HJB. The certificate compares the continuous, unbounded
control problem to a hypothetical EXACT continuous model in which the maker
stops quoting after the first upward intensity-domain exit.

Assumptions: initial intensity mu (empty Hawkes history); nonnegative A; common
exponential decay beta; nonnegative quotes with fill probability exp(-k delta);
inventory |q|<=Q; j_sell<=0, j_buy>=0; expected-wealth objective with bounded
nonnegative running/terminal inventory penalties. Independent mean-zero Brownian
and compensated price terms have zero expected wealth contribution.

For the probability bound, the maximum *column sum* c=max_j sum_i A[i,j]/beta
must be strictly below one (stronger than spectral-radius subcriticality).
Each event's full descendant tree is then stochastically dominated by a
Poisson(c) Galton-Watson tree. All immigrants in [0,T] have rate sum(mu).
The total size of these complete clusters is generalized Poisson with
P(Z=0)=exp(-a), P(Z=n)=a(a+cn)^(n-1) exp(-a-cn)/n!, n>=1,
a=T*sum(mu). This Z stochastically dominates N_total([0,T]).

Since lambda_i(t)<=mu_i+max_j A[i,j]*N_total(T), an intensity exit requires
at least K=min_i(floor((cap_i-mu_i)/max_j A[i,j])+1) arrivals. Consequently
P(exit)<=P(Z>=K). This bound can be conservative but is genuinely analytic.
"""
from __future__ import annotations
from dataclasses import dataclass
from math import exp, log, lgamma, inf
import numpy as np
from scipy.linalg import expm
from scipy.special import logsumexp

from .hawkes_hjb import HJBConfig


def generalized_poisson_tail(a: float, c: float, k: int) -> float:
    """P(Z>=k) for the Poisson-immigration / Poisson(c)-branching total.

    Uses log-sum-exp and -expm1 to avoid cancellation when the tail is small.
    The formula is mathematically exact; floating-point roundoff is not
    interval-certified. For a=0, Z=0 almost surely.
    """
    if not np.isfinite(a) or not np.isfinite(c) or a < 0 or not (0 <= c < 1):
        raise ValueError('require finite a>=0 and 0<=c<1')
    if not isinstance(k,(int,np.integer)) or k < 1:
        raise ValueError('k must be a positive integer')
    if a == 0:
        return 0.0
    logs=[-a]
    for n in range(1,int(k)):
        logs.append(log(a)+(n-1)*log(a+c*n)-(a+c*n)-lgamma(n+1))
    logcdf=float(logsumexp(logs))
    return float(np.clip(-np.expm1(min(0.,logcdf)),0.,1.))


def conditional_mean_event_counts(cfg: HJBConfig, initial: np.ndarray,
                                  horizon: float | None=None) -> np.ndarray:
    """Exact E[N_r(s)-N_r(0)|lambda_0=initial], 0<=s<=horizon."""
    p=cfg.process
    t=cfg.T if horizon is None else float(horizon)
    initial=np.asarray(initial,float)
    if initial.shape!=(2,) or np.any(initial<0) or not np.all(np.isfinite(initial)):
        raise ValueError('initial must be two finite nonnegative intensities')
    if t<0 or not np.isfinite(t):
        raise ValueError('nonnegative finite horizon required')
    M=p.A-p.beta*np.eye(2)
    mu_bar=p.stationary_mean
    # M is invertible for spectral radius(A/beta)<1.
    integrated=t*mu_bar+np.linalg.solve(M,(expm(M*t)-np.eye(2))@(initial-mu_bar))
    if np.min(integrated)<-1e-10:
        raise ArithmeticError('negative conditional mean count')
    return np.maximum(integrated,0.)


@dataclass(frozen=True)
class ContinuousExitBound:
    caps: tuple[float,float]
    required_total_events: int | None
    offspring_mean_upper: float
    immigrants_mean: float
    exit_probability_upper: float
    conditional_future_event_bounds: tuple[float,float]
    after_exit_reward_upper: float
    maximum_penalty_saving: float
    truncation_regret_upper: float
    scope: str


def certify_continuous_exit(cfg: HJBConfig) -> ContinuousExitBound:
    """Bound value lost by stopping quotes *after* first intensity cap exit.

    Starts from lambda_0=mu, not from a stationary Hawkes prehistory. Returns
    V_opt(0,mu,q)-V_stop_after_exit(0,mu,q) <= returned bound for |q|<=Q.
    For A=0 the exit probability is exactly zero. The stop policy can use the
    unbounded optimal quotes up to and including the crossing event, then
    stop all subsequent fills; existence is interpreted via epsilon-optimal
    admissible policies if an exact optimiser is unavailable.

    The stop policy is a theoretical continuous-process comparator, *not* the
    output of HawkesHJB(boundary='lower'). Numerical grid/truncation/time
    errors of that algorithm are excluded from this certificate.
    """
    p=cfg.process
    c=float(np.max(np.sum(p.A,axis=0)/p.beta))
    if c>=1:
        raise ValueError('column-sum branching bound needs max column sum(A/beta)<1')
    rowmax=np.max(p.A,axis=1)
    ks=[]
    for b,mu,amp in zip(cfg.caps,p.mu,rowmax):
        if amp>0:
            ks.append(int(np.floor((b-mu)/amp))+1)
    K=min(ks) if ks else None
    a=float(cfg.T*np.sum(p.mu))
    phit=generalized_poisson_tail(a,c,K) if K is not None else 0.0
    lammax=np.asarray(cfg.caps)+rowmax
    counts=conditional_mean_event_counts(cfg,lammax)
    reward=float(np.dot(counts,1/(np.e*np.asarray(cfg.k))))
    penalty=float(cfg.Q**2*(cfg.ell+cfg.risk*cfg.T))
    upper=float(phit*(reward+penalty))
    return ContinuousExitBound(
        caps=tuple(map(float,cfg.caps)),required_total_events=K,
        offspring_mean_upper=c,immigrants_mean=a,
        exit_probability_upper=phit,
        conditional_future_event_bounds=tuple(map(float,counts)),
        after_exit_reward_upper=reward,maximum_penalty_saving=penalty,
        truncation_regret_upper=upper,
        scope='Continuous-exit/stopping-policy comparison only; not a bound on discretised HawkesHJB error.'
    )
