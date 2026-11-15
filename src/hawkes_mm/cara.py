"""Native CARA Poisson market-making benchmark of Guéant--Lehalle--Fernandez-Tapia.

The quoted controls range over REAL distances, as in the cited optimal-quote
formula (quotes can cross mid). No delta>=0 clipping is imposed. The classic
model has a Brownian reference price, exponential utility and fill intensity
A exp(-k delta), with INVENTORY LIMITS q in {-Q,...,Q}.

Its exact linearized ODE is expressed in time-to-maturity tau:
    w(tau) = exp(-M*tau) 1,
    M_qq = (k*gamma*sigma**2/2)*q**2,
    M_{q,q+/-1} = -A*(1+gamma/k)**(-(1+k/gamma)).
The additive certainty equivalent is h=(1/k)*log(w), and
    utility = -exp(-gamma*(cash+q*mid+h)).
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy.linalg import expm
from scipy.integrate import solve_ivp


@dataclass(frozen=True)
class CARAParameters:
    Q: int = 3
    A: float = 0.7
    k: float = 1.5
    gamma: float = 0.2
    sigma: float = 0.3

    def __post_init__(self):
        if isinstance(self.Q, bool) or int(self.Q) != self.Q or self.Q < 0:
            raise ValueError('Q must be a nonnegative integer')
        if self.A <= 0 or self.k <= 0 or self.gamma <= 0 or self.sigma < 0:
            raise ValueError('A,k,gamma positive; sigma nonnegative')
        if not np.all(np.isfinite([self.A, self.k, self.gamma, self.sigma])):
            raise ValueError('Parameters must be finite')

    @property
    def q(self):
        return np.arange(-self.Q, self.Q + 1)

    @property
    def eta(self):
        return self.A * np.exp(-(1.0 + self.k/self.gamma)*np.log1p(self.gamma/self.k))


def glft_matrix(p: CARAParameters):
    q = p.q
    M = np.diag(0.5*p.k*p.gamma*p.sigma**2*q**2)
    for i in range(len(q)-1):
        M[i,i+1] = M[i+1,i] = -p.eta
    return M


def glft_reference(p: CARAParameters, tau: float):
    if tau < 0:
        raise ValueError('tau >= 0 required')
    w = expm(-glft_matrix(p)*tau) @ np.ones(len(p.q))
    if np.any(w <= 0):
        raise ArithmeticError('Nonpositive transform; reference invalid')
    return np.log(w) / p.k


def glft_quotes(p: CARAParameters, tau: float):
    """Exact, unconstrained optimal bid and ask quote offsets from the paper."""
    h = glft_reference(p, tau)
    delta = np.log1p(p.gamma/p.k)/p.gamma
    b = np.full(len(h), np.nan)
    a = np.full(len(h), np.nan)
    b[:-1] = delta + h[:-1] - h[1:]
    a[1:] = delta + h[1:] - h[:-1]
    return b, a


def cara_gain(delta: np.ndarray | float, d: np.ndarray | float,
              p: CARAParameters):
    return p.A/p.gamma * np.exp(-p.k*np.asarray(delta)) * (1 - np.exp(-p.gamma*(np.asarray(delta)+np.asarray(d))))


def cara_analytic_control(d, p: CARAParameters):
    return np.log1p(p.gamma / p.k) / p.gamma - np.asarray(d)


def nonlinear_rhs(h, p: CARAParameters):
    """Independent nonlinear HJB for the same native CARA objective."""
    h = np.asarray(h, dtype=float)
    rhs = -0.5*p.gamma*p.sigma**2*p.q.astype(float)**2
    for i in range(len(h)):
        if i < len(h)-1:
            d = h[i+1]-h[i]
            rhs[i] += cara_gain(cara_analytic_control(d,p), d,p)
        if i > 0:
            d = h[i-1]-h[i]
            rhs[i] += cara_gain(cara_analytic_control(d,p), d,p)
    return rhs


def nonlinear_hjb(p: CARAParameters, tau: float, *, method='DOP853', rtol=2e-12, atol=1e-13):
    if tau < 0:
        raise ValueError('tau >= 0 required')
    if tau == 0:
        return np.zeros(len(p.q))
    y0 = np.zeros(len(p.q))
    out=solve_ivp(lambda t,y: nonlinear_rhs(y,p),[0,tau],y0,method=method,rtol=rtol,atol=atol)
    if not out.success:
        raise RuntimeError(out.message)
    return out.y[:,-1]


def nonlinear_euler(p: CARAParameters, tau: float, steps: int):
    if steps < 1 or tau < 0:
        raise ValueError('positive steps, tau >=0 required')
    dt=tau/steps
    h=np.zeros(len(p.q))
    for _ in range(steps):
        h=h+dt*nonlinear_rhs(h,p)
    return h
