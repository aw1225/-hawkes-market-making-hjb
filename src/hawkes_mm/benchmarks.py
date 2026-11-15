"""Exact analytical controls and independent Poisson inventory-control ODE."""
from __future__ import annotations
import numpy as np
from scipy.linalg import expm
from scipy.integrate import solve_ivp
from .process import HawkesParameters


def expected_integrated_intensity(p: HawkesParameters, T: float, initial=None) -> np.ndarray:
    """E[int_0^T lambda(t) dt | lambda(0)] from a 2x2 matrix exponential."""
    if T < 0:
        raise ValueError("T must be >= 0")
    initial = p.mu if initial is None else np.asarray(initial, dtype=float)
    if initial.shape != (2,) or np.any(initial < p.mu):
        raise ValueError("Invalid initial intensity")
    B = p.A - p.beta * np.eye(2)
    bar = p.stationary_mean
    return T * bar + np.linalg.solve(B, (expm(B * T) - np.eye(2)) @ (initial - bar))


def no_event_reference(q: int, remaining: float, terminal_penalty: float,
                       risk_coefficient: float) -> float:
    """v(t,q) when all arrivals are identically zero.

    risk_coefficient = gamma*sigma^2/2, in units of price per inventory^2/time.
    """
    if remaining < 0 or terminal_penalty < 0 or risk_coefficient < 0:
        raise ValueError("Invalid horizon or risk penalties")
    return -(terminal_penalty + risk_coefficient * remaining) * q*q


def optimal_quote(d: float | np.ndarray, k: float) -> float | np.ndarray:
    if k <= 0:
        raise ValueError("k must be positive")
    val = np.maximum(0.0, 1.0 / k - np.asarray(d))
    return float(val) if np.ndim(val) == 0 else val


def optimal_gain(d: float | np.ndarray, k: float) -> float | np.ndarray:
    quote = optimal_quote(d, k)
    gain = np.exp(-k * np.asarray(quote)) * (np.asarray(quote) + np.asarray(d))
    return float(gain) if np.ndim(gain) == 0 else gain


def risk_neutral_reference(p: HawkesParameters, T: float,
                           k: tuple[float,float] = (2.0,2.0), initial=None) -> float:
    """Exact expected spread revenue when risk=0, unlimited inventory, no adverse selection."""
    k = np.asarray(k, dtype=float)
    if k.shape != (2,) or np.any(k <= 0):
        raise ValueError("k must be a positive length-2 vector")
    return float(expected_integrated_intensity(p, T, initial) @ (1.0 / (np.e * k)))


def simulate_optimal_unlimited_reward(times: np.ndarray, marks: np.ndarray,
                                      k: tuple[float,float], seed: int) -> float:
    """Separate quote-fill RNG; market events affect intensity even on non-fill."""
    rng = np.random.default_rng(seed)
    k_arr = np.asarray(k)
    if np.any(k_arr <= 0):
        raise ValueError("k must be positive")
    quotes = 1.0 / k_arr
    filled = rng.random(len(marks)) < np.exp(-k_arr[marks] * quotes[marks])
    return float(quotes[marks][filled].sum())


def poisson_inventory_rhs(V: np.ndarray, mu: tuple[float,float],
                          k: tuple[float,float], risk: float) -> np.ndarray:
    """Forward time-to-maturity ODE, q=-Q,..,Q; this uses quadratic wealth penalty."""
    V = np.asarray(V, dtype=float)
    Q = (len(V)-1)//2
    if len(V)%2 != 1 or risk < 0 or min(mu) < 0:
        raise ValueError("Invalid inventory grid or parameters")
    rhs = -risk * np.arange(-Q, Q+1, dtype=float)**2
    for i in range(len(V)):
        if i < len(V)-1:
            rhs[i] += mu[0] * optimal_gain(V[i+1]-V[i], k[0])
        if i > 0:
            rhs[i] += mu[1] * optimal_gain(V[i-1]-V[i], k[1])
    return rhs


def poisson_hjb_reference(Q: int, T: float, mu=(0.8,0.7), k=(2.0,2.3),
                          terminal_penalty=0.1, risk=0.05):
    """High-tolerance DOP853 solution for the inventory-only quadratic HJB.

    This is NOT the CARA/exponential-utility benchmark of Guéant et al.
    """
    if Q < 0 or T <= 0 or terminal_penalty < 0 or risk < 0:
        raise ValueError("Invalid HJB parameters")
    inv = np.arange(-Q,Q+1)
    y0 = -terminal_penalty * inv.astype(float)**2
    sol = solve_ivp(lambda t,y: poisson_inventory_rhs(y,mu,k,risk),
                    (0,T), y0, rtol=2e-12, atol=2e-13,method="DOP853")
    if not sol.success:
        raise RuntimeError(sol.message)
    return inv, sol.y[:,-1]


def poisson_euler(Q: int,T: float,nsteps: int,mu=(0.8,0.7),k=(2.0,2.3),
                  terminal_penalty=0.1,risk=0.05):
    if nsteps <= 0:
        raise ValueError("nsteps must be positive")
    q = np.arange(-Q,Q+1)
    V = -terminal_penalty*q.astype(float)**2
    dt = T/nsteps
    for _ in range(nsteps):
        V += dt*poisson_inventory_rhs(V,mu,k,risk)
    return q,V
