"""Exact compensator, point-process likelihood and time rescaling.

No numerical quadrature is used. Intensities in the log term are PRE-event.
"""
from __future__ import annotations
import numpy as np
from .process import EventPath, HawkesParameters
from .simulation import pre_event_intensities


def memory_features(path: EventPath, beta: float) -> np.ndarray:
    """H[i,j] = sum_{k<i, mark_k=j} exp(-beta*(t_i-t_k))."""
    if beta <= 0:
        raise ValueError("beta must be positive")
    features = np.empty((len(path.times), 2))
    h = np.zeros(2)
    prev = 0.0
    for i, (t, mark) in enumerate(zip(path.times, path.marks)):
        h *= np.exp(-beta * (float(t) - prev))
        features[i] = h
        h[mark] += 1
        prev = float(t)
    return features


def integrated_intensity(path: EventPath, p: HawkesParameters, initial=None) -> np.ndarray:
    lam0 = p.mu if initial is None else np.asarray(initial, dtype=float)
    if lam0.shape != (2,) or np.any(lam0 < p.mu):
        raise ValueError("Initial intensity must be >= mu")
    out = p.mu * path.horizon
    out = out + (lam0 - p.mu) * (-np.expm1(-p.beta * path.horizon)) / p.beta
    if len(path.times):
        tails = -np.expm1(-p.beta * (path.horizon - path.times)) / p.beta
        out = out + p.A[:, path.marks] @ tails
    return out


def log_likelihood(path: EventPath, p: HawkesParameters, initial=None) -> float:
    pre = pre_event_intensities(path, p, initial)
    if np.any(pre[np.arange(len(path.marks)), path.marks] <= 0):
        return -np.inf
    observed = float(np.log(pre[np.arange(len(path.marks)), path.marks]).sum())
    return observed - float(integrated_intensity(path, p, initial).sum())


def time_rescaled_intervals(path: EventPath, p: HawkesParameters, initial=None) -> np.ndarray:
    """Integrated total intensity between successive observed events.

    When the model is correctly specified, fully observed non-censored
    inter-event time changes are Exp(1); the terminal censored interval is omitted.
    """
    post = p.mu.copy() if initial is None else np.array(initial, dtype=float, copy=True)
    if post.shape != (2,) or np.any(post < p.mu):
        raise ValueError("Initial intensity must be >= mu")
    last = 0.0
    res = []
    for t, r in zip(path.times, path.marks):
        dt = float(t - last)
        incr = p.mu.sum() * dt + (post - p.mu).sum() * (-np.expm1(-p.beta * dt)) / p.beta
        res.append(float(incr))
        post = p.intensity_after_decay(post, dt) + p.A[:, r]
        last = float(t)
    return np.array(res)


def neg_loglike_and_grad(theta: np.ndarray, path: EventPath, beta: float,
                          features=None, integrated_features=None):
    """Convex fixed-beta negative log likelihood, with analytical gradient.

    theta=(mu0,mu1,A00,A01,A10,A11), A[i,j] = excitation in i from event j.
    """
    theta = np.asarray(theta, dtype=float)
    mu = theta[:2]
    A = theta[2:].reshape(2, 2)
    if np.any(mu <= 0) or np.any(A < 0):
        return np.inf, np.full(6, np.nan)
    H = memory_features(path, beta) if features is None else features
    G = np.bincount(path.marks, weights=(-np.expm1(-beta * (path.horizon - path.times))) / beta,
                    minlength=2) if integrated_features is None else integrated_features
    intensities = mu[path.marks] + (A[path.marks, :] * H).sum(axis=1)
    if np.any(intensities <= 0):
        return np.inf, np.full(6, np.nan)
    cost = float(mu.sum() * path.horizon + A.sum(axis=0) @ G - np.log(intensities).sum())
    grad_mu = np.full(2, path.horizon, dtype=float)
    grad_A = np.broadcast_to(G, (2, 2)).copy()
    for r in range(2):
        sel = path.marks == r
        if sel.any():
            grad_mu[r] -= (1 / intensities[sel]).sum()
            grad_A[r] -= (H[sel] / intensities[sel, None]).sum(axis=0)
    return cost, np.concatenate([grad_mu, grad_A.ravel()])
