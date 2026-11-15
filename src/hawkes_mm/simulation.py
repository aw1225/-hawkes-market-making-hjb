"""Independent thinning and Poisson-cluster simulators.

Both generate a *nonstationary-start* path on [0,T] with lambda_0=mu
unless an explicit prehistory intensity is supplied to Ogata's algorithm.
Neither path includes a stationary pre-zero history.
"""
from __future__ import annotations
import numpy as np
from .process import EventPath, HawkesParameters


def pre_event_intensities(path: EventPath, p: HawkesParameters, initial=None) -> np.ndarray:
    lam = p.mu.copy() if initial is None else np.array(initial, dtype=float, copy=True)
    if lam.shape != (2,) or np.any(lam < p.mu):
        raise ValueError("Initial intensity must be at least the baseline componentwise")
    pre = np.empty((len(path.times), 2))
    t_prev = 0.0
    for i, (t, mark) in enumerate(zip(path.times, path.marks)):
        lam = p.intensity_after_decay(lam, float(t - t_prev))
        pre[i] = lam
        lam = lam + p.A[:, mark]
        t_prev = float(t)
    return pre


def simulate_ogata(p: HawkesParameters, horizon: float, seed: int, initial=None,
                   max_events: int = 1_000_000) -> EventPath:
    """Exact thinning between jumps; valid upper bound since intensities decay to mu."""
    if horizon <= 0:
        raise ValueError("Horizon must be positive")
    rng = np.random.default_rng(seed)
    lam = p.mu.copy() if initial is None else np.array(initial, dtype=float, copy=True)
    if lam.shape != (2,) or np.any(lam < p.mu) or np.any(~np.isfinite(lam)):
        raise ValueError("Ogata initial intensity must be finite and >= mu")
    t = 0.0
    times, marks, pre = [], [], []
    while t < horizon:
        bound = float(lam.sum())
        if bound <= 0:
            break
        dt = float(rng.exponential(scale=1.0 / bound))
        if t + dt >= horizon:
            break
        proposed_lam = p.intensity_after_decay(lam, dt)
        total = float(proposed_lam.sum())
        if total > bound * (1 + 1e-12):
            raise ArithmeticError("Invalid upper envelope for Ogata thinning")
        t += dt
        if rng.random() * bound < total:
            mark = 0 if rng.random() * total < proposed_lam[0] else 1
            times.append(t)
            marks.append(mark)
            pre.append(proposed_lam.copy())
            if len(times) > max_events:
                raise RuntimeError("Simulation exceeded event safety limit")
            lam = proposed_lam + p.A[:, mark]
        else:
            lam = proposed_lam
    return EventPath(np.array(times), np.array(marks), horizon,
                     np.array(pre).reshape((-1, 2)))


def simulate_branching(p: HawkesParameters, horizon: float, seed: int,
                       max_events: int = 1_000_000) -> EventPath:
    """Independent immigration/offspring construction with lambda(0)=mu.

    Immigrants are homogeneous Poisson events. Each type-j parent at time s
    generates type-i children according to A[i,j] exp(-beta*(t-s)), t>s.
    Children are generated recursively; offspring are truncated at horizon.
    """
    if horizon <= 0:
        raise ValueError("Horizon must be positive")
    rng = np.random.default_rng(seed)
    nodes: list[tuple[float,int]] = []
    for mark in range(2):
        n = int(rng.poisson(p.mu[mark] * horizon))
        nodes.extend((float(x), mark) for x in rng.uniform(0.0, horizon, size=n))
    i = 0
    while i < len(nodes):
        parent_t, parent_mark = nodes[i]
        i += 1
        remaining = horizon - parent_t
        mass = -np.expm1(-p.beta * remaining)
        for child_mark in range(2):
            expected = p.A[child_mark, parent_mark] * mass / p.beta
            n = int(rng.poisson(expected))
            if n:
                u = rng.random(n)
                delays = -np.log1p(-u * mass) / p.beta
                nodes.extend((parent_t + float(delay), child_mark) for delay in delays)
        if len(nodes) > max_events:
            raise RuntimeError("Cluster simulation exceeded event safety limit")
    nodes.sort(key=lambda x: x[0])
    times = np.array([t for t, _ in nodes], dtype=float)
    marks = np.array([r for _, r in nodes], dtype=int)
    provisional = EventPath(times, marks, horizon)
    return EventPath(times, marks, horizon, pre_event_intensities(provisional, p))
