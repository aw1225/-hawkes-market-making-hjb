"""Phase 6: independent conditional-on-order-flow evaluation of fixed policies.

Integrates out every *fill uniform* exactly with a forward inventory-state
probability recursion, rather than drawing fills in the original evaluator.
For a frozen event history the quote at each possible inventory is causal and
nonanticipative. Every exogenous event moves the midprice and Hawkes state,
including when the order is not filled. Compensator and inventory penalties
are integrated analytically between observed events. Independent Brownian
price increments are integrated out in the *expected* objective.

The result is Rao--Blackwellised over fills and Brownian increments. It remains
random across Hawkes order histories; it is not an exact unconditional HJB
value, a certified error enclosure, or a market-data validation.
"""
from __future__ import annotations
from collections.abc import Sequence
import numpy as np

from .process import EventPath, HawkesParameters
from .simulation import pre_event_intensities
from .adverse_selection import AdversePolicy, exact_intensity_integral_segment, _quote


def conditional_policy_evaluation(
    true_model: HawkesParameters,
    policies: Sequence[AdversePolicy],
    paths: Sequence[EventPath],
    *,
    T: float, Q: int, k: tuple[float, float], ell: float, risk: float,
    true_jumps: tuple[float, float], initial_inventory: int = 0,
) -> dict[str, dict[str, np.ndarray]]:
    """Return per-history conditional mean rewards and fill-Bernoulli diagnostics.

    ``reward`` is E[J | marked order history] after integrating all fills and
    any independent Brownian noise out. The finite-inventory transition is
    exact conditional on the selected history and frozen policy quotes.

    ``brownian_variance_conditional_mean`` = sigma-free E[int q_t^2 dt | N]
    and supports an independent Itô-isometry check after multiplying by
    sigma**2, but is not itself the variance of the full objective.
    """
    if T <= 0 or Q < 0 or not (-Q <= initial_inventory <= Q):
        raise ValueError('invalid horizon or inventory restriction')
    if ell < 0 or risk < 0 or len(k) != 2 or min(k) <= 0:
        raise ValueError('invalid objective parameters')
    jumps = np.asarray(true_jumps, dtype=float)
    if jumps.shape != (2,) or not np.all(np.isfinite(jumps)) or jumps[0] > 0 or jumps[1] < 0:
        raise ValueError('invalid compensated price jumps')
    if not policies or len({p.name for p in policies}) != len(policies):
        raise ValueError('policy names must be unique and nonempty')
    for policy in policies:
        if policy.grid is not None:
            c = policy.grid.c
            if not (abs(c.T - T) < 1e-12 and c.Q == Q and c.k == tuple(k)
                    and abs(c.ell - ell) < 1e-12 and abs(c.risk - risk) < 1e-12):
                raise ValueError('policy objective/constraints differ')
    states = np.arange(-Q, Q + 1, dtype=float)
    nstates = len(states)
    output = {p.name: {'reward': [], 'mean_fills': [], 'mean_terminal_q': [],
                        'mean_terminal_q2': [], 'mean_inventory_time_integral': [],
                        'mean_overflow_events': []} for p in policies}

    for path in paths:
        if not isinstance(path, EventPath) or abs(path.horizon - T) > 1e-12:
            raise ValueError('invalid event history or horizon')
        # Do not read path.pre_intensities. True and assumed states reconstructed
        # separately, using *only* the history and respective parameter vector.
        observed = EventPath(path.times, path.marks, path.horizon)
        assumed = {p.name: pre_event_intensities(observed, p.grid.c.process)
                   for p in policies if p.kind == 'hawkes'}
        true_lam = true_model.mu.copy()
        tprev = 0.0
        # The true intensity path is exogenous, identical across every policy.
        segments = []
        for event_time, mark in zip(path.times, path.marks):
            dt = float(event_time - tprev)
            integrated = exact_intensity_integral_segment(true_lam, true_model, dt)
            segments.append((dt, integrated))
            true_lam = true_model.intensity_after_decay(true_lam, dt) + true_model.A[:, int(mark)]
            tprev = float(event_time)
        last_dt = T - tprev
        last_integral = exact_intensity_integral_segment(true_lam, true_model, last_dt)

        for policy in policies:
            weights = np.zeros(nstates, dtype=float)
            weights[initial_inventory + Q] = 1.0
            reward = 0.0
            fills = 0.0
            integrated_q2 = 0.0
            overflow = 0.0
            for j, (event_time, mark) in enumerate(zip(path.times, path.marks)):
                r = int(mark)
                dq = 1 if r == 0 else -1
                dt, comp_int = segments[j]
                eq = float(weights @ states)
                eq2 = float(weights @ (states ** 2))
                integrated_q2 += eq2 * dt
                # Baseline q*dS earns q*j on EVERY order (including nonfills),
                # with offsetting continuous predictable compensator.
                reward -= risk * eq2 * dt
                reward -= eq * float(comp_int @ jumps)
                reward += eq * jumps[r]

                updated = weights.copy()
                for i, q in enumerate(range(-Q, Q + 1)):
                    if weights[i] == 0.0 or not (0 <= i + dq < nstates):
                        continue
                    pre = assumed[policy.name][j] if policy.kind == 'hawkes' else None
                    delta, outside = _quote(policy, T - float(event_time), q, r, pre)
                    overflow += weights[i] * float(outside)
                    if not np.isfinite(delta):
                        continue
                    if delta < 0:
                        raise ArithmeticError('negative quote in a nonnegative quote policy')
                    pfill = float(np.exp(-k[r] * delta))
                    mass = weights[i] * pfill
                    fills += mass
                    reward += mass * (delta + dq * jumps[r])
                    updated[i] -= mass
                    updated[i + dq] += mass
                weights = updated
                if abs(float(weights.sum()) - 1.0) > 1e-10 or weights.min() < -1e-12:
                    raise ArithmeticError('probability mass not preserved')

            eq = float(weights @ states)
            eq2 = float(weights @ (states ** 2))
            integrated_q2 += eq2 * last_dt
            reward -= risk * eq2 * last_dt
            reward -= eq * float(last_integral @ jumps)
            reward -= ell * eq2
            d = output[policy.name]
            for key, value in [('reward', reward), ('mean_fills', fills),
                               ('mean_terminal_q', eq), ('mean_terminal_q2', eq2),
                               ('mean_inventory_time_integral', integrated_q2),
                               ('mean_overflow_events', overflow)]:
                d[key].append(value)
    return {name: {key: np.asarray(value, dtype=float) for key, value in fields.items()}
            for name, fields in output.items()}


def paired_conditional_summary(raw: dict, reference: str) -> dict:
    """Descriptive paired standard errors over independent exogenous paths."""
    ref = raw[reference]['reward']
    if len(ref) < 2:
        raise ValueError('at least two independent paths needed')
    out = {}
    for name, data in raw.items():
        d = ref - data['reward']
        se = float(np.std(d, ddof=1) / np.sqrt(len(d)))
        out[name] = {
            'n': len(d),
            'mean_reward': float(np.mean(data['reward'])),
            'matched_minus_comparator': float(np.mean(d)),
            'paired_se': se,
            'paired_ci95': [float(np.mean(d) - 1.96 * se), float(np.mean(d) + 1.96 * se)],
        }
    return out
