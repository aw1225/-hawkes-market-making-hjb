"""Bounded fixed-decay maximum likelihood fit for a linear Hawkes process.

The row-sum condition A[i,:].sum() <= rho_max*beta is a SUFFICIENT stability
restriction (not necessary). Fixed-beta identification is an intentionally limited
research baseline, not an empirical production calibration.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy.optimize import minimize, LinearConstraint, Bounds
from .process import EventPath, HawkesParameters
from .likelihood import memory_features, neg_loglike_and_grad


@dataclass(frozen=True)
class CalibrationResult:
    params: HawkesParameters
    success: bool
    message: str
    nll: float
    grad_inf: float
    iterations: int


def fit_fixed_beta(path: EventPath, beta: float, rho_max: float = 0.97,
                   maxiter: int = 1500) -> CalibrationResult:
    if beta <= 0 or not (0 < rho_max < 1):
        raise ValueError("Invalid beta or row-sum restriction")
    H = memory_features(path, beta)
    G = np.bincount(path.marks,
                    weights=(-np.expm1(-beta * (path.horizon - path.times))) / beta,
                    minlength=2)
    rates = np.maximum(path.counts / path.horizon, 1e-3)
    start = np.r_[rates * 0.8, np.full(4, 0.08 * beta)].astype(float)
    constraint_matrix = np.zeros((2, 6))
    constraint_matrix[0, 2:4] = 1
    constraint_matrix[1, 4:6] = 1
    lc = LinearConstraint(constraint_matrix, -np.inf, rho_max * beta)
    lower = np.array([1e-8, 1e-8, 0, 0, 0, 0], dtype=float)
    upper = np.full(6, np.inf)
    bounds = Bounds(lower, upper)
    def f_and_g(theta):
        return neg_loglike_and_grad(theta, path, beta, H, G)
    res = minimize(f_and_g, start, jac=True, method="SLSQP", bounds=bounds,
                   constraints=[lc], options={"maxiter": maxiter, "ftol": 1e-10})
    if np.any(res.x[:2] <= 0) or np.any(res.x[2:] < -1e-8):
        raise RuntimeError("Calibration failed constraints")
    par = HawkesParameters(np.maximum(res.x[:2], 1e-8),
                           np.maximum(res.x[2:].reshape(2,2), 0), beta)
    _, grad = f_and_g(res.x)
    # Raw unconstrained gradient can be nonzero at a constrained optimum.
    return CalibrationResult(par, bool(res.success), str(res.message), float(res.fun),
                             float(np.max(np.abs(grad))), int(res.nit))
