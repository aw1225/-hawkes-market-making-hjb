"""A two-mark exponential linear Hawkes process with COLUMN excitation convention.

mark 0: market sell, possible bid fill; mark 1: market buy, possible ask fill.
An event of type j adds A[:, j] to the two conditional intensities.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class HawkesParameters:
    mu: np.ndarray
    A: np.ndarray
    beta: float

    def __post_init__(self):
        mu = np.array(self.mu, dtype=float, copy=True)
        A = np.array(self.A, dtype=float, copy=True)
        beta = float(self.beta)
        if mu.shape != (2,) or A.shape != (2, 2):
            raise ValueError("Expected 2 baseline intensities and a 2x2 excitation matrix")
        if not (np.all(np.isfinite(mu)) and np.all(np.isfinite(A)) and np.isfinite(beta)):
            raise ValueError("Non-finite Hawkes parameter")
        if np.any(mu < 0) or np.any(A < 0) or beta <= 0:
            raise ValueError("Need mu >= 0, A >= 0 and beta > 0")
        spectral_radius = max(abs(np.linalg.eigvals(A / beta)))
        if spectral_radius >= 1 - 1e-12:
            raise ValueError("Stationarity requires spectral radius(A/beta) < 1")
        mu.setflags(write=False)
        A.setflags(write=False)
        object.__setattr__(self, "mu", mu)
        object.__setattr__(self, "A", A)
        object.__setattr__(self, "beta", beta)

    @property
    def spectral_radius(self) -> float:
        return float(max(abs(np.linalg.eigvals(self.A / self.beta))))

    @property
    def stationary_mean(self) -> np.ndarray:
        return np.linalg.solve(np.eye(2) - self.A / self.beta, self.mu)

    def intensity_after_decay(self, intensity: np.ndarray, elapsed: float) -> np.ndarray:
        if elapsed < 0:
            raise ValueError("Elapsed time must be nonnegative")
        return self.mu + (np.asarray(intensity) - self.mu) * np.exp(-self.beta * elapsed)


@dataclass(frozen=True)
class EventPath:
    times: np.ndarray
    marks: np.ndarray
    horizon: float
    pre_intensities: np.ndarray | None = None

    def __post_init__(self):
        t = np.array(self.times, dtype=float, copy=True)
        r = np.array(self.marks, dtype=int, copy=True)
        if t.ndim != 1 or r.ndim != 1 or len(t) != len(r):
            raise ValueError("Times and marks must be one-dimensional and equal length")
        if not np.isfinite(self.horizon) or self.horizon <= 0:
            raise ValueError("Horizon must be positive")
        if np.any(~np.isfinite(t)) or np.any(t <= 0) or np.any(t >= self.horizon):
            raise ValueError("All times must be strictly between zero and horizon")
        if len(t) > 1 and np.any(np.diff(t) <= 0):
            raise ValueError("Event times must be strictly increasing")
        if np.any((r != 0) & (r != 1)):
            raise ValueError("Marks must be 0 (sell) or 1 (buy)")
        pre = None
        if self.pre_intensities is not None:
            pre = np.array(self.pre_intensities, dtype=float, copy=True)
            if pre.shape != (len(t), 2) or np.any(pre < 0) or np.any(~np.isfinite(pre)):
                raise ValueError("Invalid pre-event intensities")
            pre.setflags(write=False)
        t.setflags(write=False)
        r.setflags(write=False)
        object.__setattr__(self, "times", t)
        object.__setattr__(self, "marks", r)
        object.__setattr__(self, "pre_intensities", pre)

    @property
    def counts(self) -> np.ndarray:
        return np.bincount(self.marks, minlength=2)
