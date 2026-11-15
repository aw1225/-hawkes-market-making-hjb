"""Causal conditional count forecasts for observed signed execution timestamps.

These models describe two *observed bin counts*, not latent parent orders or
the marginal of a continuously observed Hawkes process. Conditional on past
observed bins, the two current counts are independent Poisson variables. The
joint count log probability is therefore a proper, exactly evaluated score for
this explicitly specified discrete-time observation model.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.signal import lfilter
from scipy.special import gammaln, logsumexp


SESSION_START_NS = 34_200_000_000_000
SESSION_END_NS = 57_600_000_000_000


def count_timestamp_groups(times_ns, marks, width_ns: int) -> np.ndarray:
    """Count each distinct signed timestamp once, retaining all bins and marks.

    Callers must discard ambiguous mixed-sign timestamps before this function.
    Input timestamps must be strictly increasing; no first-in-bin censoring is
    performed. Session bounds are [09:30,16:00) in exchange-clock nanoseconds.
    """
    t = np.asarray(times_ns, dtype=np.int64)
    r = np.asarray(marks, dtype=np.int64)
    span = SESSION_END_NS - SESSION_START_NS
    if not isinstance(width_ns, (int, np.integer)) or width_ns <= 0 or span % width_ns:
        raise ValueError("width must be a positive integral divisor of session")
    if t.ndim != 1 or r.shape != t.shape or np.any((r < 0) | (r > 1)):
        raise ValueError("invalid marked timestamps")
    if np.any(np.diff(t) <= 0) or np.any(t < SESSION_START_NS) or np.any(t >= SESSION_END_NS):
        raise ValueError("timestamps must be sorted, distinct and in session")
    n = span // width_ns
    out = np.zeros((n, 2), dtype=np.int64)
    np.add.at(out, ((t - SESSION_START_NS) // width_ns, r), 1)
    return out


def clock_design(n_bins: int, degree: int) -> np.ndarray:
    """Fixed whole-session clock coordinates; no held-out labels are used."""
    if degree not in (0, 2) or n_bins < 1:
        raise ValueError("degree must be 0 or 2 and bins nonempty")
    x = 2 * ((np.arange(n_bins, dtype=float) + .5) / n_bins) - 1
    return np.ones((n_bins, 1)) if degree == 0 else np.column_stack((np.ones(n_bins), x, x*x))


def causal_memory(counts: np.ndarray, beta: float, width_s: float) -> np.ndarray:
    """H[b,j] = sum_{a<b} exp[-beta*width*(b-1-a)] count[a,j]."""
    y = np.asarray(counts, dtype=float)
    if y.ndim != 2 or y.shape[1] != 2 or np.any(y < 0) or not np.isfinite(y).all():
        raise ValueError("counts must be finite nonnegative two-mark array")
    if beta <= 0 or width_s <= 0 or not np.isfinite([beta, width_s]).all():
        raise ValueError("positive finite beta and width required")
    h = np.zeros_like(y)
    decay = np.exp(-beta * width_s)
    if len(y) > 1:
        for j in (0, 1):
            h[1:, j] = lfilter([1.], [1., -decay], y[:-1, j])
    return h


def offspring_weights(z: np.ndarray, cap: float = .95) -> np.ndarray:
    """Nonnegative column-substochastic reproduction matrix (column sum < cap)."""
    zz = np.asarray(z, dtype=float)
    if zz.shape != (2, 2) or not np.isfinite(zz).all() or not 0 < cap < 1:
        raise ValueError("two-by-two finite logits required")
    logits = np.vstack((zz, np.zeros(2)))
    return cap * np.exp(logits - logsumexp(logits, axis=0, keepdims=True))[:2]


@dataclass(frozen=True)
class CountModel:
    degree: int
    theta: np.ndarray
    beta: float | None = None
    logits: np.ndarray | None = None
    cap: float = .95

    def __post_init__(self):
        if self.degree not in (0, 2) or np.shape(self.theta) != (2, self.degree + 1):
            raise ValueError("wrong baseline shape")
        if not np.isfinite(self.theta).all():
            raise ValueError("nonfinite baseline")
        if (self.beta is None) != (self.logits is None):
            raise ValueError("beta and logits must occur together")
        if self.beta is not None:
            if self.beta <= 0 or not np.isfinite(self.beta):
                raise ValueError("positive finite beta required")
            offspring_weights(self.logits, self.cap)


def forecast_means(model: CountModel, counts: np.ndarray, width_s: float) -> np.ndarray:
    """One-step means; current bin count never enters its own prediction."""
    y = np.asarray(counts, dtype=float)
    b = clock_design(len(y), model.degree)
    baseline = np.exp(np.clip(b @ model.theta.T, -30., 30.))
    if model.beta is None:
        return baseline
    h = causal_memory(y, model.beta, width_s)
    gain = -np.expm1(-model.beta * width_s)
    return baseline + gain * h @ offspring_weights(model.logits, model.cap).T


def count_log_score(counts: np.ndarray, means: np.ndarray, start: int, stop: int) -> float:
    """Exact conditional product-Poisson log score, including factorial terms."""
    y = np.asarray(counts, dtype=float)[start:stop]
    m = np.asarray(means, dtype=float)[start:stop]
    if y.ndim != 2 or y.shape[1] != 2 or y.shape != m.shape or start < 0 or stop <= start:
        raise ValueError("invalid score window")
    if np.any(y < 0) or np.any(y != np.floor(y)) or np.any(m <= 0) or not np.isfinite(y).all() or not np.isfinite(m).all():
        raise ValueError("invalid count or mean")
    return float(np.sum(y * np.log(m) - m - gammaln(y + 1)))


def negative_binomial_log_score(counts: np.ndarray, means: np.ndarray,
                                shapes: np.ndarray, start: int, stop: int) -> float:
    """Product-NB log score, with E[Y]=m and Var[Y]=m+m^2/shape.

    The two positive shape parameters apply to the two observed count marks.
    Shape is estimated from morning data only by ``fit_nb_shapes``.
    """
    y = np.asarray(counts, dtype=float)[start:stop]
    m = np.asarray(means, dtype=float)[start:stop]
    r = np.asarray(shapes, dtype=float)
    if (y.ndim != 2 or y.shape[1] != 2 or y.shape != m.shape or r.shape != (2,)
            or start < 0 or stop <= start or np.any(y < 0) or np.any(y != np.floor(y))
            or np.any(m <= 0) or np.any(r <= 0)
            or not np.isfinite(y).all() or not np.isfinite(m).all() or not np.isfinite(r).all()):
        raise ValueError("invalid negative-binomial score inputs")
    lr = np.log1p(m/r)
    terms = gammaln(y+r)-gammaln(r)-gammaln(y+1) + y*(np.log(m)-np.log(r))-(y+r)*lr
    return float(np.sum(terms))


def fit_nb_shapes(counts: np.ndarray, means: np.ndarray, train_stop: int) -> np.ndarray:
    """Profile each NB shape against morning counts, holding causal means fixed."""
    y = np.asarray(counts, dtype=float)
    m = np.asarray(means, dtype=float)
    if (y.ndim != 2 or y.shape[1] != 2 or m.shape != y.shape
            or not 1 <= train_stop <= len(y) or np.any(y < 0)
            or np.any(y != np.floor(y)) or np.any(m <= 0)
            or not np.isfinite(y).all() or not np.isfinite(m).all()):
        raise ValueError("invalid shape-fit input")
    shapes = np.empty(2)
    for j in (0, 1):
        def objective(log_shape):
            r = np.exp(log_shape)
            yy = y[:train_stop, j]
            mm = m[:train_stop, j]
            lr = np.log1p(mm/r)
            ll = gammaln(yy+r)-gammaln(r)-gammaln(yy+1)
            ll += yy*(np.log(mm)-log_shape)-(yy+r)*lr
            return -float(np.sum(ll))
        opt = minimize_scalar(objective, bounds=(np.log(.03), np.log(1e5)),
                              method="bounded", options={"xatol": 1e-5, "maxiter": 80})
        if not opt.success:
            raise RuntimeError("negative-binomial shape fit failed")
        shapes[j] = np.exp(opt.x)
    return shapes


def _start_logits(label: str) -> np.ndarray:
    if label == "weak":
        return np.full((2, 2), -7.)
    if label == "self":
        return np.array([[-1.3, -3.5], [-3.5, -1.3]])
    if label == "cross":
        return np.array([[-3.5, -1.3], [-1.3, -3.5]])
    raise ValueError("unknown deterministic start")


def fit_count_model(counts: np.ndarray, width_s: float, degree: int,
                    fit_stop: int, beta: float | None = None,
                    starts: tuple[str, ...] = ("weak", "self", "cross"),
                    maxiter: int = 150, cap: float = .95) -> tuple[CountModel, list[dict]]:
    """Maximum conditional likelihood using only bins strictly before fit_stop.

    Different initialisations are compared by *fit* score, never test score.
    A fixed beta is supplied by an external training-only grid search.
    """
    y = np.asarray(counts, dtype=float)
    if (y.ndim != 2 or y.shape[1] != 2 or not np.isfinite(y).all()
            or np.any(y < 0) or np.any(y != np.floor(y))):
        raise ValueError("invalid counts")
    if not 2 <= fit_stop <= len(y) or width_s <= 0 or maxiter < 1 or not 0 < cap < 1:
        raise ValueError("invalid fit window or budget")
    b = clock_design(len(y), degree)[:fit_stop]
    yy = y[:fit_stop]
    theta0 = np.zeros((2, degree+1))
    theta0[:, 0] = np.log(np.maximum(yy.mean(axis=0), 1e-8))
    if beta is not None:
        h = causal_memory(y, beta, width_s)[:fit_stop]
        h *= -np.expm1(-beta * width_s)
        labels = starts
    else:
        h = None
        labels = ("baseline",)
    bounds = ([( -12., 6.)] + [(-6., 6.)] * degree) * 2
    if beta is not None:
        bounds += [(-9., 9.)] * 4
    constant = gammaln(yy + 1).sum()
    scale = float(fit_stop)

    def objective(p):
        theta = p[:2*(degree+1)].reshape(2, degree+1)
        base = np.exp(np.clip(b @ theta.T, -30., 30.))
        if beta is None:
            m = base
            weights = None
        else:
            weights = offspring_weights(p[2*(degree+1):].reshape(2, 2), cap)
            m = base + h @ weights.T
        d = yy/m - 1.
        ll = np.sum(yy*np.log(m)-m) - constant
        gt = (d*base).T @ b
        if beta is None:
            grad = gt.ravel()
        else:
            gw = d.T @ h
            prob = weights/cap
            gz = weights * (gw - np.sum(prob*gw, axis=0)[None, :])
            grad = np.r_[gt.ravel(), gz.ravel()]
        return -float(ll)/scale, -grad/scale

    trials = []
    best = None
    best_ll = -np.inf
    for label in labels:
        p0 = theta0.ravel() if beta is None else np.r_[theta0.ravel(), _start_logits(label).ravel()]
        opt = minimize(objective, p0, method="L-BFGS-B", jac=True, bounds=bounds,
                       options={"maxiter": maxiter, "ftol": 1e-10, "gtol": 1e-8, "maxls": 30})
        ll = -float(opt.fun)*scale
        trials.append({"start": label, "fit_log_score": ll, "converged": bool(opt.success),
                       "iterations": int(opt.nit)})
        if np.isfinite(ll) and (best is None or ll > best_ll):
            best_ll = ll
            best = opt.x.copy()
    if best is None:
        raise RuntimeError("all optimizer starts failed")
    model = CountModel(degree, best[:2*(degree+1)].reshape(2, degree+1), beta,
                       None if beta is None else best[2*(degree+1):].reshape(2, 2), cap)
    return model, trials


def adaptive_count_means(counts: np.ndarray, width_s: float, train_stop: int,
                         window_s: float, prior_s: float = 300.) -> np.ndarray:
    """Trailing-count Poisson means with a frozen morning prior and no lookahead."""
    y = np.asarray(counts, dtype=float)
    if y.ndim != 2 or y.shape[1] != 2 or np.any(y < 0) or not np.isfinite(y).all():
        raise ValueError("invalid counts")
    if not 1 <= train_stop < len(y) or min(width_s, window_s, prior_s) <= 0:
        raise ValueError("invalid adaptive forecast parameters")
    cumulative = np.vstack((np.zeros(2), np.cumsum(y, axis=0)))
    prior = np.maximum(y[:train_stop].mean(axis=0), 1e-8)
    lookback = max(1, int(round(window_s/width_s)))
    prior_bins = prior_s/width_s
    b = np.arange(len(y))
    begin = np.maximum(0, b-lookback)
    exposure = b-begin
    m = (cumulative[b]-cumulative[begin] + prior_bins*prior)/(exposure[:, None]+prior_bins)
    return m
