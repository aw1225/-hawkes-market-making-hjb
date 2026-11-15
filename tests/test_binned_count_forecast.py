"""Independent checks of the observed-count protocol and solvable HJB case."""
import math
import numpy as np
import pytest

from hawkes_mm.binned_count_forecast import (
    CountModel, SESSION_START_NS, adaptive_count_means, causal_memory,
    count_log_score, count_timestamp_groups, fit_count_model, forecast_means,
    negative_binomial_log_score, fit_nb_shapes, offspring_weights,
)
from hawkes_mm.adverse_selection import poisson_adverse_history
from hawkes_mm.phase10c_residual import certify_poisson_ode


def test_count_bins_keep_multiplicity_and_both_marks():
    s = SESSION_START_NS
    t = np.array([s+1, s+2, s+100, s+500_000_001, s+500_000_002], np.int64)
    r = np.array([0, 0, 1, 1, 1])
    y = count_timestamp_groups(t, r, 500_000_000)
    assert y[:2].tolist() == [[2, 1], [0, 2]]
    assert y.sum() == 5
    with pytest.raises(ValueError):
        count_timestamp_groups(np.array([s+2, s+1]), np.array([0, 1]), 500_000_000)


def test_conditional_poisson_log_score_matches_hand_probability():
    y = np.array([[0, 2], [1, 0]])
    m = np.array([[.5, 1.5], [2., 3.]])
    expected = (-.5 + 2*math.log(1.5)-1.5-math.log(2)
                + math.log(2)-2-3)
    assert count_log_score(y, m, 0, 2) == pytest.approx(expected)


def test_negative_binomial_geometric_case_and_poisson_limit():
    y = np.array([[0, 2], [1, 0]], dtype=float)
    m = np.array([[.5, 1.5], [2., 3.]])
    # Shape 1 gives the geometric pmf P(Y=y)=m^y/(1+m)^(y+1).
    exact = float(np.sum(y*np.log(m)-(y+1)*np.log1p(m)))
    assert negative_binomial_log_score(y, m, np.ones(2), 0, 2) == pytest.approx(exact)
    assert negative_binomial_log_score(y, m, np.full(2, 1e7), 0, 2) == pytest.approx(
        count_log_score(y, m, 0, 2), abs=2e-6)
    fitted = fit_nb_shapes(y, m, 2)
    assert fitted.shape == (2,) and np.all(fitted > 0)


def test_memory_forecast_uses_only_previous_bins():
    y = np.array([[1, 0], [2, 1], [0, 3], [4, 0], [0, 0]], float)
    beta = math.log(2)
    h = causal_memory(y, beta, 1.)
    assert h[0].tolist() == [0, 0]
    assert h[1].tolist() == [1, 0]
    assert h[2].tolist() == [2.5, 1]
    model = CountModel(0, np.log(np.array([[.8], [1.1]])), beta,
                       np.array([[-1.3, -3.5], [-3.5, -1.3]]))
    m1 = forecast_means(model, y, 1.)
    modified = y.copy()
    modified[3:] += 1000
    m2 = forecast_means(model, modified, 1.)
    np.testing.assert_allclose(m1[:4], m2[:4])
    assert np.all(offspring_weights(model.logits).sum(axis=0) < .95)
    assert np.all(offspring_weights(model.logits, .8).sum(axis=0) < .8)
    with pytest.raises(ValueError):
        offspring_weights(model.logits, 1.1)


def test_adaptive_forecast_is_strictly_causal():
    y = np.array([[0, 1], [2, 0], [1, 3], [4, 1], [0, 0], [2, 2]], float)
    m1 = adaptive_count_means(y, 1., 3, 2., 1.)
    altered = y.copy()
    altered[4:] += 10
    m2 = adaptive_count_means(altered, 1., 3, 2., 1.)
    np.testing.assert_allclose(m1[:5], m2[:5])


def test_multistart_fit_has_finite_proper_score():
    y = np.array([[0, 1], [2, 0], [1, 1], [0, 2], [3, 0], [1, 1],
                  [0, 2], [2, 1], [1, 0], [0, 1], [1, 1], [2, 0]], float)
    model, trials = fit_count_model(y, 1., 0, 10, beta=.2,
                                    starts=("weak", "self", "cross"), maxiter=50)
    assert len(trials) == 3
    assert all(math.isfinite(t["fit_log_score"]) for t in trials)
    assert count_log_score(y, forecast_means(model, y, 1.), 0, 10) == pytest.approx(
        max(t["fit_log_score"] for t in trials), abs=1e-7)


def test_one_sided_poisson_continuous_value_inside_residual_enclosure():
    """Exact V_0(t)=log(1+mu*t/e)/k for one possible bid fill."""
    mu, k, T = .7, 2., 1.2
    history = poisson_adverse_history(T, 1, (k, k), 0., 0., (0., 0.),
                                      np.array([mu, 0.]), 80)
    exact = math.log1p(mu*T/math.e)/k
    assert history[-1, 1] == pytest.approx(exact, abs=2e-10)
    enclosure = certify_poisson_ode(1, T, (mu, 0.), (k, k), 0., 0., history)
    assert enclosure.continuous_stopped_lower-1e-12 <= exact
    assert exact <= enclosure.continuous_stopped_upper+1e-12
    assert enclosure.continuous_stopped_upper-enclosure.continuous_stopped_lower < .03
