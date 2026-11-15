"""Closed-form residual check with Hawkes jumps that cross the cap."""
import numpy as np

from hawkes_mm.benchmarks import optimal_gain
from hawkes_mm.hawkes_hjb import HJBConfig, HawkesHJB
from hawkes_mm.phase10d_bernstein import _prism_bernstein_bounds, _split_axis
from hawkes_mm.process import HawkesParameters


def test_no_fill_candidate_has_independent_hawkes_residual_across_exit():
    p = HawkesParameters(np.array([.4, .3]),
                         np.array([[.4, .25], [.1, .3]]), 1.)
    c = HJBConfig(p, T=.5, Q=1, k=(2., 2.2), ell=.1, risk=.03,
                  nx=3, ny=3, caps=(1.1, 1.), steps=10,
                  boundary="lower", price_jumps=(-.1, .12))
    h = HawkesHJB(c)
    dt = c.T/c.steps
    q = c.q[:, None, None]
    base = np.ones((1, c.nx, c.ny))
    U = np.stack((-(c.ell+c.risk*0.)*q*q*base,
                  -(c.ell+c.risk*dt)*q*q*base))
    # The second source cell includes regions where one or both mark jumps
    # leave the intensity rectangle. Partition at every shifted cap/knot.
    xs = _split_axis(h.x, h.x[1], h.x[2], p.A[0], 1)
    ys = _split_axis(h.y, h.y[1], h.y[2], p.A[1], 1)
    rng = np.random.default_rng(23)
    saw_exit = False
    for xl, xh in zip(xs[:-1], xs[1:]):
        for yl, yh in zip(ys[:-1], ys[1:]):
            lo, hi = _prism_bernstein_bounds(U, h, 1, 1, xl, xh, yl, yh,
                                             0., dt, c.Q)  # q=0
            for _ in range(4):
                t = rng.uniform(0., dt)
                x = rng.uniform(xl, xh)
                y = rng.uniform(yl, yh)
                penalty = c.ell+c.risk*t
                direct = -(x*optimal_gain(-penalty+c.price_jumps[0], c.k[0])
                           + y*optimal_gain(-penalty-c.price_jumps[1], c.k[1]))
                assert lo-1e-10 <= direct <= hi+1e-10
                saw_exit |= x+p.A[0, 0] > c.caps[0] or y+p.A[1, 1] > c.caps[1]
    assert saw_exit
