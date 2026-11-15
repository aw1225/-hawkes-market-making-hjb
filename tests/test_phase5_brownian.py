"""Phase 5: independent Brownian P&L must not affect mean HJB objective."""
import numpy as np
import pytest
from hawkes_mm.process import HawkesParameters,EventPath
from hawkes_mm.adverse_selection import paired_adverse_evaluation,fixed_adverse_policy


def setup():
    p=HawkesParameters([.9,.7],np.zeros((2,2)),1.2)
    paths=[EventPath([.1],[0],1.) for _ in range(5000)]
    policies=[fixed_adverse_policy('fills',(0.,1000.)),fixed_adverse_policy('no_fills',(1000.,1000.))]
    return p,paths,policies


def run(sigma):
    p,paths,policies=setup()
    return paired_adverse_evaluation(p,policies,paths,T=1.,Q=1,k=(2.,2.),ell=0.,
                   risk=0.,true_jumps=(0.,0.),seed=19,brownian_sigma=sigma)


def test_brownian_regression_and_shared_paired_paths():
    base=run(0.); noisy=run(.7)
    for name in base:
        for k in ['spread_revenue','fill_adverse','compensator','mark_price',
                  'fills','end_q','inventory_time_integral']:
            assert np.array_equal(base[name][k],noisy[name][k])
        assert np.allclose(noisy[name]['reward']-base[name]['reward'],noisy[name]['brownian_pnl'])
    assert np.all(noisy['no_fills']['brownian_pnl']==0.)
    assert np.all(noisy['fills']['inventory_time_integral']==.9)
    assert not np.array_equal(noisy['fills']['reward'],base['fills']['reward'])


def test_conditional_brownian_variance_matches_ito_isometry():
    noisy=run(.7)
    y=noisy['fills']['brownian_pnl']
    assert abs(y.mean())<.04
    assert y.var(ddof=1)==pytest.approx(.7**2*.9,rel=.055)
    assert noisy['fills']['brownian_pnl'].std()>noisy['no_fills']['brownian_pnl'].std()


def test_sigma_validation():
    p,paths,policies=setup()
    with pytest.raises(ValueError,match='brownian_sigma'):
        paired_adverse_evaluation(p,policies,paths[:1],T=1,Q=1,k=(2,2),ell=0,risk=0,
                                  true_jumps=(0,0),brownian_sigma=-.1)
