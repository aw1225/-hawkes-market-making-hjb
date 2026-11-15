import numpy as np
import pytest
from hawkes_mm.process import HawkesParameters,EventPath
from hawkes_mm.hawkes_hjb import HJBConfig,HawkesHJB
from hawkes_mm.model_risk import (make_hawkes_policy,make_poisson_policy,make_fixed_policy,
                                  paired_policy_evaluation,paired_summary)


def setup():
    true=HawkesParameters(np.array([.4,.5]),np.array([[.25,.05],[.03,.2]]),1.2)
    g=HawkesHJB(HJBConfig(process=true,T=.5,Q=2,k=(2.,2.2),ell=.15,risk=.05,nx=8,ny=8,caps=(2.4,2.5),steps=18))
    return true,g


def run(pol,paths=None,seed=44):
    p,g=setup()
    if paths is None:paths=[EventPath(np.array([.1,.2,.4]),np.array([0,1,0]),.5)]
    return paired_policy_evaluation(p,pol,paths,T=.5,Q=2,k=(2.,2.2),ell=.15,risk=.05,seed=seed)


def test_replay_does_not_use_true_hidden_intensity():
    p,g=setup(); a=make_hawkes_policy('oracle',g)
    event=EventPath(np.array([.1,.2,.4]),np.array([0,1,0]),.5)
    tampered=EventPath(event.times,event.marks,.5,np.full((3,2),99.))
    r=run([a],[event]);s=run([a],[tampered])
    for key in r['oracle']:
        np.testing.assert_array_equal(r['oracle'][key],s['oracle'][key])


def test_zero_excitation_matches_assumed_memoryless_quotes_in_limit():
    p=HawkesParameters(np.array([.4,.5]),np.zeros((2,2)),1.2)
    g=HawkesHJB(HJBConfig(p,.5,2,(2.,2.2),.15,.05,9,9,(2.4,2.5),80))
    h=make_hawkes_policy('oracle',g);pois=make_poisson_policy('poisson',g,p.mu)
    paths=[EventPath(np.array([.1,.2,.3,.4]),np.array([0,1,0,1]),.5)]
    r=paired_policy_evaluation(p,[h,pois],paths,T=.5,Q=2,k=(2.,2.2),ell=.15,risk=.05,seed=2)
    assert abs(r['oracle']['sum_offset'][0]-r['poisson']['sum_offset'][0])<.02


def test_identical_policy_has_zero_paired_variance():
    p,g=setup();a=make_hawkes_policy('oracle',g);b=make_hawkes_policy('clone',g)
    paths=[EventPath(np.array([.1,.2]),np.array([0,1]),.5),EventPath(np.array([.22]),np.array([1]),.5)]
    r=run([a,b],paths)
    np.testing.assert_array_equal(r['oracle']['reward'],r['clone']['reward'])
    s=paired_summary(r)
    assert s['clone']['paired_se']==0


def test_misspecified_filter_is_causal_and_changes_policy_actions():
    p,g=setup();z=HawkesParameters(p.mu,np.zeros((2,2)),p.beta)
    wrong=HawkesHJB(HJBConfig(z,.5,2,(2.,2.2),.15,.05,8,8,(2.4,2.5),18))
    a=make_hawkes_policy('oracle',g);b=make_hawkes_policy('zero',wrong)
    path=EventPath(np.array([.05,.09,.12,.18,.24,.33,.41]),np.array([0,0,0,0,1,0,1]),.5)
    r=run([a,b],[path]); assert np.isfinite(r['zero']['reward']).all()
    assert abs(r['oracle']['sum_offset'][0]-r['zero']['sum_offset'][0])>1e-7


def test_full_inventory_blocks_invalid_fills():
    p,g=setup();x=make_fixed_policy('fixed',(0.,0.))
    path=EventPath(np.linspace(.01,.45,35),np.zeros(35,dtype=int),.5)
    r=run([x],[path])
    assert r['fixed']['end_q'][0]==2
    assert r['fixed']['max_abs_q'][0]==2
    assert r['fixed']['fills'][0]==2


def test_mismatched_objectives_and_invalid_options_are_rejected():
    p,g=setup();x=make_hawkes_policy('oracle',g)
    with pytest.raises(ValueError):run([x,x])
    with pytest.raises(ValueError):make_fixed_policy('bad',(-.1,.2))
    with pytest.raises(ValueError):make_poisson_policy('bad',g,[-2,1])
    with pytest.raises(ValueError):paired_summary({'oracle':{'reward':np.array([1.])}})
    with pytest.raises(ValueError):paired_policy_evaluation(p,[x],[EventPath(np.array([]),np.array([],dtype=int),1.)],T=.5,Q=2,k=(2.,2.2),ell=.15,risk=.05)


def test_reproducible_fills_and_monte_carlo_seed_control():
    p,g=setup(); pol=[make_hawkes_policy('oracle',g),make_fixed_policy('fixed',(.5,.5))]
    paths=[EventPath(np.linspace(.05,.45,7),np.array([0,1,0,1,0,1,0]),.5) for _ in range(5)]
    a=run(pol,paths); b=run(pol,paths)
    for name in a:
        for key in a[name]:np.testing.assert_array_equal(a[name][key],b[name][key])
    c=run(pol,paths,seed=37)
    assert not np.array_equal(a['fixed']['fills'],c['fixed']['fills'])


def test_poisson_benchmark_with_stationary_means():
    p,g=setup()
    x=make_poisson_policy('stationary',g,p.stationary_mean)
    assert x.values.shape==(g.c.steps+1,5)
    assert np.all(np.isfinite(x.values))


def test_fixed_poisson_reference_no_orders():
    from hawkes_mm.model_risk import fixed_poisson_reference
    for q in [-2,0,1,2]:
        val=fixed_poisson_reference(T=2,Q=2,k=(2.,2.2),rates=(0.,0.),offsets=(.5,.6),ell=.25,risk=.1,initial_inventory=q)
        assert abs(val-(-.25*q*q-.1*q*q*2))<1e-11


def test_fixed_poisson_reference_matches_integral_without_inventory_limit():
    from hawkes_mm.model_risk import fixed_poisson_reference
    # Q=1 and T tiny -> at q=0 every first fill eligible; first derivative is known.
    dt=1e-5; rates=(.8,.6);offs=(.4,.6);kk=(2.,3.)
    val=fixed_poisson_reference(dt,1,kk,rates,offs,ell=0,risk=0)
    linear=dt*sum(rates[j]*np.exp(-kk[j]*offs[j])*offs[j] for j in [0,1])
    assert abs(val-linear)<1e-9


def test_fixed_reference_versus_replay_mc_with_exact_reward():
    from hawkes_mm.model_risk import fixed_poisson_reference
    from hawkes_mm.simulation import simulate_ogata
    p=HawkesParameters(np.array([.9,.8]),np.zeros((2,2)),1.3)
    paths=[simulate_ogata(p,1.5,seed=4000+i) for i in range(3000)]
    r=paired_policy_evaluation(p,[make_fixed_policy('fixed',(.5,.5))],paths,
                                T=1.5,Q=2,k=(2.,2.),ell=.2,risk=.05,seed=130)
    x=r['fixed']['reward']; exact=fixed_poisson_reference(1.5,2,(2.,2.),p.mu,(.5,.5),.2,.05)
    se=float(x.std(ddof=1)/np.sqrt(len(x)))
    assert abs(x.mean()-exact)<4.5*se+1e-3
