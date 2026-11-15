"""Independent Phase 4 checks: signs, accounting, analytic controls, monotonicity."""
import numpy as np
import pytest
from scipy.optimize import minimize_scalar
from hawkes_mm.process import HawkesParameters,EventPath
from hawkes_mm.hawkes_hjb import HawkesHJB,HJBConfig
from hawkes_mm.benchmarks import optimal_quote,optimal_gain,poisson_hjb_reference
from hawkes_mm.adverse_selection import (
 poisson_adverse_rhs,poisson_adverse_history,fixed_poisson_adverse_reference,
 exact_intensity_integral_segment,AdversePolicy,fixed_adverse_policy,
 hawkes_adverse_policy,poisson_adverse_policy,paired_adverse_evaluation,pair_difference)


def parameters(A=None):
    return HawkesParameters(np.array([0.9,0.7]),np.zeros((2,2)) if A is None else np.array(A),1.2)


def model(price_jumps=(-.20,.16),steps=160, nx=7,ny=7,boundary='lower'):
    return HawkesHJB(HJBConfig(process=parameters(),T=.8,Q=2,k=(2.,2.2),ell=.12,risk=.04,
               nx=nx,ny=ny,caps=(4.,4.),steps=steps,boundary=boundary,
               price_jumps=price_jumps))


def test_exact_local_quote_and_signs():
    h=model(steps=40)
    _,hist=h.solve(record=True)
    bid,ask=h.quote_surfaces(hist,0)
    i=0;j=0;q=0;row=q+h.c.Q
    # At tau=0 the continuation value is precisely the terminal inventory penalty.
    d_bid=-h.c.ell*((q+1)**2-q*q)-.20
    d_ask=-h.c.ell*((q-1)**2-q*q)-.16
    assert bid[row,i,j]==pytest.approx(max(0,1/2.-d_bid))
    assert ask[row,i,j]==pytest.approx(max(0,1/2.2-d_ask))
    for d in [-1.5,-.2,.1,.9,2.5]:
        # Check the self-contained delta->p(delta)(delta+d) problem.
        for k in [1.1,2.2]:
            opt=optimal_quote(d,k)
            brute=minimize_scalar(lambda x:-np.exp(-k*x)*(x+d),bounds=(0,20),method='bounded')
            assert optimal_gain(d,k)>=-brute.fun-1e-8
            assert optimal_gain(d,k)==pytest.approx(np.exp(-k*opt)*(opt+d))


def test_price_jump_validation():
    c=model().c
    bad={'price_jumps':(+.1,.2)}
    with pytest.raises(ValueError):
        HJBConfig(process=c.process,T=c.T,Q=c.Q,k=c.k,ell=c.ell,risk=c.risk,nx=c.nx,ny=c.ny,
                  caps=c.caps,steps=c.steps,**bad)


def test_poisson_reduction_and_time_refinement():
    h=model(steps=380,nx=5,ny=5)
    V=h.solve()
    ref=poisson_adverse_history(h.c.T,h.c.Q,h.c.k,h.c.ell,h.c.risk,
                                h.c.price_jumps,h.c.process.mu,h.c.steps)
    for q in [-1,0,1]:
        # With A=0 and start lambda=mu, the intensity stays fixed.
        assert h.value_at_initial(V,inventory=q)==pytest.approx(ref[-1,q+h.c.Q],abs=0.001)
    # The zero-jump function is algebraically the previous phase ODE.
    v=np.array([.1,.2,.15,.13,.1]);r=(.8,.9);k=(2.,2.2)
    assert np.allclose(poisson_adverse_rhs(v,r,k,.04,(0,0)),
             __import__('hawkes_mm.benchmarks',fromlist=['poisson_inventory_rhs']).poisson_inventory_rhs(v,r,k,.04))
    h0=model(price_jumps=(0.,0.),steps=100)
    ref0=poisson_hjb_reference(h0.c.Q,h0.c.T,tuple(h0.c.process.mu),h0.c.k,h0.c.ell,h0.c.risk)[1]
    assert abs(h0.value_at_initial(h0.solve())-ref0[h0.c.Q])<0.003


def test_adverse_price_direction_and_monotonicity():
    plain=model((0.,0.),steps=70)
    adv=model((-.18,.15),steps=70)
    # Cost of being adversely selected cannot improve the value in this model.
    assert np.all(adv.solve()<=plain.solve()+1e-11)
    h=adv; V=np.random.default_rng(7).normal(size=(2*h.c.Q+1,h.c.nx,h.c.ny))
    assert np.all(h.step(V,0.15)<=h.step(V+2,0.15)+1e-12)


def test_compensator_and_sample_path_full_accounting():
    p=HawkesParameters([1.,2.],np.zeros((2,2)),1.0)
    ep=EventPath([.25,.55],[0,1],1.0,pre_intensities=np.array([[99.,99.],[99.,99.]]))
    pol=[fixed_adverse_policy('always',(0.,0.)),fixed_adverse_policy('never',(1000.,1000.))]
    x=paired_adverse_evaluation(p,pol,[ep],T=1.,Q=1,k=(2.,2.),ell=0,risk=0,true_jumps=(-.2,.18))
    assert x['never']['reward'][0]==pytest.approx(0.)
    # q=1 from .25 to .55: -int q(lambda_sell*j_sell+lambda_buy*j_buy) dt=-.048
    # order jumps: prefill 0, q * .18 at second event; fill selection -0.2 -0.18
    assert x['always']['reward'][0]==pytest.approx(-.2-.048+.18-.18)
    ep2=EventPath(ep.times,ep.marks,1.,pre_intensities=np.array([[0.,0.],[0.,0.]]))
    y=paired_adverse_evaluation(p,pol,[ep2],T=1.,Q=1,k=(2.,2.),ell=0,risk=0,true_jumps=(-.2,.18))
    assert np.array_equal(x['always']['reward'],y['always']['reward'])
    assert np.array_equal(x['never']['reward'],y['never']['reward'])


def test_nonfill_event_still_excites_true_hawkes_process():
    p=parameters([[.3,.08],[.05,.2]])
    ev=EventPath([.2,.3],[0,1],.6)
    out=paired_adverse_evaluation(p,[fixed_adverse_policy('nofill',(1000.,1000.))],
                                  [ev],T=.6,Q=1,k=(2,2),ell=0,risk=0,true_jumps=(-.2,.2))
    assert out['nofill']['event_count'][0]==2
    assert out['nofill']['reward'][0]==pytest.approx(0.)
    lam=p.mu+p.A[:,0]
    integrated=exact_intensity_integral_segment(lam,p,.1)
    assert integrated[0]>p.mu[0]*.1


def test_zero_adverse_reward_legacy_and_paired_symmetry():
    p=parameters()
    ev=[EventPath([.15,.5],[0,1],.8),EventPath([.12,.4],[1,0],.8)]
    pol=[fixed_adverse_policy('one',(.2,.3)),fixed_adverse_policy('duplicate',(.2,.3))]
    out=paired_adverse_evaluation(p,pol,ev,T=.8,Q=2,k=(2,2),ell=.1,risk=.01,true_jumps=(0.,0.))
    assert np.array_equal(out['one']['reward'],out['duplicate']['reward'])
    assert np.all(out['one']['mark_price']==0.)
    assert np.all(out['one']['compensator']==0.)
    assert pair_difference(out,'one','duplicate')['mean']==0.


def test_poisson_exact_fixed_reward_independent_mc():
    from hawkes_mm.simulation import simulate_ogata
    p=HawkesParameters([1.1,.8],np.zeros((2,2)),1.4)
    T=.85;J=(-.17,.14);offsets=(.45,.4)
    exact=fixed_poisson_adverse_reference(T,1,(2,2),.07,.01,J,p.mu,offsets)
    paths=[simulate_ogata(p,T,seed=10_000+i) for i in range(2800)]
    out=paired_adverse_evaluation(p,[fixed_adverse_policy('fixed',offsets)],paths,
            T=T,Q=1,k=(2,2),ell=.07,risk=.01,true_jumps=J,seed=11)
    vals=out['fixed']['reward']
    se=vals.std(ddof=1)/np.sqrt(len(vals))
    assert abs(vals.mean()-exact) < 4.5*se+0.003
    assert np.any(out['fixed']['fill_adverse']<0)


def test_value_impact_grid_continuity_hawkes():
    p=parameters([[.22,.06],[.05,.2]])
    configs=[]
    for n in [9,17,25]:
        h=HawkesHJB(HJBConfig(p,.4,1,(2,2),.1,.025,n,n,(5.0,5.0),100,price_jumps=(-.1,.1)))
        configs.append(h.value_at_initial(h.solve(),p.mu,inventory=0))
    assert abs(configs[-1]-configs[-2])<abs(configs[-2]-configs[0])+1e-8


def test_policy_uses_own_state_not_true_hidden_preintensities():
    p=parameters()
    h=model(price_jumps=(-.1,.1),steps=30)
    hp=hawkes_adverse_policy('hawkes',h)
    pp=poisson_adverse_policy('poisson',h,p.mu)
    event_times=[.1,.25,.5]; marks=[0,1,1]
    ev0=EventPath(event_times,marks,.8,pre_intensities=np.zeros((3,2)))
    ev1=EventPath(event_times,marks,.8,pre_intensities=np.full((3,2),9.))
    def run(path):return paired_adverse_evaluation(p,[hp,pp],[path],T=.8,Q=2,k=h.c.k,
                          ell=h.c.ell,risk=h.c.risk,true_jumps=h.c.price_jumps,seed=4)
    x,y=run(ev0),run(ev1)
    for name in x:
        assert np.array_equal(x[name]['reward'],y[name]['reward'])
