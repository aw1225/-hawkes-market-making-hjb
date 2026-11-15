import numpy as np
from hawkes_mm.process import HawkesParameters
from hawkes_mm.hawkes_hjb import HJBConfig,HawkesHJB
from hawkes_mm.evaluation import scalar_value,hawkes_quote,poisson_quote,poisson_value_history,simulate_policy_rewards
from hawkes_mm.simulation import simulate_ogata


def get_grid(A=None):
    A=np.zeros((2,2)) if A is None else np.asarray(A)
    p=HawkesParameters(np.array([.4,.5]),A,1.2)
    c=HJBConfig(p,T=.5,Q=2,k=(2,2.2),ell=.15,risk=.05,nx=8,ny=8,caps=(2.4,2.5),steps=18)
    return HawkesHJB(c)


def test_scalar_bilinear_matches_affine_function_exactly():
    g=get_grid(); xx,yy=np.meshgrid(g.x,g.y,indexing='ij')
    A=np.stack([xx+2*yy+j for j in range(len(g.c.q))])
    assert abs(scalar_value(g,A,1,[1.13,1.59],0)- (1.13+2*1.59+1+g.c.Q))<1e-12


def test_poisson_and_hawkes_quotes_same_without_excitation_at_baseline():
    g=get_grid();V,H=g.solve(record=True);P=poisson_value_history(g)
    for tau in [0,.1,.3,.4]:
        for q in [-1,0,1]:
            for r in [0,1]:
                a,_=hawkes_quote(g,H,tau,q,r,g.c.process.mu)
                b=poisson_quote(g,P,tau,q,r)
                # Poisson benchmark uses high-accuracy ODE; HJB is Euler-in-time.
                assert abs(a-b)<.002


def test_evaluator_reproducible_and_fills_limit():
    g=get_grid(A=[[.15,.02],[.04,.11]])
    V,H=g.solve(record=True);P=poisson_value_history(g)
    paths=[simulate_ogata(g.c.process,g.c.T,seed=i) for i in range(20)]
    a=simulate_policy_rewards(g,H,P,paths,seed=222)
    b=simulate_policy_rewards(g,H,P,paths,seed=222)
    assert a==b
    assert all(np.isfinite(z['hawkes_reward']) for z in a)
    assert all(z['hawkes_fills']<=len(paths[i].marks) for i,z in enumerate(a))
