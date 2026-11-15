import numpy as np
import pytest
from scipy.optimize import approx_fprime
from hawkes_mm.empirical_phase8 import (
    design,excitation_memory,integrated_memory,branching_matrix,Model,
    likelihood,fit_poisson,fit_hawkes_beta_grid,residual_diagnostics,
    compare_session,pre_memory_at,coarsen_by_time_mark,
)


def test_marked_poisson_exact_constant_likelihood():
    t=np.array([1.,3.,7.]);m=np.array([0,1,0]);theta=np.log([2.,4.]).reshape(2,1)
    mm=Model('poisson',0,theta)
    val=likelihood(mm,t,m,0,10)
    assert val==pytest.approx(2*np.log(2)+np.log(4)-60.)


def test_history_is_strictly_pre_event():
    t=np.array([1.,2.,4.]);mark=np.array([0,1,0]);x=excitation_memory(t,mark,1.,start=0.)
    assert x[0].tolist()==[0.,0.]
    assert x[1,0]==pytest.approx(np.exp(-1))
    assert x[2,0]==pytest.approx(np.exp(-3))
    assert x[2,1]==pytest.approx(np.exp(-2))


def test_event_integral_exact_with_prefix_history():
    t=np.array([1.,2.,4.]);mark=np.array([0,1,0]); beta=.4
    x=excitation_memory(t,mark,beta,start=0.)
    exact=integrated_memory(t,mark,x,beta,1.5,5.)
    expected=np.array([np.exp(-beta*.5)*(1-np.exp(-beta*3.5))/beta +
                       (1-np.exp(-beta*1.))/beta,
                       (1-np.exp(-beta*3.))/beta])
    assert exact==pytest.approx(expected)


def test_numerical_gradient_poisson():
    t=np.array([.3,.5,.9,1.4,1.9])+34200.;m=np.array([0,1,1,0,1]);a,b=34200.,34202.
    p=np.array([0.,.3,-.1,-.5,.2,.1]);
    def fun(p):return likelihood(Model('p',2,p.reshape(2,3)),t,m,a,b)
    ll,g=likelihood(Model('p',2,p.reshape(2,3)),t,m,a,b,with_gradient=True)
    assert g==pytest.approx(approx_fprime(p,fun,1e-6),abs=3e-5)


def test_numerical_gradient_hawkes():
    t=np.array([.1,.31,.5,.56,.9,1.4,1.9])+34200.;m=np.array([0,1,1,0,1,0,1]);beta=1.7
    p=np.array([0.,.3,-.1,-.5,.2,.1,-1.1,-2.,-1.5,-.8]);
    def fun(p):
        mm=Model('h',2,p[:6].reshape(2,3),beta,p[6:].reshape(2,2))
        return likelihood(mm,t,m,34200,34202)
    m0=Model('h',2,p[:6].reshape(2,3),beta,p[6:].reshape(2,2))
    _,g=likelihood(m0,t,m,34200,34202,with_gradient=True)
    assert g==pytest.approx(approx_fprime(p,fun,1e-6),abs=2e-5)


def test_subcritical_parameterization_many_random_z():
    rng=np.random.default_rng(778)
    for zz in rng.normal(size=(200,2,2))*5:
        a,_=branching_matrix(zz,1.3)
        assert np.max(a.sum(axis=0))<.95*1.3
        assert max(abs(np.linalg.eigvals(a/1.3)))<.95


def test_poisson_mle_matches_sample_rates():
    t=np.array([1.,1.3,2.,4.,7.,8.,9.]);m=np.array([0,0,1,0,1,1,0]);p=fit_poisson(t,m,0,0,10)
    assert np.exp(p.theta[:,0])==pytest.approx([.4,.3])


def test_poisson_rescaling_exact_gaps():
    times=np.arange(1,200,dtype=float)
    mark=np.zeros(len(times),int)
    m=Model('p',0,np.array([[np.log(.5)],[np.log(.5)]]))
    r=residual_diagnostics(m,times,mark,0,200)
    assert r['rescaled_gap_mean']==pytest.approx(1.)
    assert r['rescaled_gap_variance']==pytest.approx(0.)


def test_empty_window_and_input_rejection():
    with pytest.raises(ValueError): integrated_memory(np.array([.1]),np.array([0]),np.zeros((1,2)),1.,5.,3.)
    with pytest.raises(ValueError):excitation_memory(np.array([1.,1.]),np.array([0,1]),1.,start=0.)


def test_exponential_kernel_memory_matches_direct_pair_sum():
    t=np.array([1.,1.21,1.9,2.3,3.])
    m=np.array([1,0,1,1,0])
    beta=.72
    x=excitation_memory(t,m,beta,start=0.)
    for i in range(len(t)):
        ref=np.array([sum(np.exp(-beta*(t[i]-t[j])) for j in range(i) if m[j]==r) for r in (0,1)])
        assert x[i]==pytest.approx(ref)


def test_synthetic_fits_and_heldout_comparisons():
    rng=np.random.default_rng(81)
    times=34200.+np.cumsum(rng.exponential(1.,size=180))
    marks=rng.integers(0,2,size=len(times))
    m,rounds=fit_hawkes_beta_grid(times,marks,0,a=34200.,b=34330.,betas=[.2,2.],base_poisson=fit_poisson(times,marks,0,34200.,34330.))
    assert m.converged and len(rounds)==2
    assert m.train_ll is not None
    assert np.isfinite(likelihood(m,times,marks,34330.,34380.))


def test_coarsening_preserves_distinct_marks_and_order():
    t=np.array([34200.,34200.002,34200.004,34200.041,34200.044,34200.102])
    m=np.array([0,0,1,0,1,0])
    ct,cm=coarsen_by_time_mark(t,m,.05)
    assert ct.tolist()==[34200.,34200.004,34200.102]
    assert cm.tolist()==[0,1,0]


def test_hawkes_likelihood_matches_independent_direct_formula():
    from scipy.special import logsumexp
    times=34200.+np.array([.2,.47,.51,1.3])
    marks=np.array([0,1,0,1])
    beta=2.
    # Independent direct calculation with a given subcritical A.
    z=np.array([[-1.,-2.],[-2.5,-1.3]])
    A,_=branching_matrix(z,beta)
    mu=np.array([1.1,.8]);theta=np.log(mu)[:,None]
    mm=Model('test',0,theta,beta,z)
    a,b=34200.,34202.
    exact=0.
    for i,(ti,r) in enumerate(zip(times,marks)):
        history=np.array([sum(np.exp(-beta*(ti-times[k])) for k in range(i) if marks[k]==s)
                          for s in (0,1)])
        exact+=np.log(mu[r]+A[r]@history)
    exact-=(mu.sum()*(b-a))
    for ti,r in zip(times,marks):
        exact-=sum(A[:,r])*(-np.expm1(-beta*(b-ti)))/beta
    assert likelihood(mm,times,marks,a,b)==pytest.approx(exact,abs=1e-11)


def test_coarsening_cannot_create_extra_events():
    rng=np.random.default_rng(441)
    t=34200.+np.cumsum(rng.exponential(.013, size=900))
    m=rng.integers(0,2,size=900)
    counts=[]
    for w in (.01,.1,.5):
        z,r=coarsen_by_time_mark(t,m,w)
        assert np.all(np.diff(z)>0)
        counts.append(len(z))
    assert counts[0]>=counts[1]>=counts[2]
