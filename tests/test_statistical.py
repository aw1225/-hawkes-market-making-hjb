import numpy as np
from scipy.stats import kstest
from hawkes_mm.process import HawkesParameters
from hawkes_mm.simulation import simulate_ogata, simulate_branching
from hawkes_mm.benchmarks import expected_integrated_intensity,risk_neutral_reference,simulate_optimal_unlimited_reward
from hawkes_mm.likelihood import time_rescaled_intervals,log_likelihood


def test_two_generators_match_theory_statistically_under_fixed_seeds():
    p=HawkesParameters([.64,.51],[[.31,.09],[.07,.26]],1.35)
    n=650;T=9
    truth=expected_integrated_intensity(p,T)
    for generator,offset in [(simulate_ogata,500),(simulate_branching,20500)]:
        counts=np.array([generator(p,T,offset+i).counts for i in range(n)],dtype=float)
        stderr=counts.std(axis=0,ddof=1)/np.sqrt(n)
        assert np.all(np.abs(counts.mean(axis=0)-truth)<4.5*stderr)


def test_poisson_degeneracy_has_poisson_count_mean_variance():
    p=HawkesParameters([.6,.8],np.zeros((2,2)),1)
    counts=np.array([simulate_ogata(p,8,10000+i).counts for i in range(800)],float)
    truth=p.mu*8
    np.testing.assert_allclose(counts.mean(axis=0),truth,atol=.40)
    np.testing.assert_allclose(counts.var(axis=0,ddof=1),truth,atol=1.0)


def test_unlimited_reward_matches_exact_expectation_statistically():
    p=HawkesParameters([.64,.51],[[.31,.09],[.07,.26]],1.35)
    T=9;k=(2,2.4);n=600
    vals=[]
    for i in range(n):
        path=simulate_ogata(p,T,90000+i)
        vals.append(simulate_optimal_unlimited_reward(path.times,path.marks,k,120000+i))
    vals=np.array(vals)
    stderr=vals.std(ddof=1)/np.sqrt(n)
    assert abs(vals.mean()-risk_neutral_reference(p,T,k))<4.5*stderr


def test_time_rescaling_has_approximately_exponential_intervals():
    p=HawkesParameters([.64,.51],[[.31,.09],[.07,.26]],1.35)
    path=simulate_ogata(p,950,333)
    transformed=time_rescaled_intervals(path,p)
    assert abs(transformed.mean()-1)<.12
    assert kstest(transformed,'expon').pvalue>.001


def test_swap_labels_preserves_loglikelihood_with_permuted_parameters():
    p=HawkesParameters([.64,.51],[[.31,.09],[.07,.26]],1.35)
    path=simulate_ogata(p,35,21)
    from hawkes_mm.process import EventPath
    perm=np.array([1,0])
    alt=HawkesParameters(p.mu[perm],p.A[np.ix_(perm,perm)],p.beta)
    altpath=EventPath(path.times,1-path.marks,path.horizon)
    assert log_likelihood(path,p)==log_likelihood(altpath,alt)
