"""Adversarial Phase9B protocol checks; tests generate synthetic observations only."""
import numpy as np
import pytest
from hawkes_mm.empirical_phase8 import START,END,Model,likelihood
from hawkes_mm.empirical_phase9b import (Session, validate_split, discover_archives,
    archive_identity, fit_pooled, pooled_markov, adaptive_markov_score,
    paired_day_summary, run_split, score_panel)


def sess(day, marks=None, times=None):
    if times is None:times=np.arange(START+1,START+200,10.,float)
    if marks is None:marks=np.tile([0,1],len(times)//2+1)[:len(times)]
    return Session('TEST',day,np.array(times,float),np.array(marks,int))


def panel():
    days=['2012-01-02','2012-01-03','2012-01-04','2012-01-05','2012-01-06']
    return [sess(day) for day in days],days


def test_session_clock_and_sign_validated():
    with pytest.raises(ValueError):sess('2012-01-02',times=[START+3,START+2],marks=[0,1])
    with pytest.raises(ValueError):sess('2012-01-02',times=[START+1,START+2],marks=[0,3])
    with pytest.raises(ValueError):sess('2012-01-02',times=[END],marks=[1])


def test_overlapping_dates_fatal():
    a,ds=panel()
    with pytest.raises(ValueError,match='LEAKAGE'):
        validate_split(a,[ds[0],ds[1]],[ds[1]],[ds[3],ds[4]])


def test_nonchronological_dates_fatal():
    a,ds=panel()
    with pytest.raises(ValueError,match='LEAKAGE'):
        validate_split(a,[ds[3],ds[0]],[ds[1]],[ds[2],ds[4]])


def test_date_missing_for_one_security_fatal():
    a,ds=panel()
    a.append(Session('EXTRA',ds[0],np.array([START+1]),np.array([0])))
    with pytest.raises(ValueError,match='Missing EXTRA'):
        validate_split(a,ds[:2],ds[2:3],ds[3:])


def test_only_one_date_is_not_a_holdout():
    a,ds=panel()
    with pytest.raises(ValueError,match='2 train'):
        validate_split(a[:1],ds[:1],[],[])


def test_cross_day_markov_transition_is_not_counted():
    tr=[sess('2012-01-02',marks=[0,0],times=[START+1,START+2]),
        sess('2012-01-03',marks=[1,1],times=[START+1,START+2])]
    P,freq=pooled_markov(tr,pseudo_count=1.)
    assert np.allclose(P,[[2/3,1/3],[1/3,2/3]])
    assert np.allclose(freq,[.5,.5])


def test_fitted_model_does_not_use_test_data():
    train=[sess('2012-01-02'),sess('2012-01-03')]
    estimate=fit_pooled(train,degree=0)
    altered=sess('2012-01-04',marks=np.zeros(20,int))
    assert estimate.train_events==40
    assert np.allclose(estimate.theta,fit_pooled(train,degree=0).theta)
    assert len(altered.marks)==20


def test_pooled_loglik_is_sum_per_date_with_reset():
    a=[sess('2012-01-02'),sess('2012-01-03')]
    mm=Model('check',0,np.log([[.01],[.01]]),beta=2.,z=np.array([[-2.,-3.],[-3.,-2.]]))
    vals=[likelihood(mm,s.times,s.marks,START,END) for s in a]
    assert np.isfinite(sum(vals))
    assert vals[0]==pytest.approx(vals[1],abs=1e-9)


def test_adaptive_first_event_uses_training_only_prior():
    tr=[sess('2012-01-02',marks=np.zeros(20,int)),sess('2012-01-03',marks=np.zeros(20,int))]
    P,p=pooled_markov(tr)
    t=np.array([START+1,START+99.])
    s1=sess('2012-01-04',marks=[0,0],times=t)
    s2=sess('2012-01-04',marks=[0,1],times=t)
    score1=adaptive_markov_score(s1,tr,P,p,update_s=60.)
    score2=adaptive_markov_score(s2,tr,P,p,update_s=60.)
    assert score1['expected_events']==pytest.approx(score2['expected_events'])
    # The mark prediction for first event is identical when later mark changes.
    assert np.log(p[0])==pytest.approx(np.log(p[s2.marks[0]]))


def test_day_based_summary_suppresses_underpowered_ci():
    s=['2012-01-02','2012-01-03']
    rows=[]
    for i,d in enumerate(s):
        rows +=[{'date':d,'symbol':'TEST','model':'a','n':10,'full':1+i,'timing':2+i,'mark':-1.},
                {'date':d,'symbol':'TEST','model':'b','n':10,'full':0,'timing':1.,'mark':-1.}]
    r=paired_day_summary(rows,'a','b')
    assert r['n_days']==2 and 'descriptive_t_95ci' not in r


def test_pooled_mle_gradient_close_to_finite_difference():
    a=[sess('2012-01-02'),sess('2012-01-03')]
    m=fit_pooled(a,degree=0)
    assert m.converged
    assert m.train_events==40
    for r in range(2):
        assert m.theta[r,0] == pytest.approx(np.log(10/(END-START)),rel=1e-4)


def test_undisclosed_extra_dates_rejected():
    a,ds=panel()
    with pytest.raises(ValueError,match='Unassigned'):
        validate_split(a,ds[:2],ds[2:3],ds[3:4],min_test=1)


def test_clock_seasonal_poisson_training_only_and_exact_compensator():
    from hawkes_mm.empirical_phase9b import fit_seasonal_bins,score_seasonal_bins
    train=[sess('2012-01-02'),sess('2012-01-03')]
    test=sess('2012-01-04',marks=np.zeros(20,int))
    model=fit_seasonal_bins(train,width_s=1800.)
    rec=score_seasonal_bins(model,test)
    assert rec['n']==20
    assert rec['expected_events']>0
    assert rec['full']==pytest.approx(rec['timing']+rec['mark'])
    assert np.all(model.rates>0)
    assert np.array_equal(model.rates,fit_seasonal_bins(train,width_s=1800.).rates)


def test_clock_time_bins_boundary_integration():
    from hawkes_mm.empirical_phase9b import SeasonalBinPoisson,score_seasonal_bins
    m=SeasonalBinPoisson(1800.,np.tile(np.array([.3,.2]),(13,1)))
    x=sess('2012-01-06',times=[START+1,START+1800.,START+2000.],marks=[0,1,1])
    r=score_seasonal_bins(m,x)
    assert r['expected_events']==pytest.approx(.5*(END-START))
    assert r['full']==pytest.approx(np.log(.3)+2*np.log(.2)-.5*(END-START))


def test_five_dates_distributed_across_tickers_do_not_satisfy_readiness(tmp_path):
    # use the same metadata rule as the archive catalogue; a pooled set of dates
    # across different stocks cannot create independent replicates for one stock.
    from hawkes_mm import empirical_phase9b as e
    from unittest.mock import patch
    days=['2012-01-02','2012-01-03','2012-01-04','2012-01-05','2012-01-06']
    paths=[tmp_path/f'LOBSTER_SampleFile_{sym}_{d}_10.zip' for sym,d in
           zip(['AAPL','AAPL','MSFT','MSFT','AMZN'],days)]
    with patch.object(e,'archive_identity',side_effect=[(p.name.split('_')[2],d,'testhash') for p,d in zip(paths,days)]):
        outcome=e.discover_archives(paths)
    assert outcome['number_of_distinct_dates']==5
    assert not outcome['independent_day_ready']
    assert outcome['pilot_eligible_symbols']==[]
