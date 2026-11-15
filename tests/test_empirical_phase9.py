import numpy as np
import pytest
from hawkes_mm.empirical_phase8 import Model, branching_matrix, likelihood
from hawkes_mm.empirical_phase9 import (
 model_from_phase8, marked_score_components, blockwise_score,
 compare_block_scores, profiled_poisson_block_score, summarize_blocks
)

START=34200.

def synthetic():
    t=START+np.array([.1,.3,.7,1.5,2.2,3.01,3.2,4.8,6.3,7.])
    marks=np.array([0,1,1,0,0,0,1,0,1,1])
    return t,marks

def model(name,degree,hawkes):
    theta=(np.log(np.array([[1.3],[.8]])) if degree==0 else
           np.array([[.1,.02,.2],[-.2,-.04,.12]]))
    beta=1.7 if hawkes else None
    z=np.array([[-1.4,-2.],[-1.8,-1.3]]) if hawkes else None
    return Model(name,degree,theta,beta,z)

@pytest.mark.parametrize('degree',[0,2])
@pytest.mark.parametrize('hawkes',[False,True])
def test_decomposition_matches_original_likelihood(degree,hawkes):
    t,m=synthetic();x=model('test',degree,hawkes)
    c=marked_score_components(x,t,m,START+1.,START+6.8)
    assert c['full']==pytest.approx(likelihood(x,t,m,START+1.,START+6.8),abs=1e-9)
    assert c['full']==pytest.approx(c['timing']+c['mark'],abs=1e-12)
    assert c['n']==6

@pytest.mark.parametrize('degree',[0,2])
@pytest.mark.parametrize('hawkes',[False,True])
def test_blockwise_additivity_with_cross_block_history(degree,hawkes):
    t,m=synthetic(); x=model('test',degree,hawkes)
    r=blockwise_score(x,t,m,START,START+8.,width=2.)
    assert len(r)==4
    assert sum(x['n'] for x in r)==len(t)
    assert sum(x['full'] for x in r)==pytest.approx(likelihood(x,t,m,START,START+8.),abs=1e-9)


def test_oracle_poisson_is_in_sample_mle():
    t,m=synthetic()
    actual=profiled_poisson_block_score(m,t,START,START+8.)
    counts=np.bincount(m,minlength=2)
    want=sum(n*np.log(n/8.)-n for n in counts)
    assert actual==pytest.approx(want)


def test_record_reconstruction():
    x=model('constant_hawkes',0,True)
    rec={'name':x.name,'degree':x.degree,'theta_log_baseline':x.theta.tolist(),
         'beta_per_second':x.beta,'A_per_second':x.A.tolist()}
    out=model_from_phase8(rec)
    assert out.A==pytest.approx(x.A,abs=1e-13)
    assert out.z==pytest.approx(x.z,abs=1e-13)
    assert model_from_phase8({'name':'p','degree':0,'theta_log_baseline':x.theta.tolist(),
         'beta_per_second':None}).A.shape==(2,2)


def test_comparison_decomposition_by_const_and_seasonal():
    t,m=synthetic()
    models={name:model(name,deg,hawkes) for name,deg,hawkes in [
      ('constant_poisson',0,False),('constant_hawkes',0,True),
      ('seasonal_poisson',2,False),('seasonal_hawkes',2,True)]}
    blocks=compare_block_scores(t,m,models,START,START+8.,width=2.)
    s=summarize_blocks(blocks)
    assert s['n_events']==10
    for item in blocks:
        for label in ('constant','seasonal'):
            assert item[f'{label}_gain_full']==pytest.approx(item[f'{label}_gain_timing']+item[f'{label}_gain_mark'])


def test_oracle_marked_poisson_profile_wins_against_any_constant_rates_on_same_block():
    t,m=synthetic(); p=model('p',0,False)
    oracle=profiled_poisson_block_score(m,t,START,START+8.)
    assert oracle>=likelihood(p,t,m,START,START+8.)-1e-10


def test_pair_blocks_match_original_likelihood_difference():
    from hawkes_mm.empirical_phase9 import compare_pair_blocks,summarize_pair_blocks
    t,m=synthetic();p=model('p',0,False);h=model('h',0,True)
    rows=compare_pair_blocks(t,m,p,h,START,START+8,width=2)
    s=summarize_pair_blocks(rows)
    assert s['gain_full']==pytest.approx(likelihood(h,t,m,START,START+8)-likelihood(p,t,m,START,START+8))
    assert s['gain_full']==pytest.approx(s['gain_timing']+s['gain_mark'])


def test_trailing_rate_uses_only_past_and_excludes_event_at_update_boundary():
    from hawkes_mm.empirical_phase9 import adaptive_rates_at
    t=START+np.array([1.,3.,4.,5.,5.1,7.,9.,10.])
    m=np.array([0,1,0,1,0,1,1,0])
    r0=adaptive_rates_at(t,m,START+5.,train_start=START,train_end=START+4.,window_s=3.,prior_s=1.)
    t2=t.copy();m2=m.copy();t2[-3:]+=np.array([100.,200.,300.]);m2[-3:]=1-m2[-3:]
    r1=adaptive_rates_at(t2,m2,START+5.,train_start=START,train_end=START+4.,window_s=3.,prior_s=1.)
    assert r0==pytest.approx(r1)
    # Event at clock=5 is excluded; shifting it to 4.9 changes the causal estimate.
    tt=t.copy();tt[3]=START+4.9
    r2=adaptive_rates_at(tt,m,START+5.,train_start=START,train_end=START+4.,window_s=3.,prior_s=1.)
    assert r2[1]>r0[1]


def test_adaptive_piecewise_score_against_direct_counts():
    from hawkes_mm.empirical_phase9 import adaptive_rates_at,adaptive_block_scores,adaptive_total_score
    t=START+np.array([.1,.3,.8,1.1,1.3,2.,2.2,3.1,3.4,4.2,4.8,5.5,6.3,7.1])
    m=np.array([0,1,0,1,0,1,1,0,1,0,1,0,1,0])
    a=START+4.;b=START+8.
    rows=adaptive_block_scores(t,m,a,b,window_s=2.,update_s=1.,prior_s=1.)
    v=adaptive_total_score(t,m,a=a,b=b,window_s=2.,update_s=1.,prior_s=1.)
    assert len(rows)==4
    assert sum(r['n_events'] for r in rows)==5
    for k in ('full','timing','mark','expected_events'):
        assert v[k]==pytest.approx(sum(r[k] for r in rows))
    assert v['full']==pytest.approx(v['timing']+v['mark'])


def test_adaptive_window_rejects_invalid_parameters():
    from hawkes_mm.empirical_phase9 import adaptive_rates_at
    t,m=synthetic()
    with pytest.raises(ValueError):adaptive_rates_at(t,m,START+4,train_end=START+5)
    with pytest.raises(ValueError):adaptive_rates_at(t,m,START+4,window_s=0,train_end=START+2)


def test_markov_transition_fit_is_training_only():
    from hawkes_mm.empirical_phase9 import fit_first_order_mark_transition,first_order_mark_logscore
    t=START+np.arange(1.,11.)
    m=np.array([0,0,0,1,1,0,1,0,0,1])
    P=fit_first_order_mark_transition(t,m,train_end=START+6.)
    assert P[0]==pytest.approx([.6,.4])
    assert P[1]==pytest.approx([1./3.,2./3.])
    p=first_order_mark_logscore(t,m,P,a=START+6,b=START+11.)
    assert np.isfinite(p)
    mm=m.copy();mm[5:]=1-mm[5:]
    assert fit_first_order_mark_transition(t,mm,train_end=START+6.)==pytest.approx(P)


def test_markov_prediction_matches_hand_written_transition_products():
    from hawkes_mm.empirical_phase9 import first_order_mark_logscore
    t=START+np.arange(1.,7.)
    m=np.array([0,1,1,0,0,1])
    P=np.array([[.7,.3],[.4,.6]])
    val=first_order_mark_logscore(t,m,P,a=START+4.,b=START+7.)
    want=np.log(.4)+np.log(.7)+np.log(.3)
    assert val==pytest.approx(want)
