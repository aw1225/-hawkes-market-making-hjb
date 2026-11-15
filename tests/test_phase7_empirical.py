"""Synthetic fixtures only; no vendor observations required to execute tests."""
import numpy as np
from hawkes_mm.empirical_phase7 import _metrics, _block_ci, load_session, summarize_session
import pandas as pd
import pytest


def test_spread_decomposition_and_market_signs():
    a=_metrics(np.array([34202.,34205.]),np.array([0,1]),np.array([4,5]),np.array([1.,1.]),
           np.array([100.,100.]),np.array([99.,101.]),np.array([98.,102.]),np.array([99.,101.]),bootstrap_reps=20)
    assert a[0]['mean_signed_response_bps']==200.
    assert a[0]['mean_immediate_bps']==100.
    assert a[0]['mean_effective_halfspread_bps']==100.
    assert a[0]['mean_realized_halfspread_bps']==-100.


def test_one_block_has_no_bootstrap_interval():
    a=_block_ci(np.array([34201.,34202.]),np.array([1.,2.]),reps=20)
    assert a==[None,None]


def test_bad_raw_pair_is_rejected(tmp_path):
    m=tmp_path/'m.csv'; b=tmp_path/'b.csv'
    pd.DataFrame([[1,4,1,1,2,1],[2,5,2,1,2,-1]]).to_csv(m,index=False,header=False)
    pd.DataFrame([[3,1,2,1]]*2).to_csv(b,index=False,header=False)
    with pytest.raises(ValueError): load_session('X',m,b)


def test_one_timestamp_collapsed_is_not_parent_order(tmp_path):
    m=tmp_path/'m.csv'; b=tmp_path/'b.csv'
    pd.DataFrame([[34200,1,1,100,10000,1],
                  [34201,4,2,10,10000,1],
                  [34201,4,3,15,10000,1],
                  [34202,1,4,100,10000,1],
                  [34210,5,5,10,11000,-1],
                  [34240,1,6,100,10000,-1]]).to_csv(m,index=False,header=False)
    # ten levels, sensible monotonically ordered ladder.
    row=[]
    for i in range(10): row.extend([11000+i*100,100,10000-i*100,100])
    pd.DataFrame([row]*6).to_csv(b,index=False,header=False)
    out=summarize_session(load_session('X',m,b),horizons=[1],bootstrap_reps=20)
    assert out['horizons'][0]['n_execution_rows']==3
    assert out['horizons'][0]['n_timestamp_groups']==2
    assert out['execution_timestamps_multiple_rows']==1
