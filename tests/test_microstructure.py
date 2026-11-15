import csv
import numpy as np
import pytest
from hawkes_mm.microstructure import load_lobster_trade_responses,block_bootstrap_response


def sample(tmp_path):
    # Price units 1e-4 USD. Mid moves in controlled increments.
    p1=tmp_path/'message.csv';p2=tmp_path/'book.csv'
    data=[
        (0.,1,100,10,1010000,-1),
        (.2,4,101,10, 990000,+1), # resting buy executed => market sell
        (.4,1,102,10,1010000,-1),
        (.8,4,103,15,1010000,-1), # resting sell executed => market buy
        (1.1,2,104,10,1010000,-1),
        (1.5,1,105,10,1010000,-1),
        (2.0,1,106,10,1010000,-1),
    ]
    books=[(1010000,100,990000,100),
           (1008000,100,988000,100),
           (1008000,100,988000,100),
           (1010000,100,990000,100),
           (1012000,100,992000,100),
           (1012000,100,992000,100),
           (1012000,100,992000,100)]
    for p,rows in [(p1,data),(p2,books)]:
        with p.open('w',newline='') as f:csv.writer(f).writerows(rows)
    return p1,p2


def test_signs_pre_event_and_fixed_wallclock(tmp_path):
    a,b=sample(tmp_path)
    e=load_lobster_trade_responses(a,b,horizon_seconds=.5)
    assert np.array_equal(e.mark,[0,1])
    assert e.time.tolist()==[.2,.8]
    assert e.immediate_bps[0]==pytest.approx(20.) # mid drops 0.2% => signed sell +20bp
    assert e.signed_response_bps[0]==pytest.approx(20.)
    assert e.signed_response_bps[1]==pytest.approx(40.08016032064128)
    assert np.allclose(e.effective_halfspread_bps-e.realized_halfspread_bps,e.signed_response_bps)
    assert np.allclose(e.immediate_bps+e.posttrade_bps,e.signed_response_bps)


def test_full_horizon_and_data_quality(tmp_path):
    a,b=sample(tmp_path)
    e=load_lobster_trade_responses(a,b,horizon_seconds=1.4)
    assert len(e.time)==1 # second event has insufficient future observation
    with pytest.raises(ValueError,match='>0'):
        load_lobster_trade_responses(a,b,horizon_seconds=0)
    with b.open('a') as f:f.write('1010000,100,990000,100\n')
    with pytest.raises(ValueError,match='row counts'):
        load_lobster_trade_responses(a,b)


def test_block_bootstrap_is_deterministic(tmp_path):
    e=load_lobster_trade_responses(*sample(tmp_path),horizon_seconds=.5)
    x=block_bootstrap_response(e,reps=60,seed=2,block_seconds=.3)
    y=block_bootstrap_response(e,reps=60,seed=2,block_seconds=.3)
    assert x==y
    assert x['all']['n']==2
    assert x['market_sell']['n']==1
    assert x['market_buy']['mean_bps']==pytest.approx(40.08016032064128)
