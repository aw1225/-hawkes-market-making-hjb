"""Independently audit reduced Phase 9C Nasdaq ITCH E/C and unsigned P CSV exports.

Usage: python independent_itch_csv_audit.py --zip AAPL_2019_ITCH_Audit.zip --out summary.json

Does NOT independently parse the 3.5 GB Nasdaq binary feed or authenticate
Nasdaq's official checksum. All claims of order-reference integrity still rely
on the extractor's own QC JSON and require an external second decoder.
"""
from __future__ import annotations
import argparse
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import pandas as pd

START_NS = 34200 * 10**9
END_NS = 57600 * 10**9
FIELD_NAMES = ['date', 'symbol', 'timestamp_ns', 'time_s', 'mark',
               'aggressor_side', 'resting_side', 'message_type', 'shares', 'price', 'match_id']


def analyze_zip(path: Path) -> dict:
    with ZipFile(path) as z:
        assert z.testzip() is None, 'ZIP CRC failed'
        files = z.namelist()
        def find(suffix):
            match=[n for n in files if n.endswith(suffix)]
            assert len(match)==1, f'expect 1 {suffix} file'
            return match[0]
        ds=find('_displayed_signed.csv'); hs=find('_hidden_unsigned.csv'); qj=find('_qc.json')
        dbytes=z.read(ds); hbytes=z.read(hs)
        d=pd.read_csv(io.BytesIO(dbytes)); h=pd.read_csv(io.BytesIO(hbytes))
        qc=json.loads(z.read(qj))
    assert d.columns.tolist()==FIELD_NAMES and h.columns.tolist()==FIELD_NAMES
    assert hashlib.sha256(dbytes).hexdigest()==qc['displayed_csv_sha256'], 'displayed SHA mismatch'
    assert hashlib.sha256(hbytes).hexdigest()==qc['hidden_csv_sha256'], 'hidden SHA mismatch'
    assert len(d)==qc['signed_regular_prints'] and len(h)==qc['hidden_unsigned_regular_prints']
    assert qc['date']==d.date.iloc[0]==h.date.iloc[0]
    assert qc['symbol']==d.symbol.iloc[0]==h.symbol.iloc[0]
    for df in (d,h):
        assert not df.isna().any().any(), 'missing values'
        assert np.all(np.diff(df.timestamp_ns.to_numpy(np.int64))>=0), 'nonmonotone output'
        assert df.timestamp_ns.between(START_NS,END_NS-1).all(), 'outside session'
        assert (df.shares>0).all() and (df.price>0).all(), 'invalid shares or price'
        assert df.match_id.is_unique, 'duplicate match ID'
        assert np.max(np.abs(df.time_s.to_numpy(float)*1e9 - df.timestamp_ns.to_numpy(np.int64))) < 1.0, 'timestamp mismatches'
    assert not set(d.match_id).intersection(set(h.match_id)), 'match IDs shared across E/C and P'
    assert d.mark.isin([0,1]).all() and d.message_type.isin(['E','C']).all()
    assert np.all(np.where(d.resting_side=='B',0,1)==d.mark), 'resting side / mark mismatch'
    assert np.all(np.where(d.aggressor_side=='S',0,1)==d.mark), 'aggressor / mark mismatch'
    assert d.resting_side.isin(['B','S']).all() and d.aggressor_side.isin(['B','S']).all()
    assert h.mark.eq('UNKNOWN').all() and h.aggressor_side.eq('UNKNOWN').all()
    assert h.resting_side.eq('UNKNOWN').all() and h.message_type.eq('P').all()
    c=qc['counts']
    assert sum(v for k,v in c.items() if k.startswith('type_'))==c['target_messages'], 'target type totals disagree'
    assert c.get('missing_order_ref',0)==0 and c.get('missing_replace_ref',0)==0
    assert c.get('nonmonotone_timestamps',0)==0
    actions=qc.get('halt_records',[])
    eligible_actions=all(isinstance(a,dict) and a.get('state')=='T' and
        type(a.get('timestamp_ns')) is int and 0<=a['timestamp_ns']<START_NS for a in actions)
    groups=d.groupby('timestamp_ns',sort=True).agg(count=('mark','size'),distinct=('mark','nunique'))
    mixed_times=groups.index[groups.distinct>1]
    clean=d[~d.timestamp_ns.isin(mixed_times)].drop_duplicates('timestamp_ns').copy()
    counts_by_500ms={}
    coarsen={}
    for width_ns in [1_000_000,10_000_000,50_000_000,500_000_000,1_000_000_000]:
        t=clean.copy(); t['bin']=(t.timestamp_ns-START_NS)//width_ns
        t=t.drop_duplicates(['bin','mark'])
        coarsen[f'{width_ns/1e9:g}s']={'marked_events':len(t),'buy':int((t.mark==1).sum()),'sell':int((t.mark==0).sum())}
    m500=clean.copy();m500['bin']=(m500.timestamp_ns-START_NS)//500_000_000
    m500=m500.drop_duplicates(['bin','mark']).sort_values('timestamp_ns')
    shares=int(d.shares.sum());hshares=int(h.shares.sum())
    summary={
       'source':{'symbol':qc['symbol'],'date':qc['date'],'original_feed_name':qc['source_file'],
            'feed_bytes_claimed_in_qc':qc['source_bytes'],'feed_sha256_claimed_in_qc':qc['source_sha256'],
            'official_nasdaq_md5_checked':False,'external_raw_message_decoder_checked':False},
       'integrity':{'zip_crc_ok':True,'two_csv_hashes_match_qc':True,'row_counts_match_qc':True,
            'timestamps_sorted':True,'valid_session_range':True,'missing_order_refs_reported':c.get('missing_order_ref',0),
            'missing_replace_refs_reported':c.get('missing_replace_ref',0),'nonmonotone_feed_times_reported':c.get('nonmonotone_timestamps',0),
            'broken_trade_ids_reported':qc.get('broken_match_ids'), 'premarket_T_only':eligible_actions,
            'status_records':actions},
       'execution':{'signed_print_rows':len(d),'unique_timestamps':len(groups),
            'multirow_timestamps':int((groups['count']>1).sum()),
            'rows_at_multirow_timestamps':int(groups.loc[groups['count']>1,'count'].sum()),
            'max_rows_one_timestamp':int(groups['count'].max()),
            'mixed_sign_timestamps':len(mixed_times),
            'signed_buy_rows':int((d.mark==1).sum()),'signed_sell_rows':int((d.mark==0).sum()),
            'signed_buy_shares':int(d.loc[d.mark==1,'shares'].sum()),
            'signed_sell_shares':int(d.loc[d.mark==0,'shares'].sum()),
            'total_displayed_shares':shares,'E_rows':int((d.message_type=='E').sum()),
            'C_rows':int((d.message_type=='C').sum())},
       'hidden':{'unsigned_P_rows':len(h),'unique_timestamps':h.timestamp_ns.nunique(),
            'total_hidden_shares':hshares,'fraction_print_rows':len(h)/(len(d)+len(h)),
            'fraction_non_cross_shares':hshares/(shares+hshares)},
       'aggregation':{'coarsen_events':coarsen,
            'same_sign_adjacent_exact_ns':float(np.mean(clean.mark.to_numpy()[1:]==clean.mark.to_numpy()[:-1])),
            'same_sign_adjacent_500ms':float(np.mean(m500.mark.to_numpy()[1:]==m500.mark.to_numpy()[:-1]))},
       'scope':'A single Nasdaq venue on a single historical date; event prints are not independent market orders'
    }
    return summary


def main():
    p=argparse.ArgumentParser();p.add_argument('--zip',required=True,type=Path);p.add_argument('--out',required=True,type=Path)
    a=p.parse_args();summary=analyze_zip(a.zip)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(summary,indent=2)+'\n')
    print('Output:',a.out)
    print('Signed:',summary['execution']['signed_print_rows'],'500ms:',summary['aggregation']['coarsen_events']['0.5s']['marked_events'])
    print('Pre-session trading actions only:',summary['integrity']['premarket_T_only'])

if __name__=='__main__':main()
