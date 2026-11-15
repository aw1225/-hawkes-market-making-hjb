"""Phase 7 official-sample diagnostics. Requires legitimately acquired LOBSTER ZIPs.

Example:
python experiments/07_lobster_empirical.py --data-root /path/to/unzipped/samples --output-dir results/phase7

The data root should contain AAPL/MSFT/AMZN subfolders, each containing the
*message_10.csv and *orderbook_10.csv files. Output is derived aggregates ONLY.
No raw LOBSTER observations are added to the source or result archive.
"""
from __future__ import annotations
import argparse, json, csv
from pathlib import Path
from hawkes_mm.empirical_phase7 import load_session, summarize_session


def run(data_root,output_dir,*,symbols=('AAPL','MSFT','AMZN'),horizons=(1,5,30),reps=700):
    data_root=Path(data_root); output_dir=Path(output_dir)
    output_dir.mkdir(parents=True,exist_ok=True)
    results=[]
    for symbol in symbols:
        folder=data_root/symbol
        msg=list(folder.glob(f'{symbol}_*_message_10.csv'))
        book=list(folder.glob(f'{symbol}_*_orderbook_10.csv'))
        if len(msg)!=1 or len(book)!=1:
            raise FileNotFoundError(f'Expected one paired Level-10 message/orderbook file in {folder}')
        print('Reading',symbol,flush=True)
        obs=summarize_session(load_session(symbol,msg[0],book[0]),horizons=horizons,bootstrap_reps=reps)
        results.append(obs)
        print(symbol,'rows',obs['rows'],'executions',obs['visible_executions']+obs['hidden_executions'],flush=True)
    manifest={'phase':7,'source':'Official LOBSTER samples downloaded and supplied by project owner',
       'date':'2012-06-21','raw_data_embedded':False,
       'policy':'descriptive single-session diagnostics, no structural identification, no profitability claim',
       'horizon_seconds':list(horizons),'time_block_bootstrap_seconds':60,
       'bootstrap_reps':reps,'tickers':results}
    (output_dir/'phase7_empirical_observations.json').write_text(json.dumps(manifest,indent=2)+'\n')
    with (output_dir/'phase7_event_response_summary.csv').open('w',newline='') as fp:
        w=csv.writer(fp)
        w.writerow(['ticker','horizon_s','level','mark','n','signed_response_mean_bps',
                    'immediate_mean_bps','effective_halfspread_mean_bps','realized_halfspread_mean_bps',
                    'signed_response_CI_low','signed_response_CI_high'])
        for o in results:
            for x in o['horizons']:
                for which in ('event_level','timestamp_collapsed'):
                    for y in x[which]:
                        w.writerow([o['symbol'],x['seconds'],which,y['mark'],y['n'],y['mean_signed_response_bps'],
                                    y['mean_immediate_bps'],y['mean_effective_halfspread_bps'],
                                    y['mean_realized_halfspread_bps'],*y['block_ci95_descriptive']])
    return manifest


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data-root',required=True)
    ap.add_argument('--output-dir',default='results/phase7')
    ap.add_argument('--symbols',nargs='+',default=['AAPL','MSFT','AMZN'])
    ap.add_argument('--horizons',nargs='+',type=float,default=[1,5,30])
    ap.add_argument('--bootstrap-reps',type=int,default=700)
    x=ap.parse_args()
    run(x.data_root,x.output_dir,symbols=x.symbols,horizons=x.horizons,reps=x.bootstrap_reps)
