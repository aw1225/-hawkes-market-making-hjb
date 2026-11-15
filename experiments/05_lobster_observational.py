"""Optional empirical module. Requires actual LOBSTER paired message and book CSVs.

Example:
  python experiments/05_lobster_observational.py --message AAPL_message_1.csv \\
       --orderbook AAPL_orderbook_1.csv --output results/phase5_lobster_observed.json

DO NOT interpret signed quote response as a causal fill-adverse-selection jump
or model parameter without a further identification/scaling argument.
"""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
from hawkes_mm.microstructure import (load_lobster_trade_responses,
         block_bootstrap_response,response_by_size_bucket)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--message',required=True)
    parser.add_argument('--orderbook',required=True)
    parser.add_argument('--output',default='results/phase5_lobster_observed.json')
    parser.add_argument('--horizons',type=float,nargs='+',default=[1.,5.,30.])
    parser.add_argument('--block-seconds',type=float,default=30.)
    parser.add_argument('--bootstrap-reps',type=int,default=600)
    parser.add_argument('--exclude-hidden',action='store_true')
    args=parser.parse_args(argv)
    result={'source':'user-provided LOBSTER paired message+orderbook CSVs',
            'empirical':True,'interpretation':'observational signed midquote response, not causal structural jump or fill probability',
            'message_file_name':Path(args.message).name,'orderbook_file_name':Path(args.orderbook).name,
            'pre_event_reference':'previous event row book snapshot',
            'price_unit':'basis points of pre-event midpoint',
            'assumptions':['one trading session','timestamps sorted','snapshots post-event','no cross-day extrapolation'],
            'horizons':[]}
    for h in args.horizons:
        sample=load_lobster_trade_responses(args.message,args.orderbook,
                      horizon_seconds=h,include_hidden=not args.exclude_hidden)
        result['horizons'].append({'seconds':h,'n_events':len(sample.time),
            'bootstrap':block_bootstrap_response(sample,block_seconds=args.block_seconds,
                                               reps=args.bootstrap_reps,seed=752),
            'size_buckets':response_by_size_bucket(sample)})
    output=Path(args.output);output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(result,indent=2))
    print('Wrote observational microstructure diagnostics:',output)
    for entry in result['horizons']:
        print(entry['seconds'],'s:',entry['n_events'],'events',entry['bootstrap']['all'])
    return result

if __name__=='__main__':main()
