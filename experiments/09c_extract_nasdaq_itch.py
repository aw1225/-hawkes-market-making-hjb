"""Phase 9C pilot: verify one official Nasdaq ITCH 5.0 .gz, isolate one symbol.

python experiments/09c_extract_nasdaq_itch.py --input 12302019.NASDAQ_ITCH50.gz --symbol AAPL --outdir extracted_itch
"""
import argparse
from hawkes_mm.nasdaq_itch50 import parse_session,save_session

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--input',required=True)
    p.add_argument('--symbol',default='AAPL')
    p.add_argument('--outdir',default='extracted_itch')
    args=p.parse_args()
    records,hidden,qc=parse_session(args.input,args.symbol)
    paths=save_session(records,hidden,qc,args.outdir)
    for path in paths: print('Created:',path)
    print('Signed displayed executions:',len(records),'Unsigned hidden:',len(hidden))
    print('QC warnings:')
    for w in qc['warnings']:print(' -',w)
    if qc['counts'].get('missing_order_ref',0):
        raise SystemExit('QC FAILED: missing order references; do not use output for fitting')

if __name__=='__main__':main()
