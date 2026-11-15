"""Date-separated Phase 9B scoring using *Nasdaq* displayed E/C events, NOT LOBSTER.

Do not run with fewer than five different dates and an explicit pre-frozen split.
No scores are generated if the input panel is incomplete or any quality check fails.
"""
import argparse
import json
from pathlib import Path
from hawkes_mm.itch_phase9b_adapter import from_extracted_csv
from hawkes_mm.empirical_phase9b import run_split,validate_split


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--csvs',required=True,nargs='+')
    p.add_argument('--split-config',required=True)
    p.add_argument('--outdir',default='results/phase9c')
    args=p.parse_args()
    cfg=json.loads(Path(args.split_config).read_text())
    sessions=[]; provenance=[]
    for f in args.csvs:
        s,info=from_extracted_csv(f)
        sessions.append(s); provenance.append(info)
    tr,va,te=(cfg[k] for k in ('train_dates','validation_dates','test_dates'))
    validate_split(sessions,tr,va,te)
    out=run_split(sessions,tr,va,te)
    out['data_scope']='Single-exchange Nasdaq displayed executions only; hidden P unknown-side events excluded'
    out['provenance']=provenance
    out['evidence_status']='Empirical only if independently sourced, source-authenticated dates; pilot software alone gives no market conclusion'
    root=Path(args.outdir);root.mkdir(parents=True,exist_ok=True)
    target=root/'nasdaq_itch_heldout_scores.json'
    target.write_text(json.dumps(out,indent=2)+'\n')
    print('Saved',target)

if __name__=='__main__':main()
