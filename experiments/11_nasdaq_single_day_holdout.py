"""Single-date Nasdaq AAPL pilot, NOT independent-day forecasting.

Uses same training (09:30--13:30) and holdout (13:30--16:00) division and
predefined decay choices as Phase 8; competing models see identical events.
Only aggregated derived results leave this script. Outputs results/phase11/
when run from canonical D:\\Projects\\P2 root on Windows.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
import sys
import numpy as np
from hawkes_mm.itch_phase9b_adapter import from_extracted_csv
from hawkes_mm.empirical_phase8 import (coarsen_by_time_mark,compare_session,START,SPLIT,END,
                                         BETA_GRID)
from hawkes_mm.empirical_phase9 import (model_from_phase8, marked_score_components,
    adaptive_total_score, fit_first_order_mark_transition, first_order_mark_logscore,
    compare_pair_blocks, summarize_pair_blocks)


def checksum(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(1<<20),b''):h.update(chunk)
    return h.hexdigest()


def integer_timestamp_collapse(csv_path):
    """Collapse only identical integer-nanosecond times; discard mixed marks."""
    marks=defaultdict(set)
    count=0
    with Path(csv_path).open(newline='') as f:
        for row in csv.DictReader(f):
            n=int(row['timestamp_ns']); r=int(row['mark'])
            if r not in (0,1):raise ValueError('bad trade mark')
            marks[n].add(r); count+=1
    times=np.array([n for n in sorted(marks) if len(marks[n])==1],dtype=np.float64)/1.e9
    signs=np.array([next(iter(marks[n])) for n in sorted(marks) if len(marks[n])==1],dtype=np.int8)
    return times,signs,{'source_execution_rows':count,'unique_timestamps':len(marks),
                        'mixed_timestamp_excluded':sum(len(x)>1 for x in marks.values())}


def metrics(t,m):
    te=m[(t>=SPLIT)&(t<END)]
    return {'total':int(len(t)),'train':int(np.sum((t>=START)&(t<SPLIT))),
            'test':int(len(te)),'mark1_heldout_fraction':float(np.mean(te==1)),
            'same_mark_heldout_fraction':float(np.mean(te[1:]==te[:-1]))}


def run(path, outdir, *, scales=(0.,.05,.5)):
    path=Path(path);outdir=Path(outdir);outdir.mkdir(parents=True,exist_ok=True)
    primary,diag=from_extracted_csv(path)
    raw_t,raw_m,raw_diag=integer_timestamp_collapse(path)
    t05,m05=coarsen_by_time_mark(raw_t,raw_m,.5)
    if len(t05)!=len(primary.times) or not np.allclose(t05,primary.times,atol=1.e-9,rtol=0) or not np.array_equal(m05,primary.marks):
        raise AssertionError('Independent integer timestamp collapse disagrees with audited adapter')
    summary={'phase':'11-single-date-Nasdaq-pilot','date':diag['date'],'symbol':diag['symbol'],
             'source_sha256':diag['source_sha256'],'csv_sha256':checksum(path),
             'qc_sha256':checksum(path.with_name(path.name.replace('_displayed_signed.csv','_qc.json'))),
             'protocol':'Morning train 09:30-13:30 ET, afternoon test 13:30-16:00 ET; one date only',
             'beta_grid_per_second':list(BETA_GRID),
             'aggregation':'first event of each (time bucket, mark); not identified parent market orders',
             'adapter_quality_control':diag,'independent_collapse':raw_diag,
             'cautions':['NOT independent-day out-of-sample validation',
                         'not calibrated HJB execution or adverse-jump parameters',
                         'not trading profit','single Nasdaq venue; P hidden unsigned events excluded',
                         'no formal p-values from dependent within-day events'], 'scales':[]}
    model_rows=[]; adaptive_rows=[]; block_rows=[]
    for scale in scales:
        if scale == 0: t,m=raw_t,raw_m
        else: t,m=coarsen_by_time_mark(raw_t,raw_m,float(scale))
        count=metrics(t,m)
        result=compare_session(t,m,betas=BETA_GRID)
        n=result['heldout_events']
        if not n:raise AssertionError('no test events')
        models={rec['name']:model_from_phase8(rec) for rec in result['model_comparison']}
        mod={}
        for rec in result['model_comparison']:
            nm=rec['name'];sc=marked_score_components(models[nm],t,m,SPLIT,END)
            assert abs(sc['full']-rec['test_log_likelihood'])<1.e-7
            mod[nm]={**rec,'timing_ll':sc['timing'],'mark_ll':sc['mark'],
                'expected_test_events':sc['expected_events']}
            model_rows.append({'aggregation_s':scale,'model':nm,'test_events':n,
                'train_events':rec['train_events'],'heldout_ll':rec['test_log_likelihood'],
                'heldout_ll_per_event':rec['test_log_likelihood']/n,
                'timing_ll':sc['timing'],'mark_ll':sc['mark'],
                'model_predicted_test_count':sc['expected_events'],
                'observed_test_count':n,
                'branching_spectral_radius':rec['branching_spectral_radius'],
                'selected_beta':rec['beta_per_second'],
                'converged':rec['converged']})
        ad={}
        for w in (300.,1800.,3600.):
            q=adaptive_total_score(t,m,window_s=w,update_s=60.,prior_s=300.)
            ad[str(int(w))]=q
            adaptive_rows.append({'aggregation_s':scale,'window_s':w,'test_events':n,
                    'heldout_ll':q['full'],'heldout_ll_per_event':q['full']/n,
                    'hawkes_minus_adaptive_per_event':(mod['constant_hawkes']['test_log_likelihood']-q['full'])/n})
        P=fit_first_order_mark_transition(t,m)
        markov_ll=first_order_mark_logscore(t,m,P)
        b=compare_pair_blocks(t,m,models['constant_poisson'],models['constant_hawkes'],width=600.)
        bs=summarize_pair_blocks(b)
        for block in b:block_rows.append({'aggregation_s':scale,**block})
        mbase=mod['constant_hawkes']['test_log_likelihood']
        summary['scales'].append({'aggregation_s':scale,'counts':count,'models':mod,
            'adaptive':ad,'markov_transition':P.tolist(),'markov_mark_ll':markov_ll,
            'hawkes_minus_constant_poisson_per_event':(mbase-mod['constant_poisson']['test_log_likelihood'])/n,
            'hawkes_minus_seasonal_poisson_per_event':(mbase-mod['seasonal_poisson']['test_log_likelihood'])/n,
            'hawkes_minus_best_adaptive_per_event':(mbase-max(v['full'] for v in ad.values()))/n,
            'hawkes_minus_markov_mark_per_event':(mod['constant_hawkes']['mark_ll']-markov_ll)/n,
            'phase9a_10min_block_summary':bs})
        print(f"scale {scale:g}s: n_train={count['train']} n_test={n} "+
              f"Hawkes-Poisson/event={(mbase-mod['constant_poisson']['test_log_likelihood'])/n:+.5f} "+
              f"Hawkes-best-adaptive/event={(mbase-max(v['full'] for v in ad.values()))/n:+.5f}",flush=True)
    (outdir/'AAPL_2019_single_day_results.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    for filename,rows in [('AAPL_2019_model_scores.csv',model_rows),('AAPL_2019_causal_adaptive.csv',adaptive_rows),
                          ('AAPL_2019_clock_blocks.csv',block_rows)]:
        with (outdir/filename).open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        names=['constant_poisson','seasonal_poisson','constant_hawkes','seasonal_hawkes']
        labels=['exact time','50 ms','500 ms']
        x=np.arange(len(summary['scales']))
        fig,ax=plt.subplots(figsize=(8,4.4))
        for name in names:
            gains=[]
            for obj in summary['scales']:
                md=obj['models'];n=obj['counts']['test']
                gains.append((md[name]['test_log_likelihood']-md['constant_poisson']['test_log_likelihood'])/n)
            ax.plot(x,gains,marker='o',label=name.replace('_',' '))
        ax.axhline(0,linestyle='--',linewidth=1,color='grey')
        ax.set_xticks(x,labels);ax.set_ylabel('Held-out log-score gain vs constant Poisson (nats/event)')
        ax.set_title('AAPL Nasdaq 2019-12-30 | One-day event-definition sensitivity')
        ax.legend(fontsize=8);ax.grid(alpha=.25);fig.tight_layout()
        fig.savefig(outdir/'AAPL_2019_aggregation_comparison.png',dpi=165);plt.close(fig)
    except ImportError:pass
    return summary

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--csv',required=True)
    ap.add_argument('--outdir',default='results/phase11')
    args=ap.parse_args()
    run(args.csv,args.outdir)
