"""Phase 9A: auditable out-of-TRAINING (but not independent-day) log-score attribution.

Reuses Phase 8's training-selected fixed-beta candidates, not new heldout optimisations.
Outputs aggregates only; never redistributes provider event data.
"""
from __future__ import annotations
import argparse,csv,hashlib,json
from pathlib import Path
from hawkes_mm.empirical_phase8 import load_collapsed_events,coarsen_by_time_mark,fit_poisson,fit_model,likelihood,START,SPLIT,END
from hawkes_mm.empirical_phase9 import (
 model_from_phase8,compare_pair_blocks,summarize_pair_blocks,adaptive_total_score,fit_first_order_mark_transition,first_order_mark_logscore
)


def run(zips, repo_root:Path, outdir:Path):
    outdir=Path(outdir);outdir.mkdir(parents=True,exist_ok=True)
    prev=json.loads((repo_root/'results/phase8/phase8_event_aggregation_sensitivity.json').read_text())
    first=json.loads((repo_root/'results/phase8/phase8_intraday_model_comparison.json').read_text())
    premaps={(r['symbol'],r['coarsening_seconds']):r for r in prev}
    original={x['symbol']:{m['name']:m for m in x['model_comparison']} for x in first['tickers']}
    records=[];blocks_out=[]; original_attribution=[]; adaptive_results=[]; markov_results=[]
    for path in sorted(map(Path,zips)):
        symbol=path.name.split('_')[2]
        t,m,stats=load_collapsed_events(path)
        for scale in (0.,.05,.5):
            tt,mm=(t,m) if scale==0 else coarsen_by_time_mark(t,m,scale)
            old=premaps[symbol,scale]
            poisson=fit_poisson(tt,mm,0)
            hawkes=fit_model(tt,mm,0,beta=old['selected_beta_per_s'],start_theta=poisson.theta)
            if not hawkes.converged:
                raise RuntimeError(f'Hawkes solver failure: {symbol} {scale}')
            l_p=likelihood(poisson,tt,mm,SPLIT,END)
            l_h=likelihood(hawkes,tt,mm,SPLIT,END)
            if abs(l_p-old['test_loglik_Poisson'])>5e-5 or abs(l_h-old['test_loglik_Hawkes'])>5e-5:
                raise ArithmeticError(f'Phase 8 regression mismatch: {symbol} {scale}, {l_p,l_h}')
            summaries={}
            for blockwidth in (300.,600.,1800.):
                bs=compare_pair_blocks(tt,mm,poisson,hawkes,width=blockwidth)
                su=summarize_pair_blocks(bs)
                if abs(su['gain_full']-(l_h-l_p))>5e-7:
                    raise ArithmeticError('Block log score is inconsistent with original Phase 8')
                summaries[str(int(blockwidth))]=su
                if blockwidth==600.:
                    for b in bs:
                        blocks_out.append({'symbol':symbol,'aggregation_s':scale,'block_s':int(blockwidth),**b})
            r={'symbol':symbol,'date':'2012-06-21','aggregation_s':scale,'train_events':old['train_events'],
               'heldout_events':old['heldout_events'],'beta':hawkes.beta,
               'p_LL':l_p,'h_LL':l_h,'baseline':'constant_poisson',
               'beta_grid_selection':'Phase8 exploratory training-selected beta, after exploratory grid expansion',
               'blocks':summaries,'src_zip_sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
            records.append(r)
            ptrans=fit_first_order_mark_transition(tt,mm)
            markov_ll=first_order_mark_logscore(tt,mm,ptrans)
            hbs=compare_pair_blocks(tt,mm,poisson,hawkes,width=600.)
            hmark=sum(x['hawkes_mark'] for x in hbs)
            htiming=sum(x['hawkes_timing'] for x in hbs)
            markov_results.append({'symbol':symbol,'aggregation_s':scale,'heldout_events':old['heldout_events'],
                'markov_transitions':ptrans.tolist(),'markov_mark_LL':markov_ll,
                'hawkes_mark_LL':hmark,'Hawkes_minus_Markov_mark_per_event':(hmark-markov_ll)/old['heldout_events']})
            for W,step in ((300.,60.),(1800.,60.),(3600.,300.)):
                adapt=adaptive_total_score(tt,mm,window_s=W,update_s=step,prior_s=300.)
                result={'symbol':symbol,'aggregation_s':scale,'window_s':W,'rate_update_s':step,
                    'prior_exposure_s':300.,'n_events':old['heldout_events'],
                    'adaptive_full':adapt['full'],'adaptive_timing':adapt['timing'],
                    'adaptive_mark':adapt['mark'],'adaptive_expected_events':adapt['expected_events'],
                    'Hawkes_minus_adaptive_per_event':(l_h-adapt['full'])/old['heldout_events'],
                    'Hawkes_minus_adaptive_timing_per_event':(htiming-adapt['timing'])/old['heldout_events']}
                result['Hawkes_minus_adaptive_mark_per_event']=(hmark-adapt['mark'])/old['heldout_events']
                result['Hawkes_minus_adaptive_timing_plus_Markov_mark_per_event']=(l_h-(adapt['timing']+markov_ll))/old['heldout_events']
                if abs(result['Hawkes_minus_adaptive_per_event']-(result['Hawkes_minus_adaptive_timing_per_event']+result['Hawkes_minus_adaptive_mark_per_event']))>1e-8:
                    raise ArithmeticError('Adaptive score decomposition does not add up')
                adaptive_results.append(result)
            print('Phase9A',symbol,'aggregate',scale,'beta',hawkes.beta,'total gain',round((l_h-l_p)/old['heldout_events'],4),'timing',round(summaries['600']['gain_timing_per_event'],4),'mark',round(summaries['600']['gain_mark_per_event'],4),flush=True)
        # Phase 8 20/s (original) models are also frozen, for a seasonal baseline sensitivity.
        models={name:model_from_phase8(raw) for name,raw in original[symbol].items()}
        for title,p,h in [('original_constant','constant_poisson','constant_hawkes'),
                          ('original_seasonal','seasonal_poisson','seasonal_hawkes')]:
            oldp=original[symbol][p]['test_log_likelihood']; oldh=original[symbol][h]['test_log_likelihood']
            bs=compare_pair_blocks(t,m,models[p],models[h],width=600.)
            summary=summarize_pair_blocks(bs)
            if abs(summary['gain_full']-(oldh-oldp))>5e-6:
                raise ArithmeticError(f'Original parameter reconstruction failed: {symbol}, {title}')
            original_attribution.append({'symbol':symbol,'comparison':title,'p_LL':oldp,'h_LL':oldh,'n_events':summary['n_events'],'results':summary})
    output={'phase':'9A','version':'0.10.0','session':'2012-06-21','session_count':1,
            'reused_beta_choices_from':'phase8_event_aggregation_sensitivity.json (frozen training choices)',
            'note':'No extra training dates; numerical and descriptive robustness only. No market-order parent identification, Hawkes structural calibration, HJB transport or trading-profit inference.',
            'comparison':records,'original_phase8_20s_marked_fit':original_attribution, 'adaptive_rate_benchmark':adaptive_results,'first_order_mark_baseline':markov_results}
    (outdir/'phase9_score_attribution.json').write_text(json.dumps(output,indent=2)+'\n')
    fields=['symbol','aggregation_s','heldout_events','beta','gain_full_per_event','gain_timing_per_event','gain_mark_per_event',
            'positive_total_blocks_10min','n_blocks_10min','Hawkes_beats_retrospective_Poisson_10min']
    with (outdir/'phase9_score_attribution.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for r in records:
            s=r['blocks']['600']
            w.writerow({'symbol':r['symbol'],'aggregation_s':r['aggregation_s'],
                'heldout_events':r['heldout_events'],'beta':r['beta'],
                'gain_full_per_event':s['gain_full_per_event'],
                'gain_timing_per_event':s['gain_timing_per_event'],
                'gain_mark_per_event':s['gain_mark_per_event'],
                'positive_total_blocks_10min':s['positive_total_blocks'],
                'n_blocks_10min':s['n_blocks'],
                'Hawkes_beats_retrospective_Poisson_10min':s['hawkes_better_than_same_block_in_sample_poisson']})
    with (outdir/'phase9_ten_minute_clock_blocks.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(blocks_out[0]));w.writeheader();w.writerows(blocks_out)
    with (outdir/'phase9_first_order_mark_baselines.csv').open('w',newline='') as f:
        keys=['symbol','aggregation_s','heldout_events','markov_mark_LL','hawkes_mark_LL','Hawkes_minus_Markov_mark_per_event']
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader()
        for r in markov_results:w.writerow({k:r[k] for k in keys})
    with (outdir/'phase9_adaptive_rate_baselines.csv').open('w',newline='') as f:
        keys=list(adaptive_results[0]);w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(adaptive_results)
    return output

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--zips',nargs='+',required=True)
    ap.add_argument('--outdir',default='results/phase9')
    args=ap.parse_args()
    repo=Path(__file__).resolve().parents[1]
    run(args.zips,repo,Path(args.outdir))
