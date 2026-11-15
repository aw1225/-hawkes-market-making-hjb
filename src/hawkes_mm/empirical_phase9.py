"""Phase 9A: additive, causal holdout log-score attribution and clock-block audit.

All diagnostics are strictly ONE-DAY observational, and cannot identify parent orders.
No data from the held-out period are used for parameter fitting in the imported
Phase 8 models. The 'oracle' block Poisson model below is explicitly *infeasible*,
because its rates are retrospectively estimated on the evaluated block itself.
"""
from __future__ import annotations
from dataclasses import dataclass
from scipy.special import xlogy
import numpy as np
from .empirical_phase8 import (
    Model, design, quadrature, excitation_memory, integrated_memory,
    likelihood, START, SPLIT, END,
)


def model_from_phase8(rec: dict) -> Model:
    """Losslessly recover fitted Hawkes parameters from Phase 8's stored A.

    The original fit uses .95 * beta times 3-way softmax logits(z0,z1,0)
    independently for each exciting mark (matrix column).
    """
    beta=rec['beta_per_second']
    theta=np.asarray(rec['theta_log_baseline'], dtype=float)
    if beta is None:
        return Model(rec['name'],int(rec['degree']),theta)
    A=np.asarray(rec['A_per_second'],float)
    if A.shape!=(2,2) or np.any(A<=0):
        raise ValueError('Cannot reconstruct the recorded Hawkes matrix')
    remainder=.95*beta-A.sum(axis=0)
    if np.any(remainder<=0):
        raise ValueError('Hawkes matrix violates softmax parameterization')
    z=np.log(A/remainder[None,:])
    model=Model(rec['name'],int(rec['degree']),theta,beta,z)
    if not np.allclose(model.A,A,rtol=1e-12,atol=1e-12):
        raise ArithmeticError('Stored Phase8 matrix reconstruction error')
    return model


def marked_score_components(model:Model, t, marks, a, b, *, X=None):
    """Decompose heldout marked point process logscore into timing and mark.

    ∑ log λ_(mark_i)(t_i-) - ∫Σ λ_r dt
      = [∑ log Σλ_r(t_i-) - ∫Σλ_r dt]
      + ∑ log [λ_(mark_i)(t_i-)/Σλ_r(t_i-)].
    """
    t=np.asarray(t,float); marks=np.asarray(marks,int)
    if not b>a or len(t)!=len(marks): raise ValueError('Invalid score interval / events')
    lo,hi=np.searchsorted(t,[a,b],side='left')
    ti=t[lo:hi]; rr=marks[lo:hi]
    mu=np.exp(np.clip(design(ti,model.degree)@model.theta.T,-40,40))
    A=model.A
    if model.beta is not None:
        if X is None: X=excitation_memory(t,marks,model.beta)
        lam=mu+X[lo:hi]@A.T
        im=integrated_memory(t,marks,X,model.beta,a,b)
        integrated_h=float(np.sum(A*im[None,:]))
    else:
        lam=mu
        integrated_h=0.0
    if np.any(lam<=0): raise ValueError('nonpositive intensity')
    Bq,w=quadrature(a,b,model.degree,n=40)
    integrated_base=float(np.dot(w,np.exp(np.clip(Bq@model.theta.T,-40,40)).sum(axis=1)))
    total=lam.sum(axis=1)
    mark_score=float(np.log(lam[np.arange(len(rr)),rr]/total).sum())
    timing_score=float(np.log(total).sum()-(integrated_base+integrated_h))
    full=timing_score+mark_score
    return {'n':int(len(rr)), 'timing':timing_score,'mark':mark_score,'full':full,
            'integrated_intensity':integrated_base+integrated_h,
            'expected_events':integrated_base+integrated_h,
            'observed_events':int(len(rr))}


def blockwise_score(model,t,marks,a,b,width=600.,*,X=None):
    if width<=0 or b<=a: raise ValueError('Invalid block width')
    edges=np.r_[np.arange(a,b,width,dtype=float),b]
    if abs(edges[-2]-b)<1e-8: edges=edges[:-1]
    out=[]
    for aa,bb in zip(edges[:-1],edges[1:]):
        comp=marked_score_components(model,t,marks,float(aa),float(bb),X=X)
        out.append({'start':float(aa),'end':float(bb),**comp})
    return out


def profiled_poisson_block_score(marks, t, a, b):
    """INFEASIBLE: best constant marked Poisson intensities *within that same block*.

    This is not a heldout forecast and must never be classified as predictive.
    """
    lo,hi=np.searchsorted(t,[a,b],side='left')
    counts=np.bincount(np.asarray(marks[lo:hi],int),minlength=2)
    dt=b-a
    if dt<=0: raise ValueError('Invalid interval')
    return float(np.sum(xlogy(counts,counts/dt)-counts))


def compare_block_scores(t,marks,models:dict,a=SPLIT,b=END,width=600.):
    if set(models)!={'constant_poisson','constant_hawkes','seasonal_poisson','seasonal_hawkes'}:
        raise ValueError('Expected matching baseline pairs')
    model_blocks={}
    for name,model in models.items():
        X=excitation_memory(t,marks,model.beta) if model.beta is not None else None
        model_blocks[name]=blockwise_score(model,t,marks,a,b,width,X=X)
        direct=likelihood(model,t,marks,a,b,X=X)
        blocktotal=sum(r['full'] for r in model_blocks[name])
        if abs(blocktotal-direct)>1e-7*max(1,abs(direct)):
            raise ArithmeticError(f'Additivity failed for {name}: {direct}, {blocktotal}')
    blocks=[]
    for i,base in enumerate(model_blocks['constant_poisson']):
        r={'start':base['start'],'end':base['end'],'n_events':base['n']}
        r['oracle_block_Poisson_LL_IN_SAMPLE']=profiled_poisson_block_score(marks,t,base['start'],base['end'])
        for name,bs in model_blocks.items():
            obj=bs[i]
            for part in ('full','timing','mark'):
                r[f'{name}_{part}']=obj[part]
            r[f'{name}_expected_n']=obj['expected_events']
        for label,p,h in [('constant','constant_poisson','constant_hawkes'),('seasonal','seasonal_poisson','seasonal_hawkes')]:
            for part in ('full','timing','mark'):
                r[f'{label}_gain_{part}']=r[f'{h}_{part}']-r[f'{p}_{part}']
        blocks.append(r)
    return blocks


def summarize_blocks(blocks):
    summary={'n_blocks':len(blocks),'n_events':sum(x['n_events'] for x in blocks)}
    for label in ('constant','seasonal'):
        for part in ('full','timing','mark'):
            vals=np.array([x[f'{label}_gain_{part}'] for x in blocks])
            summary[f'{label}_{part}_gain_total']=float(vals.sum())
            summary[f'{label}_{part}_gain_per_event']=float(vals.sum()/summary['n_events'])
            summary[f'{label}_{part}_positive_blocks']=int((vals>0).sum())
            summary[f'{label}_{part}_negative_blocks']=int((vals<0).sum())
            summary[f'{label}_{part}_min_block']=float(vals.min())
            summary[f'{label}_{part}_max_block']=float(vals.max())
    for h in ('constant_hawkes','seasonal_hawkes'):
        summary[f'{h}_beats_retrospective_oracle_blocks']=sum(
            r[f'{h}_full']>r['oracle_block_Poisson_LL_IN_SAMPLE'] for r in blocks)
    summary['warning']='Descriptive blocks of one date, NOT independent trading-day replicates; retrospective block-Poisson is nonpredictive.'
    return summary


def compare_pair_blocks(t, marks, poisson:Model, hawkes:Model, a=SPLIT,b=END,width=600.):
    """Score a frozen, same-event-definition, training-only fitted model pair."""
    out={}
    for lab,model in [('poisson',poisson),('hawkes',hawkes)]:
        X=excitation_memory(t,marks,model.beta) if model.beta is not None else None
        out[lab]=blockwise_score(model,t,marks,a,b,width,X=X)
        delta=abs(sum(x['full'] for x in out[lab])-likelihood(model,t,marks,a,b,X=X))
        if delta>1e-7*max(1,abs(likelihood(model,t,marks,a,b,X=X))):
            raise ArithmeticError('Log score is not additive across blocks')
    rows=[]
    for p,h in zip(out['poisson'],out['hawkes']):
        row={'start':p['start'],'end':p['end'],'n_events':p['n'],
             'retrospective_poisson_LL':profiled_poisson_block_score(marks,t,p['start'],p['end'])}
        for name,rec in [('poisson',p),('hawkes',h)]:
            for field in ('full','timing','mark','expected_events'):
                row[f'{name}_{field}']=rec[field]
        for field in ('full','timing','mark'):
            row[f'gain_{field}']=h[field]-p[field]
        rows.append(row)
    return rows


def summarize_pair_blocks(rows):
    n=sum(r['n_events'] for r in rows)
    s={'n_events':n,'n_blocks':len(rows),'positive_total_blocks':sum(r['gain_full']>0 for r in rows),
       'hawkes_better_than_same_block_in_sample_poisson':sum(r['hawkes_full']>r['retrospective_poisson_LL'] for r in rows),
       'poisson_better_than_same_block_in_sample_poisson':sum(r['poisson_full']>r['retrospective_poisson_LL'] for r in rows)}
    for field in ('full','timing','mark'):
        s[f'gain_{field}']=float(sum(r[f'gain_{field}'] for r in rows))
        s[f'gain_{field}_per_event']=float(s[f'gain_{field}']/n)
        s[f'positive_{field}_blocks']=sum(r[f'gain_{field}']>0 for r in rows)
    s['hawkes_expected_events']=float(sum(r['hawkes_expected_events'] for r in rows))
    s['poisson_expected_events']=float(sum(r['poisson_expected_events'] for r in rows))
    s['warning']='Descriptive clock-time segments of one trading date, not independent dates or calibration p-values.'
    return s


def adaptive_rates_at(t,marks,clock,*,window_s=1800.,prior_s=300.,train_end=SPLIT,train_start=START):
    """Causal trailing-window counts + frozen morning rate prior.

    No observation at/after `clock` is used. This is a predictable adaptive
    intensity model, NOT independent-increments Poisson unconditional on history.
    """
    t=np.asarray(t,float); marks=np.asarray(marks,int)
    if window_s<=0 or prior_s<=0 or clock<train_end or train_end<=train_start:
        raise ValueError('Invalid causal window or prior')
    if len(t)!=len(marks) or np.any(np.diff(t)<=0):
        raise ValueError('Invalid event path')
    ibeg=np.searchsorted(t,train_start,'left'); iend=np.searchsorted(t,train_end,'left')
    train_counts=np.bincount(marks[ibeg:iend],minlength=2)
    rate_prior=train_counts/(train_end-train_start)
    a=max(train_start,clock-window_s)
    lo,hi=np.searchsorted(t,[a,clock],side='left')
    past=np.bincount(marks[lo:hi],minlength=2)
    effective_w=clock-a
    return (past+prior_s*rate_prior)/(effective_w+prior_s)


def adaptive_block_scores(t,marks,a=SPLIT,b=END,*,window_s=1800.,update_s=60.,prior_s=300.):
    """Causal marked likelihood using rates frozen at start of each clock update bin."""
    if not b>a or update_s<=0: raise ValueError('Invalid scoring window')
    edges=np.r_[np.arange(a,b,update_s),b]
    if abs(edges[-2]-b)<1e-8: edges=edges[:-1]
    out=[]
    for aa,bb in zip(edges[:-1],edges[1:]):
        rates=adaptive_rates_at(t,marks,float(aa),window_s=window_s,prior_s=prior_s,train_end=a)
        lo,hi=np.searchsorted(t,[aa,bb],side='left')
        counts=np.bincount(marks[lo:hi],minlength=2)
        nr=int(counts.sum())
        ground=rates.sum()
        expected=float(ground*(bb-aa))
        timing=float(nr*np.log(ground)-expected)
        mark=float(np.sum(xlogy(counts,rates/ground)))
        out.append({'start':float(aa),'end':float(bb),'n_events':nr,
                    'timing':timing,'mark':mark,'full':timing+mark,
                    'expected_events':expected,
                    'rates':rates.tolist()})
    return out


def adaptive_total_score(t,marks,*,a=SPLIT,b=END,window_s=1800.,update_s=60.,prior_s=300.):
    r=adaptive_block_scores(t,marks,a,b,window_s=window_s,update_s=update_s,prior_s=prior_s)
    return {k:float(sum(x[k] for x in r)) for k in ('timing','mark','full','expected_events')}


def fit_first_order_mark_transition(t, marks, *, train_start=START, train_end=SPLIT, pseudo_count=1.):
    """Training-only first-order mark-transition probabilities with Laplace smoothing."""
    t=np.asarray(t,float); marks=np.asarray(marks,int)
    if pseudo_count<=0 or len(t)!=len(marks) or np.any(np.diff(t)<=0):
        raise ValueError('Invalid mark training data')
    lo,hi=np.searchsorted(t,[train_start,train_end],side='left')
    train=marks[lo:hi]
    if len(train)<3:raise ValueError('Too few training events')
    counts=np.full((2,2),float(pseudo_count))
    np.add.at(counts,(train[:-1],train[1:]),1.)
    return counts/counts.sum(axis=1,keepdims=True)


def first_order_mark_logscore(t,marks,P,*,a=SPLIT,b=END):
    """Causal heldout mark prediction, with the preceding training event at first test."""
    t=np.asarray(t,float);marks=np.asarray(marks,int);P=np.asarray(P,float)
    lo,hi=np.searchsorted(t,[a,b],side='left')
    if lo==0 or hi<=lo or P.shape!=(2,2) or np.any(P<=0) or not np.allclose(P.sum(axis=1),1):
        raise ValueError('Invalid mark history or transition matrix')
    return float(np.log(P[marks[lo-1:hi-1],marks[lo:hi]]).sum())
