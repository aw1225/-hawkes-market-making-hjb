"""Phase 9B: independent-session marked-point-process comparison.

No real multi-day experiment is claimed by this module. Training, hyperparameter
selection and test days are strictly disjoint; Hawkes memory resets daily.
Symbols should be fitted separately. Times are physical seconds of the session.
"""
from __future__ import annotations
from dataclasses import dataclass
from datetime import date
from pathlib import Path
import hashlib
import re
import zipfile
import numpy as np
from scipy.optimize import minimize
from scipy.special import xlogy
from scipy.stats import t as student_t
from .empirical_phase8 import (START, END, Model, excitation_memory, likelihood,
                                load_collapsed_events, coarsen_by_time_mark)
from .empirical_phase9 import marked_score_components, fit_first_order_mark_transition

FILENAME = re.compile(r'^LOBSTER_SampleFile_([A-Z]{1,6})_(\d{4}-\d{2}-\d{2})_(\d+)\.zip$')
PRIMARY_COARSENING_S = 0.5
BETA_GRID_PER_S = (20., 100., 500.)  # exploratory prior grids; 9A already inspected this scale
ADAPTIVE_WINDOWS_S = (300., 1800., 3600.)
ADAPTIVE_UPDATE_S = 60.
ADAPTIVE_PRIOR_S = 300.
SEASONAL_BIN_CANDIDATES_S = (900., 1800., 3600.)


@dataclass(frozen=True)
class Session:
    symbol: str
    day: str
    times: np.ndarray
    marks: np.ndarray
    archive_sha256: str = 'synthetic'

    def __post_init__(self):
        date.fromisoformat(self.day)
        t = np.asarray(self.times, float)
        m = np.asarray(self.marks, int)
        if len(t) == 0 or len(t) != len(m) or np.any(~np.isfinite(t)) or np.any(np.diff(t) <= 0):
            raise ValueError('Each session needs increasing finite event times and equal mark lengths')
        if t[0] < START or t[-1] >= END or np.any((m != 0) & (m != 1)):
            raise ValueError('Events must have two marks and fall inside regular session')


def archive_identity(path):
    path = Path(path)
    match = FILENAME.fullmatch(path.name)
    if not match:
        raise ValueError(f'Unexpected vendor archive naming: {path.name}')
    symbol, day, depth = match.groups()
    date.fromisoformat(day)
    if int(depth) != 10:
        raise ValueError('Phase 9B loader requires Level-10 source archives')
    with zipfile.ZipFile(path) as z:
        files = [n.split('/')[-1] for n in z.namelist() if not n.endswith('/')]
        if z.testzip() is not None:
            raise ValueError('ZIP CRC failed')
        expected = [f'{symbol}_{day}_34200000_57600000_{typ}_10.csv' for typ in ('message', 'orderbook')]
        if not all(item in files for item in expected):
            raise ValueError('Vendor archive does not match claimed symbol/date or data coverage')
    return symbol, day, hashlib.sha256(path.read_bytes()).hexdigest()


def load_session(path, aggregation_s=PRIMARY_COARSENING_S):
    sym, day, sha = archive_identity(path)
    tt, rr, _ = load_collapsed_events(path)
    if aggregation_s:
        tt, rr = coarsen_by_time_mark(tt, rr, aggregation_s)
    return Session(sym, day, tt, rr, sha)


def discover_archives(paths):
    """Metadata-only catalogue: never claims 3 tickers on one date are 3 days."""
    rows=[]
    for path in paths:
        s,d,h=archive_identity(path)
        rows.append({'symbol':s,'date':d,'depth':10,'sha256':h,'filename':Path(path).name})
    pairs=[(x['symbol'],x['date']) for x in rows]
    if len(set(pairs)) != len(pairs):
        raise ValueError('Duplicate symbol/date inputs')
    dates=sorted({x['date'] for x in rows})
    per_symbol={sym:sorted({x['date'] for x in rows if x['symbol']==sym})
                for sym in sorted({x['symbol'] for x in rows})}
    eligible=[sym for sym,ds in per_symbol.items() if len(ds)>=5]
    return {'files':sorted(rows,key=lambda x:(x['symbol'],x['date'])),
            'distinct_dates':dates,'number_of_distinct_dates':len(dates),
            'available_dates_by_symbol':per_symbol,'pilot_eligible_symbols':eligible,
            'independent_day_ready':bool(eligible),
            'warning':('No symbol has five distinct dates for a 2/1/2 train-validation-test pilot'
                       if not eligible else 'An explicit disjoint split with complete ticker/date coverage is still required')}


def validate_split(sessions, train_days, validation_days, test_days, *, min_train=2,min_validation=1,min_test=2):
    """The split is by DATE globally, even across different securities."""
    tr,va,te=[tuple(x) for x in (train_days, validation_days, test_days)]
    if len(set(tr))!=len(tr) or len(set(va))!=len(va) or len(set(te))!=len(te):
        raise ValueError('Repeated dates within one split')
    if len(tr)<min_train or len(va)<min_validation or len(te)<min_test:
        raise ValueError('Need at least 2 train, 1 validation and 2 test dates for a pipeline smoke-run; more are essential for inference')
    if set(tr)&set(va) or set(tr)&set(te) or set(va)&set(te):
        raise ValueError('LEAKAGE: date overlaps across train/validation/test')
    for d in (*tr,*va,*te): date.fromisoformat(d)
    if max(tr)>=min(va) or max(va)>=min(te):
        raise ValueError('LEAKAGE: dates must be strictly chronological across splits')
    symbols={s.symbol for s in sessions}
    for sym in symbols:
        found=[s.day for s in sessions if s.symbol==sym]
        if len(found)!=len(set(found)):
            raise ValueError('Duplicate sessions for one symbol/day')
        missing=(set(tr)|set(va)|set(te))-set(found)
        if missing: raise ValueError(f'Missing {sym} sessions on {sorted(missing)}')
    unused={s.day for s in sessions}-(set(tr)|set(va)|set(te))
    if unused: raise ValueError(f'Unassigned session dates: {sorted(unused)}')
    return {'train':sorted(tr),'validation':sorted(va),'test':sorted(te),
            'symbols':sorted(symbols),'test_inference_ready':len(te)>=5,
            'warning':'Fewer than five independent test dates; all estimates descriptive' if len(te)<5 else None}


def _initial_theta(sessions, degree):
    n=np.sum([np.bincount(s.marks, minlength=2) for s in sessions],axis=0)
    rate=np.maximum(n/(len(sessions)*(END-START)),1.e-8)
    theta=np.zeros((2,degree+1))
    theta[:,0]=np.log(rate)
    return theta


def fit_pooled(sessions, *, degree=2, beta=None):
    """Pooled MLE: likelihood sums OVER sessions; memory never crosses days."""
    if not sessions: raise ValueError('Empty training panel')
    if len({s.symbol for s in sessions}) != 1:
        raise ValueError('Fit one ticker at a time; no cross-asset mixture')
    if degree not in (0,2): raise ValueError('Supported degrees 0,2')
    if beta is not None and beta <= 0: raise ValueError('Positive beta required')
    start=_initial_theta(sessions,degree)
    Z=np.array([[-1.3,-3.5],[-3.5,-1.3]])
    x0=np.r_[start.ravel(),Z.ravel()] if beta is not None else start.ravel()
    bounds=([(-9,4)]+[(-5,5)]*degree)*2 + ([(-9,9)]*4 if beta is not None else [])
    Xs=[excitation_memory(s.times,s.marks,beta) if beta is not None else None for s in sessions]
    n=sum(len(s.marks) for s in sessions)
    def model_at(x):
        theta=x[:2*(degree+1)].reshape(2,degree+1)
        z=x[2*(degree+1):].reshape(2,2) if beta is not None else None
        return Model('pooled_hawkes' if beta is not None else 'pooled_poisson',degree,theta,beta,z)
    def objective(x):
        m=model_at(x)
        ll=0.; grad=np.zeros(len(x))
        for s,X in zip(sessions,Xs):
            ll_i,g=likelihood(m,s.times,s.marks,START,END,X=X,with_gradient=True)
            ll+=ll_i;grad+=g
        return -ll/n,-grad/n
    ans=minimize(objective,x0,jac=True,method='L-BFGS-B',bounds=bounds,
                 options={'maxiter':220,'ftol':1e-11,'gtol':1e-8,'maxls':40})
    model=model_at(ans.x)
    model.converged=bool(ans.success)
    model.train_ll=float(-ans.fun*n)
    model.train_events=int(n)
    return model


def pooled_markov(sessions,pseudo_count=1.):
    """Markov transitions skip cross-day edges. First mark uses pooled marginal."""
    if not sessions or pseudo_count<=0: raise ValueError('Invalid training sessions')
    P=np.full((2,2),float(pseudo_count))
    freq=np.full(2,float(pseudo_count))
    for s in sessions:
        m=s.marks
        freq+=np.bincount(m,minlength=2)
        if len(m)>1: np.add.at(P,(m[:-1],m[1:]),1.)
    return P/P.sum(axis=1,keepdims=True),freq/freq.sum()


def adaptive_markov_score(session, training_sessions, P, first_prob, *, window_s=300.,update_s=60.,prior_s=300.):
    """Prequential timing rate + Markov marks. No test-day future count in a frozen bin."""
    if not training_sessions: raise ValueError('No training sessions')
    if min(window_s,update_s,prior_s)<=0: raise ValueError('Invalid adaptation parameters')
    P=np.asarray(P,float);first_prob=np.asarray(first_prob,float)
    if P.shape!=(2,2) or first_prob.shape!=(2,) or not np.all(P>0) or not np.all(first_prob>0):
        raise ValueError('Invalid probabilities')
    train_total=sum(len(s.marks) for s in training_sessions)
    rate=train_total/(len(training_sessions)*(END-START))
    t=session.times;m=session.marks
    edges=np.r_[np.arange(START,END,update_s),END]
    if abs(edges[-2]-END)<1e-9:edges=edges[:-1]
    timing=0.;expected=0.
    for a,b in zip(edges[:-1],edges[1:]):
        a=float(a);b=float(b)
        prev=max(START,a-window_s)
        nprev=np.searchsorted(t,a,'left')-np.searchsorted(t,prev,'left')
        current=(nprev+prior_s*rate)/(a-prev+prior_s)
        lo,hi=np.searchsorted(t,[a,b],side='left')
        timing+=(hi-lo)*np.log(current)-current*(b-a)
        expected+=current*(b-a)
    prior=np.log(first_prob[m[0]])
    transitions=float(np.log(P[m[:-1],m[1:]]).sum()) if len(m)>1 else 0.
    mark=float(prior+transitions)
    return {'full':float(timing+mark),'timing':float(timing),'mark':mark,
            'expected_events':float(expected),'n':len(t)}



@dataclass
class SeasonalBinPoisson:
    """Piecewise constant marked Poisson clock-seasonality estimated on TRAINING days."""
    width_s: float
    rates: np.ndarray  # shape (n_clock_bins, 2), strictly positive


def fit_seasonal_bins(sessions, width_s=1800., prior_s=300.):
    if not sessions or width_s<=0 or prior_s<=0:
        raise ValueError('Bad seasonal-bin training configuration')
    edges=np.r_[np.arange(START,END,width_s),END]
    if abs(edges[-2]-END)<1e-8:edges=edges[:-1]
    global_counts=sum((np.bincount(s.marks,minlength=2) for s in sessions),np.zeros(2))
    global_rate=global_counts/(len(sessions)*(END-START))
    rates=[]
    for a,b in zip(edges[:-1],edges[1:]):
        counts=np.zeros(2)
        for s in sessions:
            lo,hi=np.searchsorted(s.times,[a,b],side='left')
            counts+=np.bincount(s.marks[lo:hi],minlength=2)
        rates.append((counts+prior_s*global_rate)/(len(sessions)*(b-a)+prior_s))
    return SeasonalBinPoisson(width_s,np.maximum(np.array(rates),1e-12))


def score_seasonal_bins(model,session):
    edges=np.r_[np.arange(START,END,model.width_s),END]
    if abs(edges[-2]-END)<1e-8:edges=edges[:-1]
    if model.rates.shape!=(len(edges)-1,2):
        raise ValueError('Seasonal grid mismatch')
    t=session.times;mark=session.marks
    idx=np.minimum(np.searchsorted(edges,t,side='right')-1,len(edges)-2)
    rates=model.rates[idx]
    ground=rates.sum(axis=1)
    n=len(t)
    integ=float(np.dot(np.diff(edges),model.rates.sum(axis=1)))
    tim=float(np.log(ground).sum()-integ)
    ma=float(np.log(rates[np.arange(n),mark]/ground).sum())
    return {'full':tim+ma,'timing':tim,'mark':ma,'expected_events':integ,'n':n}

def score_panel(model,sessions):
    """Return independent per-day scores; no cross-session Hawkes excitation."""
    rows=[]
    for s in sessions:
        comp=marked_score_components(model,s.times,s.marks,START,END)
        comp.update({'symbol':s.symbol,'date':s.day,'model':model.name})
        rows.append(comp)
    return rows


def paired_day_summary(rows,model_a,model_b):
    """Day is the sampling unit. Small N => no claims of reliable significance."""
    by={(r['date'],r['symbol'],r['model']):r for r in rows}
    days=sorted({(r['date'],r['symbol']) for r in rows})
    out=[]
    for d,sym in days:
        a=by[d,sym,model_a];b=by[d,sym,model_b]
        if a['n']!=b['n']:raise ArithmeticError('Compared models must score identical events')
        out.append({'date':d,'symbol':sym,'events':a['n'],
                    'full_gain':a['full']-b['full'],
                    'gain_per_event':(a['full']-b['full'])/a['n'],
                    'timing_gain_per_event':(a['timing']-b['timing'])/a['n'],
                    'mark_gain_per_event':(a['mark']-b['mark'])/a['n']})
    if not out:raise ValueError('No test days')
    vals=np.array([x['gain_per_event'] for x in out])
    n=len(vals)
    r={'n_days':n,'equal_day_mean_gain_per_event':float(vals.mean()),
       'event_weighted_gain_per_event':float(sum(x['full_gain'] for x in out)/sum(x['events'] for x in out)),
       'individual_days':out,'n_positive_days':int((vals>0).sum()),
       'max_leave_one_day_out_shift':float(max(abs(np.delete(vals,i).mean()-vals.mean()) for i in range(n))) if n>=2 else None}
    if n>=5:
        sem=float(vals.std(ddof=1)/np.sqrt(n))
        crit=float(student_t.ppf(.975,n-1))
        r.update({'day_level_se':sem,'descriptive_t_95ci':[float(vals.mean()-crit*sem),float(vals.mean()+crit*sem)],
                  'warning':'T interval assumes reasonably independent daily scores; verify serial correlation/regime changes'})
    else:
        r['warning']='Fewer than five independent days: no confidence interval or p-value reported'
    return r


def run_split(sessions, train_dates, validation_dates, test_dates, *, betas=BETA_GRID_PER_S,
              windows=ADAPTIVE_WINDOWS_S,seasonal_bins=SEASONAL_BIN_CANDIDATES_S):
    roles=validate_split(sessions,train_dates,validation_dates,test_dates)
    output={'split':roles,'config':{'aggregation_s':PRIMARY_COARSENING_S,
          'hawkes_beta_candidates_per_s':list(betas),'adaptive_windows_s':list(windows),
          'adaptive_update_s':ADAPTIVE_UPDATE_S,'prior_s':ADAPTIVE_PRIOR_S,
          'seasonal_bin_width_candidates_s':list(seasonal_bins)},'securities':{}}
    for sym in roles['symbols']:
        ss=[s for s in sessions if s.symbol==sym]
        train=[s for s in ss if s.day in train_dates]
        valid=[s for s in ss if s.day in validation_dates]
        test=[s for s in ss if s.day in test_dates]
        constant=fit_pooled(train,degree=0)
        seasonal=fit_pooled(train,degree=2)
        hawkes_candidates=[fit_pooled(train,degree=2,beta=beta) for beta in betas]
        good=[m for m in hawkes_candidates if m.converged]
        if not good:raise RuntimeError(f'No converged Hawkes candidate for {sym}')
        def total_score(model,seq):return float(sum(x['full'] for x in score_panel(model,seq)))
        hawkes=max(good,key=lambda m:total_score(m,valid))
        clock_candidates=[fit_seasonal_bins(train,width_s=w) for w in seasonal_bins]
        def clock_ll(m,seq):return float(sum(score_seasonal_bins(m,s)['full'] for s in seq))
        clock=max(clock_candidates,key=lambda m:clock_ll(m,valid))
        P,init=pooled_markov(train)
        adaptive_valid={w:sum(adaptive_markov_score(s,train,P,init,window_s=w)['full'] for s in valid)
                        for w in windows}
        wbest=max(windows,key=lambda w:adaptive_valid[w])
        frozen={'constant_poisson':constant,'seasonal_poisson':seasonal,'seasonal_hawkes':hawkes}
        rows=[]
        for label,model in frozen.items():
            for x in score_panel(model,test):
                x['model']=label
                rows.append(x)
        for s in test:
            x=score_seasonal_bins(clock,s)
            x.update({'date':s.day,'symbol':sym,'model':'clock_seasonal_poisson'})
            rows.append(x)
        for s in test:
            x=adaptive_markov_score(s,train,P,init,window_s=wbest)
            x.update({'date':s.day,'symbol':sym,'model':'adaptive_markov'})
            rows.append(x)
        comparisons={f'hawkes_minus_{baseline}':paired_day_summary(rows,'seasonal_hawkes',baseline)
                     for baseline in ('constant_poisson','seasonal_poisson','clock_seasonal_poisson','adaptive_markov')}
        output['securities'][sym]={'training_days':len(train),'validation_days':len(valid),'testing_days':len(test),
           'selected_beta_per_second':hawkes.beta,'validation_beta_ll':{str(m.beta):total_score(m,valid) for m in good},
           'seasonal_bin_selected_s':clock.width_s,
           'validation_seasonal_clock_ll':{str(m.width_s):clock_ll(m,valid) for m in clock_candidates},
           'adaptive_window_selected_s':wbest,'validation_adaptive_ll':{str(w):v for w,v in adaptive_valid.items()},
           'models_frozen':{k:m.as_dict() for k,m in frozen.items()},
           'per_day_scores':rows,'comparisons':comparisons}
    output['important_limitations']=['No structural identification of parent market orders, maker fills or compensated price jumps.',
       'Independent day labels are necessary, and statistical inference needs many distinct days.',
       'Hyperparameter choices are made on validation days and never on test days.',
       'A fitted execution-event process cannot be inserted directly into the normalized HJB.']
    return output
