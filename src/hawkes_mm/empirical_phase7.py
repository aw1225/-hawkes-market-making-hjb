"""Phase 7: verifiable observational diagnostics for paired official LOBSTER samples.

Outputs only derived aggregate statistics; raw provider rows are neither copied nor published.
Reports event-level and timestamp-collapsed diagnostics, without claiming parent
order identification, structural Hawkes jump calibration or trading-policy P&L.
"""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd


@dataclass
class Session:
    symbol: str
    messages: pd.DataFrame
    book: pd.DataFrame
    message_path: Path
    book_path: Path


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def load_session(symbol: str, message_path: str | Path, book_path: str | Path) -> Session:
    mp, bp = Path(message_path), Path(book_path)
    m = pd.read_csv(mp, header=None)
    b = pd.read_csv(bp, header=None)
    if m.shape[1] != 6 or b.shape[1] != 40 or len(m) != len(b) or len(m) < 2:
        raise ValueError('Expected paired six-column messages and forty-column Level-10 orderbooks of equal length')
    if m.isna().any().any() or b.isna().any().any():
        raise ValueError('Missing message/orderbook entries')
    if not np.isfinite(m.to_numpy(dtype=float)).all() or not np.isfinite(b.to_numpy(dtype=float)).all():
        raise ValueError('Nonfinite message/orderbook entries')
    if (m[0].diff().iloc[1:] < 0).any():
        raise ValueError('Non-monotone time')
    if not m[1].isin([1,2,3,4,5,7]).all():
        raise ValueError('Unexpected event type')
    if not m[5].isin([-1,1]).all() and not (m.loc[m[5] == -1,1] == 7).all():
        raise ValueError('Unexpected direction')
    ask,bid = b[0].to_numpy(),b[2].to_numpy()
    if np.any(ask <= bid) or np.any(bid <= 0) or np.any(b[1] <= 0) or np.any(b[3] <= 0):
        raise ValueError('Invalid best quotes or volumes')
    prices_ask = b.iloc[:,0::4].to_numpy()
    prices_bid = b.iloc[:,2::4].to_numpy()
    sizes_ask = b.iloc[:,1::4].to_numpy()
    sizes_bid = b.iloc[:,3::4].to_numpy()
    if np.any(sizes_ask < 0) or np.any(sizes_bid < 0):
        raise ValueError('Negative displayed sizes')
    # Ignore empty dummy levels when testing price ladder ordering.
    if np.any((np.diff(prices_ask, axis=1) < 0) & (sizes_ask[:,1:] > 0) & (sizes_ask[:,:-1] > 0)):
        raise ValueError('Ask ladder not monotone')
    if np.any((np.diff(prices_bid, axis=1) > 0) & (sizes_bid[:,1:] > 0) & (sizes_bid[:,:-1] > 0)):
        raise ValueError('Bid ladder not monotone')
    return Session(symbol, m, b, mp, bp)


def _finite(x):
    if not len(x):
        return None
    y = float(np.mean(x))
    return y if np.isfinite(y) else None


def _pct(x, p):
    return float(np.quantile(x,p)) if len(x) else None


def _block_ci(time: np.ndarray, y: np.ndarray, *, block_seconds=60., reps=700, seed=712):
    """Descriptive within-day moving time-bucket bootstrap (not multi-day uncertainty)."""
    if not len(y): return [None,None]
    if reps < 20 or block_seconds <= 0: raise ValueError('invalid bootstrap settings')
    b = np.floor((time - 34200.)/block_seconds).astype(int)
    _, inv = np.unique(b, return_inverse=True)
    sums = np.bincount(inv,weights=y)
    counts = np.bincount(inv).astype(int)
    if len(sums) < 2: return [None,None]
    rng = np.random.default_rng(seed)
    m = np.empty(reps)
    for i in range(reps):
        pick = rng.integers(0,len(sums),size=len(sums))
        m[i] = sums[pick].sum() / counts[pick].sum()
    return [float(np.quantile(m,.025)),float(np.quantile(m,.975))]


def _metrics(t, mark, typ, size, reference, post, future, prices, *, bootstrap_reps=700):
    """Bps metrics from raw integer prices; sign +1 denotes aggressive market BUY."""
    sign = np.where(mark==1,1.,-1.)
    fac = sign * (10000. / reference)
    immediate = fac * (post - reference)
    response = fac * (future - reference)
    effective = fac * (prices - reference)
    realized = fac * (prices - future)
    if not np.allclose(effective-realized,response,atol=1.e-9,rtol=1.e-10):
        raise AssertionError('Effective-minus-realized spread identity failed')
    rows=[]
    for k, name in [(None,'all'),(0,'sell'),(1,'buy')]:
        pick = np.ones(len(mark),bool) if k is None else mark==k
        z = response[pick]
        rows.append({'mark':name,'n':int(pick.sum()),
            'mean_signed_response_bps':_finite(z),
            'median_signed_response_bps':_pct(z, .5),
            'positive_response_fraction':_finite(z>0),
            'mean_immediate_bps':_finite(immediate[pick]),
            'mean_effective_halfspread_bps':_finite(effective[pick]),
            'mean_realized_halfspread_bps':_finite(realized[pick]),
            'mean_trade_size_shares':_finite(size[pick]),
            'block_ci95_descriptive':_block_ci(t[pick],z,reps=bootstrap_reps,seed=712+(0 if k is None else k+1))})
    return rows



def descriptive_clustering(unique_t: np.ndarray, unique_mark: np.ndarray):
    """Raw point-process diagnostics. NOT evidence for a correctly specified Hawkes model."""
    if len(unique_t) < 3:
        return {'n_timestamps':int(len(unique_t))}
    p_buy=float(np.mean(unique_mark==1))
    same=float(np.mean(unique_mark[1:]==unique_mark[:-1]))
    result={'n_timestamps':int(len(unique_t)),
            'market_buy_fraction':p_buy,
            'same_mark_adjacent_fraction':same,
            'iid_mark_same_fraction':p_buy*p_buy+(1-p_buy)*(1-p_buy),
            'fano_count_diagnostics':[]}
    for bin_width in (1.,5.,30.):
        # 09:30 to 16:00 (NY local time); all bins are equal width.
        bins=np.arange(34200.,57600.+bin_width,bin_width)
        counts=np.histogram(unique_t,bins=bins)[0]
        mean=float(counts.mean())
        ratio=float(counts.var(ddof=1)/mean) if mean>0 else None
        # Divide into 30-minute segments to reduce, but not eliminate,
        # intraday nonstationarity. The metric is descriptive only.
        segment_len=int(1800/bin_width)
        group=counts.reshape(-1,segment_len)
        fano=[]
        for g in group:
            fano.append(float(g.var(ddof=1)/g.mean()) if g.mean()>0 else None)
        valid=[x for x in fano if x is not None]
        result['fano_count_diagnostics'].append({'bin_seconds':bin_width,
               'full_session_fano':ratio,
               'median_30min_window_fano':float(np.median(valid)) if valid else None,
               'minimum_30min_window_fano':float(min(valid)) if valid else None,
               'maximum_30min_window_fano':float(max(valid)) if valid else None})
    return result


def summarize_session(session: Session, horizons=(1.,5.,30.), bootstrap_reps=700):
    m,b = session.messages, session.book
    t=m[0].to_numpy(dtype=float)
    typ=m[1].to_numpy(dtype=int)
    d=m[5].to_numpy(dtype=int)
    size=m[3].to_numpy(dtype=float)
    trade_price=m[4].to_numpy(dtype=float)
    book=b.to_numpy()
    ask,bid=book[:,0].astype(float),book[:,2].astype(float)
    mid=(ask+bid)/2.
    is_exec=np.isin(typ,[4,5]); elig=np.flatnonzero(is_exec & (np.arange(len(t))>0))
    marks=np.where(d[elig]==1,0,1)
    spreads=(ask-bid)*10000./mid
    l1=(book[:,3]-book[:,1])/(book[:,3]+book[:,1])
    l10_bid=book[:,3::4].sum(axis=1)
    l10_ask=book[:,1::4].sum(axis=1)
    l10=(l10_bid-l10_ask)/(l10_bid+l10_ask)
    same_t=np.diff(t)==0
    # First and last trade execution records with a shared timestamp often
    # represent fragmented executions; unique timestamps are not parent IDs.
    exec_t=t[elig]
    distinct,first,count=np.unique(exec_t,return_index=True,return_counts=True)
    # Identify timestamps having both aggressor sides and exclude these from
    # timestamp-collapse analysis rather than falsely assigning an order sign.
    mark_lo=np.minimum.reduceat(marks,first)
    mark_hi=np.maximum.reduceat(marks,first)
    good_times=mark_lo==mark_hi
    n_mixed=int(np.sum(~good_times))
    # Group all executions at time t; choose last post-event quote for the whole
    # timestamp and last book strictly before t as the pre-event reference.
    orig_last=elig[first+count-1]
    n_at_time = np.searchsorted(t,distinct,side='left')
    last_at_time = np.searchsorted(t,distinct,side='right') - 1
    pre_idx = n_at_time-1
    grp_shares=np.add.reduceat(size[elig],first)
    grp_notional=np.add.reduceat((size*trade_price)[elig],first)
    grp_vwap=grp_notional/grp_shares
    out={'symbol':session.symbol,'date':'2012-06-21', 'level':10,
         'messages_sha256':sha256(session.message_path),
         'orderbook_sha256':sha256(session.book_path),
         'rows':len(m), 'start_seconds':float(t[0]),'end_seconds':float(t[-1]),
         'event_type_counts':{str(i):int(np.count_nonzero(typ==i)) for i in np.unique(typ)},
         'visible_executions':int(np.sum(typ==4)),'hidden_executions':int(np.sum(typ==5)),
         'market_sells':int(np.sum((typ==4)|(typ==5)) - np.sum(d[is_exec]==-1)),
         'market_buys':int(np.sum(d[is_exec]==-1)),
         'identical_time_adjacent_rows':int(np.sum(same_t)),
         'distinct_execution_timestamps':int(len(distinct)),
         'execution_timestamps_multiple_rows':int(np.sum(count>1)),
         'execution_timestamps_mixed_sign':n_mixed,
         'descriptive_order_flow_clustering':descriptive_clustering(distinct[good_times],mark_lo[good_times]),
         'best_spread_bps':{'median':_pct(spreads,.5),'mean':_finite(spreads),'p95':_pct(spreads,.95)},
         'quote_imbalance':{'l1_mean':_finite(l1),'l10_mean':_finite(l10)},
         'fraction_mid_unchanged_at_execution':{str(et):_finite(mid[ix]==mid[ix-1]) for et in (4,5) for ix in [np.flatnonzero((typ==et)&(np.arange(len(t))>0))]},
         'horizons':[]}
    for h in horizons:
        h=float(h)
        if h<=0:raise ValueError('horizons must be positive')
        keep=(t[elig]+h <= t[-1])
        ids=elig[keep]; future_i=np.searchsorted(t,t[ids]+h,side='right')-1
        trade_metrics=_metrics(t[ids],np.where(d[ids]==1,0,1),typ[ids],size[ids],
                                mid[ids-1],mid[ids],mid[future_i],trade_price[ids],bootstrap_reps=bootstrap_reps)
        # Note: mixed-mark timestamps excluded, and no inference that a single
        # timestamp is equivalent to one distinct parent trade/order.
        chosen=good_times & (pre_idx>=0) & (distinct+h <= t[-1])
        indices=np.flatnonzero(chosen)
        future_j = np.searchsorted(t,distinct[indices]+h,side='right')-1
        collapsed=_metrics(distinct[indices],mark_lo[indices],np.zeros(len(indices),dtype=int),
                       grp_shares[indices],mid[pre_idx[indices]],mid[last_at_time[indices]],
                       mid[future_j],grp_vwap[indices],bootstrap_reps=bootstrap_reps)
        # Executions alone: magnitude of effective spread, hidden vs visible
        by_type=[]
        for event_type in (4,5):
            sub=ids[typ[ids]==event_type]
            if len(sub)==0:continue
            mm=np.where(d[sub]==1,0,1)
            ms=_metrics(t[sub],mm,typ[sub],size[sub],mid[sub-1],mid[sub],
                   mid[np.searchsorted(t,t[sub]+h,side='right')-1],trade_price[sub],bootstrap_reps=bootstrap_reps)
            by_type.append({'type':event_type,'all':ms[0]})
        # Pre-event L1/L10 imbalance vs signed future price changes; descriptive bins.
        # Use four bins across all qualifying execution events with strict deterministic boundaries.
        signed = np.where(d[ids]==1,-1.,1.)*10000. * (mid[future_i]-mid[ids-1])/mid[ids-1]
        bin_results=[]
        for tag,signal in [('L1',l1[ids-1]),('L10',l10[ids-1])]:
            edges=np.unique(np.quantile(signal,[0,.25,.5,.75,1.]))
            for k in range(len(edges)-1):
                pick=(signal>=edges[k])&((signal<=edges[k+1]) if k==len(edges)-2 else (signal<edges[k+1]))
                if pick.any():
                    bin_results.append({'signal':tag,'range':[float(edges[k]),float(edges[k+1])],
                                        'n':int(pick.sum()),'mean_response_bps':_finite(signed[pick]),
                                        'market_buy_fraction':_finite(d[ids][pick]==-1)})
        core=(t[ids]>=36000.)&(t[ids]<55800.)
        open_window=t[ids]<36000.
        close_window=t[ids]>=55800.
        time_slices={'core_1000_1530':{'n':int(np.sum(core)),'mean_response_bps':_finite(signed[core])},
                     'open_0930_1000':{'n':int(np.sum(open_window)),'mean_response_bps':_finite(signed[open_window])},
                     'close_1530_1600':{'n':int(np.sum(close_window)),'mean_response_bps':_finite(signed[close_window])}}
        out['horizons'].append({'seconds':h,'n_execution_rows':int(len(ids)),
              'time_window_sensitivity':time_slices,
              'event_level':trade_metrics,'timestamp_collapsed':collapsed,
              'visible_hidden':by_type,'pre_event_imbalance_bins':bin_results,
              'n_timestamp_groups':int(len(indices))})
    return out
