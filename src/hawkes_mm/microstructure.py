"""Phase 5: optional LOBSTER top-of-book trade/quote diagnostics.

LOBSTER message rows align with POST-event order-book snapshots. Execution
rows: event type 4 (visible) or 5 (hidden). ``direction`` is the resting
LIMIT side: +1 resting BUY -> market SELL (model mark 0); -1 resting SELL ->
market BUY (model mark 1). See the LOBSTER official DataStructure guidance.

No transaction data are bundled. Caller supplies official downloaded sample.
The signed mid-price response is observational and NOT a structural causal
adverse-selection parameter. It may contain drift, exogenous news and quote
revision effects; execution price does not imply our own quote fills.
"""
from __future__ import annotations
from dataclasses import dataclass
import csv
from pathlib import Path
import numpy as np


@dataclass(frozen=True)
class TradeResponse:
    time: np.ndarray
    mark: np.ndarray       # 0 market sell, 1 market buy
    event_type: np.ndarray
    size: np.ndarray
    immediate_bps: np.ndarray
    signed_response_bps: np.ndarray
    posttrade_bps: np.ndarray
    effective_halfspread_bps: np.ndarray
    realized_halfspread_bps: np.ndarray
    horizon_seconds: float
    observed_price_unit: str = 'basis points of pre-trade midquote'


def _read_numeric_csv(path, min_cols: int):
    rows=[]
    with Path(path).open(newline='') as f:
        for no,line in enumerate(csv.reader(f),1):
            if not line:continue
            if len(line)<min_cols:
                raise ValueError(f'{path}: row {no} has fewer than {min_cols} columns')
            try:
                vals=[float(x) for x in line]
            except ValueError as exc:
                raise ValueError(f'{path}: row {no} is not numeric; LOBSTER official CSVs have no header') from exc
            if not np.all(np.isfinite(vals)):
                raise ValueError(f'{path}: nonfinite input at row {no}')
            rows.append(vals)
    if not rows: raise ValueError(f'{path}: empty CSV')
    if len({len(x) for x in rows})!=1:raise ValueError(f'{path}: ragged rows')
    return np.asarray(rows,dtype=float)


def load_lobster_trade_responses(messages, orderbook, *, horizon_seconds=5., include_hidden=True):
    """Construct a fixed-wall-clock signed midquote response from paired files.

    The reference mid at event i is from row i-1 (pre-event). Future mid is
    last post-event book at or before t_i+h, to avoid future-look-ahead. Only
    events with a full data horizon are used. Trade prices and quotes are in
    1e-4 USD (the ratio cancels this scale). Rows with invalid quotes dropped.
    Equal-timestamp rows follow file order. The i=0 event has no pre-event
    quote and is excluded. No within-session resampling or days joined.
    """
    h=float(horizon_seconds)
    if not np.isfinite(h) or h<=0:raise ValueError('horizon_seconds must be >0')
    msg=_read_numeric_csv(messages,6)
    ob=_read_numeric_csv(orderbook,4)
    if len(msg)!=len(ob):raise ValueError('LOBSTER message and orderbook row counts differ')
    times=msg[:,0]
    if np.any(np.diff(times)<0):raise ValueError('event timestamps are not ordered')
    if not np.all(np.isin(msg[:,1],[1,2,3,4,5,6,7])):
        raise ValueError('unknown LOBSTER event type')
    n=len(times)
    if n<2:raise ValueError('at least two rows are required')
    # Orderbook: ASK price, ASK volume, BID price, BID volume.
    asks=ob[:,0];bids=ob[:,2]
    valid=(asks>bids)&(bids>0)&(ob[:,1]>0)&(ob[:,3]>0)
    mid=(asks+bids)/2.
    # This is an observational trade vs quote study. Types 4 and 5 executed
    # passive orders, whose sign is the opposite of incoming aggressive order.
    eligible=np.isin(msg[:,1],[4,5] if include_hidden else [4]) & np.isin(msg[:,5],[-1,1])
    ids=np.where(eligible & (np.arange(n)>0) & (times+h<=times[-1]))[0]
    futures=np.searchsorted(times,times[ids]+h,side='right')-1
    mask=valid[ids-1]&valid[ids]&valid[futures]&(msg[ids,4]>0)&(msg[ids,3]>0)
    ids=ids[mask]; futures=futures[mask]
    side=-msg[ids,5]   # +1 market BUY, -1 market SELL
    marks=np.where(side<0,0,1).astype(int)
    ref=mid[ids-1]
    factor=side*10000./ref
    immediate=factor*(mid[ids]-ref)
    response=factor*(mid[futures]-ref)
    after=factor*(mid[futures]-mid[ids])
    halfspread=factor*(msg[ids,4]-ref)
    realized=factor*(msg[ids,4]-mid[futures])
    return TradeResponse(time=times[ids], mark=marks,
        event_type=msg[ids,1].astype(int),size=msg[ids,3],
        immediate_bps=immediate,signed_response_bps=response,
        posttrade_bps=after,effective_halfspread_bps=halfspread,
        realized_halfspread_bps=realized,horizon_seconds=h)


def block_bootstrap_response(trades:TradeResponse, *, block_seconds=30., reps=500, seed=2026):
    """Block-resample time buckets, not individual dependent executions.

    Report only descriptive within-session uncertainty. Multiple trading days,
    stationarity, benchmark alignment and nonoverlapping quote horizons would
    be needed for strong statistical conclusions.
    """
    if block_seconds<=0 or reps<20:raise ValueError('block_seconds>0 and reps>=20')
    rng=np.random.default_rng(seed)
    ret={}
    for mark,label in [(0,'market_sell'),(1,'market_buy'),(None,'all')]:
        pick=np.ones(len(trades.mark),bool) if mark is None else trades.mark==mark
        t=trades.time[pick]; y=trades.signed_response_bps[pick]
        if len(y)==0:
            ret[label]={'n':0,'mean_bps':None,'block_ci95':None,'n_blocks':0};continue
        groups=np.floor((t-t.min())/block_seconds).astype(int)
        blocks=np.unique(groups)
        # Block-level sums & counts preserve time-weighted event pooling.
        sums=np.array([y[groups==b].sum() for b in blocks])
        counts=np.array([np.count_nonzero(groups==b) for b in blocks])
        sel=rng.integers(len(blocks),size=(reps,len(blocks)))
        means=sums[sel].sum(axis=1)/counts[sel].sum(axis=1)
        ret[label]={'n':int(len(y)),'mean_bps':float(y.mean()),
            'block_ci95':([float(np.quantile(means,.025)),float(np.quantile(means,.975))] if len(blocks)>=2 else None),
            'n_blocks':int(len(blocks))}
    return ret


def response_by_size_bucket(trades:TradeResponse, *, n_buckets=4):
    """Descriptive conditional responses across within-sample trade-size bins.

    Quantiles are computed within each mark and do not remove endogeneity or
    identify a causal price-impact parameter. Empty/tied size bins are omitted.
    """
    if n_buckets<1:raise ValueError('n_buckets>=1')
    records=[]
    for mark in (0,1):
        selection=(trades.mark==mark)
        sizes=trades.size[selection];responses=trades.signed_response_bps[selection]
        if not len(sizes):continue
        thresholds=np.unique(np.quantile(sizes,np.linspace(0,1,n_buckets+1)))
        if len(thresholds)==1:
            return_records=[(float(thresholds[0]),float(thresholds[0]),np.ones(len(sizes),bool))]
        else:
            return_records=[]
            for i,(lo,hi) in enumerate(zip(thresholds[:-1],thresholds[1:])):
                mask=(sizes>=lo)&((sizes<=hi) if i==len(thresholds)-2 else (sizes<hi))
                return_records.append((float(lo),float(hi),mask))
        for lo,hi,mask in return_records:
            if not np.any(mask):continue
            records.append({'mark':mark,'n':int(mask.sum()),'size_min':lo,'size_max':hi,
                            'mean_response_bps':float(responses[mask].mean())})
    return records
