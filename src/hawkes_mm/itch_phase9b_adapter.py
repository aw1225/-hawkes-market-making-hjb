"""Conservative bridge from marked Nasdaq ITCH E/C outputs into Phase 9B.

NOT a replacement for the LOBSTER observation scheme. The numerical protocol
can be reused, but cross-vendor scores/parameters are scientifically distinct.
Only exact stock/date matches, verified output hashes, and QC-clean sessions are
admitted. Timestamps are integer nanoseconds until conversion to seconds.
"""
from __future__ import annotations
from collections import defaultdict
import csv
import json
from pathlib import Path
import numpy as np
from .nasdaq_itch50 import sha256_file, SESSION_START_NS
from .empirical_phase8 import coarsen_by_time_mark
from .empirical_phase9b import Session,PRIMARY_COARSENING_S


def check_trading_actions(qc_report: dict) -> None:
    """Admit ONLY a documented pre-session 'T' trading-status spin.

    ITCH H is a *message type*, not necessarily a trading halt. We allow T
    before 09:30 and conservatively reject any other action, including an
    intraday T whose previous halted/paused state is not independently reviewed.
    This does not independently validate the raw feed.
    """
    for action in qc_report.get('halt_records', []):
        if (not isinstance(action, dict)
            or action.get('state') != 'T'
            or type(action.get('timestamp_ns')) is not int
            or not 0 <= action['timestamp_ns'] < SESSION_START_NS):
            raise ValueError('Trading-action H state requires independent session review')


def from_extracted_csv(path, *, aggregate_s=PRIMARY_COARSENING_S) -> tuple[Session, dict]:
    path=Path(path)
    if not path.name.endswith('_displayed_signed.csv'):
        raise ValueError('Expected *_displayed_signed.csv from the Nasdaq extractor')
    qc=path.with_name(path.name.replace('_displayed_signed.csv','_qc.json'))
    if not qc.exists():raise ValueError('Missing paired QC JSON')
    report=json.loads(qc.read_text())
    if report.get('displayed_csv_sha256')!=sha256_file(path):
        raise ValueError('Extracted CSV / QC checksum disagreement')
    invalid=('missing_order_ref','missing_replace_ref','nonmonotone_timestamps')
    if any(report.get('counts',{}).get(k,0)>0 for k in invalid):
        raise ValueError('Feed QC indicates unresolved missing references or time-order errors')
    check_trading_actions(report)
    if aggregate_s!=PRIMARY_COARSENING_S:
        raise ValueError('Current primary Phase 9B protocol freezes 500 ms aggregation')
    rows=[]
    with path.open(newline='') as f:
        for row in csv.DictReader(f):
            if row['date']!=report['date'] or row['symbol']!=report['symbol']:
                raise ValueError('CSV date or symbol disagrees with QC')
            if row['message_type'] not in ('E','C') or row['mark'] not in ('0','1'):
                raise ValueError('Malformed or unsigned event in signed CSV')
            rows.append((int(row['timestamp_ns']),int(row['mark'])))
    if not rows:raise ValueError('No signed executions')
    if any(rows[i][0]>rows[i+1][0] for i in range(len(rows)-1)):
        raise ValueError('Execution timestamps out of order')
    # Match Phase 8: exclude mixed-sign simultaneous records; keep first of same-sign group.
    by=defaultdict(set)
    for t,m in rows:by[t].add(m)
    timestamps=sorted(by)
    ok=[t for t in timestamps if len(by[t])==1]
    dropped=len(timestamps)-len(ok)
    t=np.array(ok,dtype=np.float64)/1e9
    mark=np.array([next(iter(by[x])) for x in ok],int)
    if len(t)==0:raise ValueError('All timestamps ambiguous')
    t,mark=coarsen_by_time_mark(t,mark,aggregate_s)
    session=Session(report['symbol'],report['date'],t,mark,report['source_sha256'])
    details={'date':report['date'],'symbol':report['symbol'],
             'raw_signed_execution_rows':len(rows),
             'mixed_sign_timestamps_excluded':dropped,
             'primary_500ms_events':len(session.times),
             'interpretation':'Nasdaq displayed E/C only; hidden P excluded as unsigned, cross Q excluded',
             'source_sha256':report['source_sha256']}
    return session, details
