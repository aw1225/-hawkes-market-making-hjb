"""Nasdaq TotalView-ITCH 5.0 *pilot* extractor for signed displayed-order executions.

Streaming, bounded RAM with respect to the full feed: only target-symbol order
references and target-symbol execution records are retained. NO ORDER BOOK is
reconstructed. This is not an exchange-validated parser and has not been run
against an original Nasdaq daily file in this release.

Crucial ITCH 5.0 asymmetry: since 2014, P-message side is always B and cannot
identify the resting side. P events are NOT assigned a buy/sell mark.
"""
from __future__ import annotations
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Iterator
import csv
import gzip
import hashlib
import json
import re
import struct

SESSION_START_NS = (9 * 3600 + 30 * 60) * 1_000_000_000
SESSION_END_NS = 16 * 3600 * 1_000_000_000
# ITCH 5.0 official specification. These are *payload* lengths, excluding 2-byte length prefix.
SIZES = {'R':39,'A':36,'F':40,'E':31,'C':36,'X':23,'D':19,'U':35,
         'P':44,'Q':40,'B':19,'H':25,'S':12}
CSV_FIELDS = ['date','symbol','timestamp_ns','time_s','mark','aggressor_side',
              'resting_side','message_type','shares','price','match_id']


def u(data: bytes | memoryview, i: int, n: int) -> int:
    return int.from_bytes(data[i:i+n], 'big')


def timestamp_ns(data: bytes | memoryview) -> int:
    return u(data,5,6)


def frames(path: str | Path, *, chunk_size: int=8*1024*1024) -> Iterator[memoryview]:
    """Parse length-prefixed gzip ITCH using bounded-size chunks, fail closed.

    The returned memoryview is valid until the generator advances. We decode the
    fields before reading the next message. Unknown message types may be skipped
    safely only because this file's 2-byte big-endian length prefix is present.
    """
    path = Path(path)
    opener = gzip.open if path.suffix.lower()=='.gz' else open
    with opener(path,'rb') as f:
        pending = b''
        while True:
            block = f.read(chunk_size)
            eof = not block
            buf = pending + block
            mv = memoryview(buf)
            pos = 0
            while len(mv)-pos >= 2:
                size = struct.unpack_from('>H',mv,pos)[0]
                if size < 1 or size > 65534:
                    raise ValueError(f'Invalid ITCH payload size {size}')
                end=pos+2+size
                if end>len(mv): break
                yield mv[pos+2:end]
                pos=end
            pending = bytes(mv[pos:])
            del mv
            if eof:
                if pending: raise ValueError(f'Truncated or unframed ITCH message ({len(pending)} trailing bytes)')
                return
            if len(pending)>65536: raise ValueError('Malformed oversized message')


def is_regular(t: int) -> bool:
    return SESSION_START_NS <= t < SESSION_END_NS


def get_date(path: str | Path) -> str:
    # e.g. 12302019.NASDAQ_ITCH50.gz. A date must be explicit to prevent mislabelling.
    m = re.search(r'(?<!\d)(\d\d)(\d\d)(20\d\d)\.', Path(path).name)
    if not m: raise ValueError('Expected date-encoded Nasdaq sample filename, e.g. 12302019.NASDAQ_ITCH50.gz')
    d = datetime.strptime(''.join(m.groups()), '%m%d%Y').date()
    return d.isoformat()


def parse_session(input_path: str | Path, symbol: str='AAPL') -> tuple[list[dict],list[dict],dict]:
    """Single-symbol displayed fills, unsigned hidden trades, provenance + QC.

    E/C sign is inferred from the side of the resting add order. E executes at
    displayed price, C at its explicit execution price. Cancel/replace and
    partial executions update remaining shares. Nonprintable C, cross Q and
    broken B matches are excluded from signed time-and-sales output.
    """
    symbol=symbol.upper().strip()
    if not re.fullmatch(r'[A-Z0-9.]{1,8}',symbol): raise ValueError('Invalid ticker')
    path=Path(input_path)
    date=get_date(path)
    target=None
    orders={} # ref -> (resting_side, remaining_shares, displayed_price_fixed4)
    signed=[]; hidden=[]; breaks=set()
    counts=Counter()
    warnings=[]
    previous_t=-1
    halt_status=[]
    for msg in frames(path):
        typ=chr(msg[0]); counts['all_messages']+=1
        if len(msg)<11: raise ValueError('Truncated ITCH message common header')
        if typ in SIZES and len(msg)!=SIZES[typ]:
            raise ValueError(f'Incorrect {typ} payload length {len(msg)}, expected {SIZES[typ]}')
        loc=u(msg,1,2)
        t=timestamp_ns(msg)
        if t < previous_t: counts['nonmonotone_timestamps']+=1
        previous_t=t
        if typ=='R':
            stock=bytes(msg[11:19]).decode('ascii').strip()
            if stock==symbol:
                if target is not None and target!=loc: raise ValueError('Target symbol mapped to two locate codes')
                target=loc; counts['target_directory']+=1
            continue
        if target is None or loc!=target: continue
        counts['target_messages']+=1
        counts[f'type_{typ}']+=1
        if typ in ('A','F'):
            ref=u(msg,11,8);side=chr(msg[19]);qty=u(msg,20,4); price=u(msg,32,4)
            stock=bytes(msg[24:32]).decode('ascii').strip()
            if stock!=symbol: raise ValueError('Stock directory / add-order symbol mismatch')
            if side not in ('B','S') or qty<=0 or price<=0: raise ValueError('Invalid add order')
            if ref in orders: raise ValueError('Duplicate active order reference')
            orders[ref]=(side,qty,price)
        elif typ=='U':
            old=u(msg,11,8);new=u(msg,19,8);qty=u(msg,27,4);price=u(msg,31,4)
            if old not in orders: counts['missing_replace_ref']+=1;continue
            if new in orders and new!=old: raise ValueError('Duplicate replacement reference')
            side=orders.pop(old)[0]
            if qty<=0 or price<=0:raise ValueError('Invalid replace fields')
            orders[new]=(side,qty,price)
        elif typ in ('E','C','X','D'):
            ref=u(msg,11,8)
            if ref not in orders:
                counts['missing_order_ref']+=1;continue
            side,qty,price=orders[ref]
            if typ=='D':
                orders.pop(ref)
                continue
            take=u(msg,19,4)
            if take<=0 or take>qty: raise ValueError(f'Invalid executed/cancelled size {take} for active {qty}')
            if take==qty: orders.pop(ref)
            else: orders[ref]=(side,qty-take,price)
            if typ=='X':continue
            if typ=='C':
                flag=chr(msg[31]);price=u(msg,32,4)
                if flag not in ('Y','N'):raise ValueError('Invalid C printable flag')
                if flag=='N':counts['unprinted_C']+=1;continue
            if is_regular(t):
                # B resting buy -> sell aggressor -> mark 0; S -> buy -> 1.
                signed.append({'date':date,'symbol':symbol,'timestamp_ns':t,
                    'time_s':format(t/1e9,'.9f'),'mark':0 if side=='B' else 1,
                    'aggressor_side':'S' if side=='B' else 'B','resting_side':side,
                    'message_type':typ,'shares':take,'price':format(price/10000,'.4f'),
                    'match_id':u(msg,23,8)})
        elif typ=='P':
            # Crucial: ITCH v5 from July 2014 uses B in side field regardless of actual side.
            stock=bytes(msg[24:32]).decode('ascii').strip()
            if stock !=symbol:raise ValueError('Target P symbol mismatch')
            if is_regular(t):
                hidden.append({'date':date,'symbol':symbol,'timestamp_ns':t,
                    'time_s':format(t/1e9,'.9f'),'mark':'UNKNOWN',
                    'aggressor_side':'UNKNOWN','resting_side':'UNKNOWN',
                    'message_type':'P','shares':u(msg,20,4),
                    'price':format(u(msg,32,4)/10000,'.4f'),'match_id':u(msg,36,8)})
        elif typ=='B':
            breaks.add(u(msg,11,8))
        elif typ=='Q':
            counts['cross_excluded']+=1
        elif typ=='H':
            halt_status.append({'timestamp_ns':t,'state':chr(msg[19])})
        else:
            # Other target-symbol administrative messages are intentionally ignored.
            counts['other_target_types']+=1
    if target is None:
        raise ValueError(f'No Stock Directory R record for {symbol}; check input completeness/version')
    initial_signed=len(signed);initial_hidden=len(hidden)
    signed=[e for e in signed if e['match_id'] not in breaks]
    hidden=[e for e in hidden if e['match_id'] not in breaks]
    if counts['missing_order_ref'] or counts['missing_replace_ref']:
        warnings.append('MISSING ORDER REFERENCES: may indicate feed data loss/unsupported initialisation; reject scientific use until explained')
    if counts['nonmonotone_timestamps']:
        warnings.append('NONMONOTONE timestamps observed; inspect exact exchange sequence')
    if halt_status:
        warnings.append('Stock trading-action H records present: inspect halts and exclude affected windows when necessary')
    if not signed: warnings.append('NO SIGNED EXECUTIONS in regular session')
    warnings.append('P hidden trades have UNKNOWN aggressor side by ITCH 5.0 design; excluded from marked Hawkes events')
    warnings.append('This is NASDAQ venue only; do not compare directly with vendor LOBSTER event coverage or parent orders')
    report={'symbol':symbol,'date':date,'source_file':path.name,
        'source_bytes':path.stat().st_size,'stock_locate':target,
        'counts':dict(counts),'signed_regular_prints':len(signed),
        'hidden_unsigned_regular_prints':len(hidden),
        'excluded_broken_signed':initial_signed-len(signed),
        'excluded_broken_hidden':initial_hidden-len(hidden),
        'broken_match_ids':len(breaks),'active_orders_end':len(orders),
        'halt_records':halt_status,'warnings':warnings,
        'source_sha256':sha256_file(path)}
    return signed,hidden,report


def sha256_file(path: str | Path) -> str:
    digest=hashlib.sha256()
    with open(path,'rb') as f:
        for data in iter(lambda:f.read(8*1024*1024),b''):digest.update(data)
    return digest.hexdigest()


def save_session(signed: list[dict],hidden: list[dict],report: dict, output_dir: str|Path) -> tuple[Path,Path,Path]:
    out=Path(output_dir);out.mkdir(parents=True,exist_ok=True)
    stem=f"{report['symbol']}_{report['date']}"
    a,b,c=out/(stem+'_displayed_signed.csv'),out/(stem+'_hidden_unsigned.csv'),out/(stem+'_qc.json')
    for path,rows in ((a,signed),(b,hidden)):
        with path.open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=CSV_FIELDS);writer.writeheader();writer.writerows(rows)
    report=dict(report)
    report['displayed_csv_sha256']=sha256_file(a)
    report['hidden_csv_sha256']=sha256_file(b)
    c.write_text(json.dumps(report,indent=2)+'\n')
    return a,b,c
