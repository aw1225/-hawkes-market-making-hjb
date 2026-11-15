"""Independently constructed fixed-width ITCH 5.0 fixtures; NOT exchange-data tests."""
from __future__ import annotations
import gzip
import struct
from pathlib import Path
import pytest
from hawkes_mm.nasdaq_itch50 import parse_session,frames,save_session


def hdr(typ,loc=5,time_ns=34200_000_000_000):
    return typ.encode()+struct.pack('>HH',loc,0)+time_ns.to_bytes(6,'big')

def r(sym='AAPL',loc=5):return hdr('R',loc,0)+sym.encode().ljust(8,b' ')+b' '*20

def a(ref=1,side='B',shares=200,price=100_0000,loc=5,typ='A'):
    return hdr(typ,loc)+struct.pack('>Q',ref)+side.encode()+struct.pack('>I',shares)+b'AAPL    '+struct.pack('>I',price)+(b'ABCD' if typ=='F' else b'')

def e(ref=1,t=34300_000_000_000,shares=10,match=11):
    return hdr('E',time_ns=t)+struct.pack('>QI Q',ref,shares,match)

def c(ref=1,t=34310_000_000_000,shares=20,match=12,flag='Y',price=101_0000):
    return e(ref,t,shares,match).replace(b'E',b'C',1)+flag.encode()+struct.pack('>I',price)

def p(t=34320_000_000_000,match=13):
    return hdr('P',time_ns=t)+struct.pack('>Q',0)+b'B'+struct.pack('>I',15)+b'AAPL    '+struct.pack('>I',100_0000)+struct.pack('>Q',match)

def broken(match=11,t=56000_000_000_000):return hdr('B',time_ns=t)+struct.pack('>Q',match)

def cancel(ref=1,shares=10):return hdr('X')+struct.pack('>QI',ref,shares)

def delete(ref=1):return hdr('D')+struct.pack('>Q',ref)

def replace(old=1,new=2,shares=100,price=990000):return hdr('U')+struct.pack('>QQII',old,new,shares,price)

def feed(tmp_path,messages):
    path=tmp_path/'12302019.NASDAQ_ITCH50.gz'
    with gzip.open(path,'wb') as f:
        for m in messages:f.write(struct.pack('>H',len(m))+m)
    return path


def test_signed_side_and_broken_trade(tmp_path):
    path=feed(tmp_path,[r(),a(),e(match=11),c(match=12),p(match=13),broken(11)])
    signed,hidden,report=parse_session(path)
    assert len(signed)==1 and signed[0]['mark']==0
    assert signed[0]['price']=='101.0000'
    assert signed[0]['aggressor_side']=='S'
    assert len(hidden)==1 and hidden[0]['mark']=='UNKNOWN'
    assert report['excluded_broken_signed']==1
    assert report['counts'].get('missing_order_ref',0)==0
    assert all(x.exists() for x in save_session(signed,hidden,report,tmp_path/'out'))


def test_reverse_signed_side_and_lifecycle(tmp_path):
    path=feed(tmp_path,[r(),a(3,side='S',shares=100),cancel(3,10),
         replace(3,4,90),e(ref=4,shares=80,match=21),delete(4)])
    signed,hidden,report=parse_session(path)
    assert len(signed)==1 and signed[0]['mark']==1 and signed[0]['resting_side']=='S'
    assert report['active_orders_end']==0


def test_other_stock_directory_and_messages_ignored(tmp_path):
    path=feed(tmp_path,[r('MSFT',4),a(4,loc=4),r(),a(5),e(5)])
    signed,_,qc=parse_session(path)
    assert len(signed)==1 and qc['stock_locate']==5


def test_nonprint_C_excluded(tmp_path):
    path=feed(tmp_path,[r(),a(),c(flag='N')])
    signed,_,qc=parse_session(path)
    assert signed==[] and qc['counts']['unprinted_C']==1


def test_bad_message_length_rejected(tmp_path):
    path=feed(tmp_path,[r(),a()[:-1]])
    with pytest.raises(ValueError,match='Incorrect A'):parse_session(path)


def test_truncated_frame_rejected(tmp_path):
    path=feed(tmp_path,[r(),a()]); data=gzip.decompress(path.read_bytes())[:-3]
    with gzip.open(path,'wb') as f:f.write(data)
    with pytest.raises(ValueError,match='Truncated'):list(frames(path,chunk_size=13))


def test_missing_order_reported(tmp_path):
    path=feed(tmp_path,[r(),e(99)])
    _,_,qc=parse_session(path)
    assert qc['counts']['missing_order_ref']==1


def test_early_session_excluded_but_state_retained(tmp_path):
    path=feed(tmp_path,[r(),a(),e(t=32000_000_000_000,match=1),e(t=34300_000_000_000,match=2)])
    signed,_,qc=parse_session(path)
    assert len(signed)==1 and signed[0]['match_id']==2


def test_missing_symbol_fails(tmp_path):
    path=feed(tmp_path,[r('MSFT'),a(1,loc=4)])
    with pytest.raises(ValueError,match='No Stock Directory'):parse_session(path)


def test_small_chunk_boundary(tmp_path):
    path=feed(tmp_path,[r(),a(),e()])
    out=list(frames(path,chunk_size=3))
    assert [chr(m[0]) for m in out]==['R','A','E']


def test_adapter_timestamp_collapse_and_qc(tmp_path):
    from hawkes_mm.itch_phase9b_adapter import from_extracted_csv
    # One duplicated same-sign timestamp and another later signed event.
    path=feed(tmp_path,[r(),a(1),a(2,'S'),e(1,match=11),e(1,match=12),
                        e(2,t=34400_000_000_000,match=13)])
    signed,hidden,qc=parse_session(path)
    csvpath,_,_=save_session(signed,hidden,qc,tmp_path/'out')
    session,report=from_extracted_csv(csvpath)
    assert session.marks.tolist()==[0,1]
    assert len(session.times)==2
    assert report['raw_signed_execution_rows']==3


def test_adapter_detects_tampered_csv(tmp_path):
    from hawkes_mm.itch_phase9b_adapter import from_extracted_csv
    path=feed(tmp_path,[r(),a(),e()])
    x,y,report=parse_session(path)
    csvpath,_,_=save_session(x,y,report,tmp_path/'out')
    with csvpath.open('a') as f:f.write('INVALID\n')
    with pytest.raises(ValueError,match='checksum'):from_extracted_csv(csvpath)


def test_adapter_rejects_mixed_sign_same_timestamp(tmp_path):
    from hawkes_mm.itch_phase9b_adapter import from_extracted_csv
    t=34300_000_000_000
    path=feed(tmp_path,[r(),a(1,'B'),a(2,'S'),e(1,t=t,match=11),
                        e(2,t=t,match=12),e(1,t=t+5_000_000_000,match=13)])
    x,y,report=parse_session(path)
    csvpath,_,_=save_session(x,y,report,tmp_path/'out')
    session,info=from_extracted_csv(csvpath)
    assert len(session.times)==1 and info['mixed_sign_timestamps_excluded']==1


def test_attributed_add_order_F(tmp_path):
    path=feed(tmp_path,[r(),a(7,'S',100,990000,typ='F'),e(7,shares=99,match=90)])
    signed,hidden,report=parse_session(path)
    assert len(signed)==1 and signed[0]['mark']==1
    assert report['counts']['type_F']==1


def test_partial_execution_reduces_remaining_and_oversize_rejected(tmp_path):
    path=feed(tmp_path,[r(),a(7,'B',shares=100),e(7,shares=75,match=5),e(7,shares=26,match=6)])
    with pytest.raises(ValueError,match='Invalid executed'):parse_session(path)


def test_truncated_header_rejected(tmp_path):
    path=feed(tmp_path,[b'Zabc'])
    with pytest.raises(ValueError,match='common header'):parse_session(path)


def test_duplicate_active_reference_rejected(tmp_path):
    path=feed(tmp_path,[r(),a(1),a(1)])
    with pytest.raises(ValueError,match='Duplicate'):parse_session(path)
