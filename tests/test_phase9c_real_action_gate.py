"""Phase 9C audit patch: safe handling of Nasdaq H/T preopening records."""
import pytest
from hawkes_mm.itch_phase9b_adapter import check_trading_actions
from hawkes_mm.nasdaq_itch50 import SESSION_START_NS


def test_premarket_trading_T_is_not_a_halt():
    check_trading_actions({'halt_records':[{'timestamp_ns':11354653737350,'state':'T'}]})


@pytest.mark.parametrize('state,timestamp_ns',[
    ('H', 11354653737350), ('P', 11354653737350),
    ('Q', 11354653737350), ('T', SESSION_START_NS),
    ('T', SESSION_START_NS + 12_000_000_000),
    ('T', -10), ('Z', SESSION_START_NS-1), ('T', None),
])
def test_gate_rejects_unsafe_or_unreviewed_actions(state,timestamp_ns):
    with pytest.raises(ValueError,match='requires independent session review'):
        check_trading_actions({'halt_records':[{'timestamp_ns':timestamp_ns,'state':state}]})


def test_gate_rejects_missing_fields():
    for x in [{'state':'T'}, {'timestamp_ns':11354653737350}, 'T']:
        with pytest.raises(ValueError,match='requires independent session review'):
            check_trading_actions({'halt_records':[x]})
