import json
from importlib.util import spec_from_file_location, module_from_spec
from pathlib import Path
from test_microstructure import sample
from hawkes_mm.microstructure import response_by_size_bucket,load_lobster_trade_responses


def test_size_buckets_and_runner(tmp_path):
    a,b=sample(tmp_path)
    obj=load_lobster_trade_responses(a,b,horizon_seconds=.5)
    out=response_by_size_bucket(obj,n_buckets=3)
    assert len(out)==2
    assert {x['mark'] for x in out}=={0,1}
    experiment=Path(__file__).resolve().parents[1]/'experiments'/'05_lobster_observational.py'
    spec=spec_from_file_location('lobster_observational',str(experiment))
    module=module_from_spec(spec)
    spec.loader.exec_module(module)
    target=tmp_path/'record.json'
    results=module.main(['--message',str(a),'--orderbook',str(b),'--output',str(target),
                        '--horizons','.5','--bootstrap-reps','30'])
    assert results['horizons'][0]['n_events']==2
    assert json.loads(target.read_text())['empirical'] is True
