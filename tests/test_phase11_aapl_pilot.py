import importlib.util
from pathlib import Path
import csv
import numpy as np

# The experiment filename begins with a numeral, so use source-file loading.
p=Path(__file__).resolve().parents[1]/'experiments'/'11_nasdaq_single_day_holdout.py'
spec=importlib.util.spec_from_file_location('phase11_pilot',p)
mod=importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

def test_integer_collapse_mixed_sign(tmp_path):
    f=tmp_path/'examples.csv'
    with f.open('w',newline='') as out:
        w=csv.DictWriter(out,fieldnames=['timestamp_ns','mark']);w.writeheader()
        w.writerows([{'timestamp_ns':x,'mark':y} for x,y in [(34200000000000,0),(34200000000000,0),
                         (34200002000000,1),(34200002000000,0),(34200003000000,1)]])
    t,m,d=mod.integer_timestamp_collapse(f)
    assert d=={'source_execution_rows':5,'unique_timestamps':3,'mixed_timestamp_excluded':1}
    assert np.array_equal(m,[0,1])
    assert np.all(np.diff(t)>0)

def test_counting_training_and_test():
    t=np.array([34201.,48000.,48700.,49000.,57599.])
    m=np.array([0,1,0,1,0]);r=mod.metrics(t,m)
    assert r['train']==2 and r['test']==3 and r['total']==5
    assert r['same_mark_heldout_fraction']==0

def test_independent_collapse_preserves_both_different_timestamp_marks(tmp_path):
    f=tmp_path/'sample.csv'
    f.write_text('timestamp_ns,mark\n34200000000000,0\n34200000000001,1\n')
    t,m,d=mod.integer_timestamp_collapse(f)
    assert len(t)==2 and m.tolist()==[0,1]
    assert d['mixed_timestamp_excluded']==0
