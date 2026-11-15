"""Independent sensitivity checks for Phase 4 truncation/time-step approximations."""
import os,json,csv
from pathlib import Path
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
from hawkes_mm.process import HawkesParameters
from hawkes_mm.hawkes_hjb import HJBConfig,HawkesHJB

out=Path(__file__).resolve().parents[1]/'results'
p=HawkesParameters([1.05,.90],[[.48,.13],[.10,.42]],1.30)
T=1.4; k=(2.1,2.2); ell=.09;risk=.038;j=(-.34,.30)
rows=[]
for cap,n in [(5.5,25),(8.,25),(10.,25),(8.,37)]:
    for steps in [100,150,240]:
        for bound in ['lower','upper']:
            c=HJBConfig(p,T,2,k,ell,risk,n,n,(cap,cap),steps,bound,j)
            h=HawkesHJB(c)
            v=h.value_at_initial(h.solve(),p.mu)
            rows.append({'cap':cap,'n':n,'steps':steps,'boundary':bound,'value':v,
                         'static_overflow_stencil_cells':h.overflow_count})
with (out/'phase4_numerical_sensitivity.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
print('rows',len(rows))
for cap,n in [(5.5,25),(8.,25),(10.,25),(8.,37)]:
    rs=[r for r in rows if r['cap']==cap and r['n']==n and r['steps']==240]
    print('cap,n=',cap,n,'steps240 lower,upper',[(r['boundary'],round(r['value'],8)) for r in rs])
print('time refinements for n=25 cap=8 lower',[(r['steps'],r['value']) for r in rows if r['cap']==8 and r['n']==25 and r['boundary']=='lower'])
