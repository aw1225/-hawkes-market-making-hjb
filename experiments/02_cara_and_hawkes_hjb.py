"""Phase-2 native-CARA reference and nonlocal Hawkes-HJB validation experiments."""
from pathlib import Path
import sys,json,time,csv
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from hawkes_mm.process import HawkesParameters
from hawkes_mm.cara import CARAParameters,glft_reference,nonlinear_hjb,nonlinear_euler,glft_quotes
from hawkes_mm.hawkes_hjb import HJBConfig,HawkesHJB
from hawkes_mm.benchmarks import poisson_hjb_reference,risk_neutral_reference
from hawkes_mm.simulation import simulate_ogata
from hawkes_mm.evaluation import poisson_value_history,simulate_policy_rewards

OUT=ROOT/'results';OUT.mkdir(exist_ok=True)
def run():
    p=CARAParameters(Q=3,A=.75,k=1.5,gamma=.25,sigma=.38)
    T=1.2
    exact=glft_reference(p,T)
    nonlinear=nonlinear_hjb(p,T)
    rows=[]
    for n in (8,16,32,64,128,256):
        sol=nonlinear_euler(p,T,n)
        rows.append({'nsteps':n,'dt':T/n,'max_error':float(np.max(abs(sol-exact)))})
    b,a=glft_quotes(p,T)
    proc=HawkesParameters(np.array([.64,.51]),np.array([[.31,.09],[.07,.26]]),1.35)
    kw=dict(process=proc,T=1.,Q=3,k=(2.,2.1),ell=.1,risk=.045,steps=80)
    gr=[]
    for nx in [9,15,23,31]:
        for boundary in ['lower','upper']:
            c=HJBConfig(nx=nx,ny=nx,caps=(3.1,3.1),boundary=boundary,**kw)
            h=HawkesHJB(c)
            st=time.perf_counter();V=h.solve();elapsed=time.perf_counter()-st
            gr.append({'nodes':nx,'boundary':boundary,'value':h.value_at_initial(V),
                'runtime_s':elapsed,'overflow_grid_points':h.overflow_count,
                'dt':c.T/c.steps})
    tim=[]
    for n in [20,40,80,160,320]:
        c=HJBConfig(nx=23,ny=23,caps=(3.1,3.1),boundary='lower',steps=n,**{k:v for k,v in kw.items() if k!='steps'})
        h=HawkesHJB(c);V=h.solve()
        tim.append({'steps':n,'dt':c.T/n,'value':h.value_at_initial(V)})
    domains=[]
    for cap,n in [(2.1,13),(2.7,19),(3.1,23),(4.1,31),(5.1,39)]:
        for boundary in ['lower','upper']:
            c=HJBConfig(nx=n,ny=n,caps=(cap,cap),boundary=boundary,**kw)
            h=HawkesHJB(c);V=h.solve()
            domains.append({'cap':cap,'nodes':n,'boundary':boundary,'value':h.value_at_initial(V),'overflow_cells':h.overflow_count})
    c=HJBConfig(nx=23,ny=23,caps=(3.1,3.1),boundary='lower',**kw)
    h=HawkesHJB(c)
    V,history=h.solve(record=True)
    bq,aq=h.quote_surfaces(history,40)
    # Exogenous-order-flow interpretation of the policy at a mid-horizon state.
    fig,ax=plt.subplots(figsize=(8,4.4))
    ax.plot(p.q,exact,'o-',label='GLFT matrix-exponential')
    ax.plot(p.q,nonlinear,'--',label='Independent nonlinear CARA HJB')
    ax.set(xlabel='Inventory q',ylabel='Certainty equivalent h(t,q)',title='Native exponential-utility benchmark (T=1.2)')
    ax.legend();fig.tight_layout();fig.savefig(OUT/'phase2_cara_reference.png',dpi=170);plt.close(fig)
    fig,ax=plt.subplots(figsize=(7.8,4.7))
    ax.loglog([r['dt'] for r in rows],[r['max_error'] for r in rows],'o-',label='Explicit CARA-HJB Euler error')
    ax.set(xlabel='Time step',ylabel='Max abs error',title='First-order convergence to exact GLFT benchmark')
    ax.grid(alpha=.2);ax.legend();fig.tight_layout();fig.savefig(OUT/'phase2_cara_convergence.png',dpi=170);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4.8))
    for boundary,style in [('lower','o-'),('upper','s--')]:
        r=[rr for rr in gr if rr['boundary']==boundary]
        ax.plot([rr['nodes'] for rr in r],[rr['value'] for rr in r],style,label=boundary+' overflow continuation')
    ax.set(xlabel='Nodes per intensity axis',ylabel='Computed value at q=0, lambda=mu',title='Hawkes-HJB grid refinement (fixed domain)')
    ax.grid(alpha=.2);ax.legend();fig.tight_layout();fig.savefig(OUT/'phase2_hawkes_grid_refinement.png',dpi=170);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4.8))
    for boundary,style in [('lower','o-'),('upper','s--')]:
        r=[rr for rr in domains if rr['boundary']==boundary]
        ax.plot([rr['cap'] for rr in r],[rr['value'] for rr in r],style,label=boundary+' overflow continuation')
    ax.set(xlabel='Upper cap on both intensities',ylabel='Computed value at q=0, lambda=mu',title='Domain-tail sensitivity (nearly fixed mesh spacing)')
    ax.grid(alpha=.2);ax.legend();fig.tight_layout();fig.savefig(OUT/'phase2_hawkes_domain_sensitivity.png',dpi=170);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,4.3))
    idx=3+1 # inventory +1
    im0=axes[0].imshow(bq[idx],origin='lower',extent=[h.y[0],h.y[-1],h.x[0],h.x[-1]],aspect='auto')
    axes[0].set(title='Bid quote distance at q=+1',xlabel='Buy-order intensity',ylabel='Sell-order intensity');fig.colorbar(im0,ax=axes[0])
    im1=axes[1].imshow(aq[idx],origin='lower',extent=[h.y[0],h.y[-1],h.x[0],h.x[-1]],aspect='auto')
    axes[1].set(title='Ask quote distance at q=+1',xlabel='Buy-order intensity',ylabel='Sell-order intensity');fig.colorbar(im1,ax=axes[1])
    fig.suptitle('Hawkes-aware quote surfaces (time-to-maturity ~0.5)');fig.tight_layout();fig.savefig(OUT/'phase2_quote_surfaces.png',dpi=170);plt.close(fig)
    # Independent event-driven quote policy evaluation on exogenous Hawkes paths.
    # Common market events and common fill uniforms create paired observations.
    paths=[simulate_ogata(proc,kw["T"],seed=5000+i) for i in range(8000)]
    paired=simulate_policy_rewards(h,history,poisson_value_history(h),paths,seed=20261113)
    H=np.array([z["hawkes_reward"] for z in paired])
    P=np.array([z["poisson_reward"] for z in paired])
    D=H-P
    mc={"paths":len(paths),"hawkes_mean":float(H.mean()),"hawkes_se":float(H.std(ddof=1)/np.sqrt(len(H))),
        "poisson_mean":float(P.mean()),"poisson_se":float(P.std(ddof=1)/np.sqrt(len(P))),
        "paired_mean_difference":float(D.mean()),"paired_se":float(D.std(ddof=1)/np.sqrt(len(D))),
        "paired_95_ci":[float(D.mean()-1.96*D.std(ddof=1)/np.sqrt(len(D))),float(D.mean()+1.96*D.std(ddof=1)/np.sqrt(len(D)))],
        "market_orders_outside_grid":int(sum(z["post_event_overflow_count"] for z in paired)),
        "hjb_predicted_value":h.value_at_initial(V)}
    fig,axes=plt.subplots(1,2,figsize=(10.4,4.1))
    dsmall=D[(D!=0)&(np.abs(D)<=0.02)]
    axes[0].hist(dsmall,bins=48,alpha=.85,edgecolor='white')
    axes[0].axvline(0,linestyle='--',color='gray',linewidth=1)
    axes[0].set(xlabel='Reward difference (nonzero paths, |D| <= 0.02)',ylabel='Paths',
                title='Fine-scale differences')
    buckets=[int(np.count_nonzero(D==0)),int(np.count_nonzero((D!=0)&(abs(D)<=0.02))),int(np.count_nonzero(abs(D)>.02))]
    axes[1].bar(['Exactly 0','0<|D|<=.02','|D|>.02'],buckets,alpha=.8)
    axes[1].set(ylabel='Paths',title='Frequency of changes',ylim=(0,max(buckets)*1.2))
    for i,v in enumerate(buckets):axes[1].text(i,v+max(buckets)*.02,str(v),ha='center')
    fig.suptitle('Paired policy evaluation: 8,000 synthetic Hawkes paths')
    fig.tight_layout();fig.savefig(OUT/"phase2_policy_paired_difference.png",dpi=170);plt.close(fig)
    result={'native_cara':{'parameters':vars(p),'h_exact':exact.tolist(),'max_nonlinear_error':float(max(abs(nonlinear-exact))),
                           'bid_offsets':[None if np.isnan(x) else float(x) for x in b], 'ask_offsets':[None if np.isnan(x) else float(x) for x in a],'euler':rows},
            'hawkes':{'parameters':{'mu':proc.mu.tolist(),'A':proc.A.tolist(),'beta':proc.beta,'T':kw['T'], 'Q':kw['Q'], 'k':list(kw['k']), 'ell':kw['ell'], 'risk':kw['risk']},
                      'grid_refinement':gr,'time_refinement':tim,'domain_sensitivity':domains,
                      'value_at_initial':h.value_at_initial(V),'tail_overflow_grid_points':h.overflow_count,'policy_monte_carlo':mc},
            'notes':['Native CARA quotes can be negative; no quote-distance clipping.','Hawkes expected-wealth model is NOT CARA.',
                     'Finite-domain overflow continuation policies are different discretisations, not verified continuous price bounds.',
                     'All results synthetic and no backtest profitability claim.']}
    (OUT/'phase2_benchmarks.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    with (OUT/'phase2_refinement.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['nodes','boundary','value','runtime_s','overflow_grid_points','dt']);writer.writeheader();writer.writerows(gr)
    print('CARA nonlinear max residual:',result['native_cara']['max_nonlinear_error'])
    print('Hawkes grid:',gr)
    print('Hawkes time:',tim)
    print('Hawkes domain:',domains)
    print('Policy MC:',mc)
    return result

if __name__=='__main__':run()
