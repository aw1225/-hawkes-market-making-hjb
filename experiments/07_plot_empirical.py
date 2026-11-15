"""Derived-aggregate-only plots for Phase 7. Does not read or publish raw LOBSTER data."""
import json, argparse
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def run(input_json, output_dir):
    source=json.loads(Path(input_json).read_text())
    out=Path(output_dir);out.mkdir(parents=True,exist_ok=True)
    colors=plt.rcParams['axes.prop_cycle'].by_key()['color']
    for horizon in (1.,5.,30.):
        fig,ax=plt.subplots(figsize=(9,5.3))
        xs=np.arange(3)
        for j,typ in enumerate(('event_level','timestamp_collapsed')):
            mu=[];lo=[];hi=[]
            for obj in source['tickers']:
                h=next(x for x in obj['horizons'] if x['seconds']==horizon)
                rec=h[typ][0]
                mu.append(rec['mean_signed_response_bps'])
                lo.append(rec['block_ci95_descriptive'][0])
                hi.append(rec['block_ci95_descriptive'][1])
            mu=np.array(mu);lo=np.array(lo);hi=np.array(hi)
            off=(-.14 if j==0 else .14)
            ax.errorbar(xs+off,mu,yerr=np.vstack([mu-lo,hi-mu]),fmt='o',capsize=4,
                color=colors[j],markersize=7,label='Execution rows' if j==0 else 'Unique timestamps')
        ax.set_xticks(xs,['AAPL','MSFT','AMZN'])
        ax.set_ylabel('Mean signed midquote response (bps)')
        ax.set_title(f'LOBSTER 2012-06-21: {int(horizon)}-second trade-associated response')
        ax.axhline(0,linestyle='--',linewidth=.8,color='grey')
        ax.grid(axis='y',alpha=.2)
        ax.legend()
        fig.text(.11,.02,'Error bars: 60-s time-block bootstrap; descriptive within one trading day, not population CIs',fontsize=8)
        fig.tight_layout(rect=[0,.045,1,1])
        fig.savefig(out/f'phase7_signed_response_{int(horizon)}s.png',dpi=180)
        plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,5.3))
    xs=np.arange(3); w=.22
    groups=['event_level','timestamp_collapsed']
    for idx,horizon in enumerate((1.,5.,30.)):
        vals=[]
        for obj in source['tickers']:
            h=next(x for x in obj['horizons'] if x['seconds']==horizon)
            vals.append(h['event_level'][0]['mean_signed_response_bps'])
        ax.bar(xs+(idx-1)*w,vals,w,label=f'{int(horizon)} sec',color=colors[idx])
    ax.set_xticks(xs,['AAPL','MSFT','AMZN'])
    ax.set_ylabel('Signed response, execution-row weighted (bps)')
    ax.set_title('Horizon dependence: signed observational response')
    ax.grid(axis='y',alpha=.2)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out/'phase7_horizon_comparison.png',dpi=180)
    plt.close(fig)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--input-json',default='results/phase7/phase7_empirical_observations.json')
    ap.add_argument('--output-dir',default='results/phase7')
    a=ap.parse_args();run(a.input_json,a.output_dir)
