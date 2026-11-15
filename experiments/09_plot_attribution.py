"""Plot Phase 9A observational diagnostics from aggregate, provenance-safe CSV only."""
import argparse
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def run(outdir):
    o=Path(outdir)
    d=pd.read_csv(o/'phase9_score_attribution.csv')
    a=pd.read_csv(o/'phase9_adaptive_rate_baselines.csv')
    labels=['Exact timestamp','50 ms','500 ms']
    stocks=['AAPL','MSFT','AMZN']
    fig,axs=plt.subplots(1,3,figsize=(13,4.3),sharey=True)
    for col,scale in enumerate((0.,.05,.5)):
        ax=axs[col]
        rows=d[np.isclose(d.aggregation_s,scale)].set_index('symbol').loc[stocks]
        y=rows.gain_timing_per_event.values
        z=rows.gain_mark_per_event.values
        ax.bar(stocks,y,label='Event timing' if col==0 else None)
        ax.bar(stocks,z,bottom=y,label='Buy/sell mark' if col==0 else None)
        ax.set_title(labels[col]);ax.axhline(0,color='0.5',lw=.8)
        ax.grid(axis='y',alpha=.18)
        for x,n in enumerate((y+z)):
            ax.text(x,n+.042,f'{n:.3f}',ha='center',fontsize=9)
    axs[0].set_ylabel('Hawkes minus constant Poisson\nlog-likelihood gain per held-out event')
    fig.legend(loc='lower center',ncol=2,bbox_to_anchor=(.5,-.045))
    fig.suptitle('Attribution: most Hawkes predictive gain is in event timing',fontsize=13)
    fig.tight_layout(rect=[0,.035,1,.94])
    fig.savefig(o/'phase9_timing_vs_mark_attribution.png',dpi=190,bbox_inches='tight');plt.close(fig)

    fig,axs=plt.subplots(1,3,figsize=(13,4.3),sharey=True)
    for col,symbol in enumerate(stocks):
        ax=axs[col]
        for W,step,lab in [(300,60,'5-min history, 1-min updates'),(1800,60,'30-min history, 1-min updates'),(3600,300,'60-min history, 5-min updates')]:
            rr=a[(a.symbol==symbol)&(np.isclose(a.window_s,W))&(np.isclose(a.rate_update_s,step))].sort_values('aggregation_s')
            ax.plot([0,1,2],rr.Hawkes_minus_adaptive_per_event.values,marker='o',lw=1.8,label=lab if col==0 else None)
        ax.set_xticks([0,1,2],labels,rotation=15)
        ax.set_title(symbol)
        ax.axhline(0,color='black',lw=1,ls='--')
        ax.grid(axis='y',alpha=.18)
    axs[0].set_ylabel('Hawkes minus causal adaptive-rate baseline\nlog-score per held-out event')
    fig.legend(loc='lower center',ncol=2,bbox_to_anchor=(.5,-.08),fontsize=9)
    fig.suptitle('Does Hawkes beat a causal rate-adaptation baseline?',fontsize=13)
    fig.tight_layout(rect=[0,.045,1,.94]);fig.savefig(o/'phase9_adaptive_baseline_comparison.png',dpi=190,bbox_inches='tight');plt.close(fig)

    fig,ax=plt.subplots(figsize=(9.2,4.5))
    x=np.arange(3);width=.25
    r=d[np.isclose(d.aggregation_s,.5)].set_index('symbol').loc[stocks]
    ax.bar(x-width,r.heldout_events.values,width,label='Observed')
    # use phase9 results for expected Hawkes and Poisson from the rederived scored series
    import json
    data=json.loads((o/'phase9_score_attribution.json').read_text())
    points={(q['symbol'],q['aggregation_s']):q['blocks']['600'] for q in data['comparison']}
    ax.bar(x,[points[(s,.5)]['hawkes_expected_events'] for s in stocks],width,label='Hawkes compensator')
    ax.bar(x+width,[points[(s,.5)]['poisson_expected_events'] for s in stocks],width,label='Constant Poisson compensator')
    ax.set_xticks(x,stocks);ax.set_ylabel('Afternoon event count / integrated intensity')
    ax.set_title('Even the better-fitting models underpredict event counts at 500 ms')
    ax.legend();ax.grid(axis='y',alpha=.18);fig.tight_layout()
    fig.savefig(o/'phase9_count_calibration.png',dpi=190,bbox_inches='tight');plt.close(fig)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--outdir',default='results/phase9');args=ap.parse_args()
    run(args.outdir)
