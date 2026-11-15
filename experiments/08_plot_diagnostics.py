"""Phase 8 report figures from derived aggregate JSON (no LOBSTER raw data)."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def run(outdir):
    outdir=Path(outdir)
    d=json.loads((outdir/'phase8_event_aggregation_sensitivity.json').read_text())
    fig,ax=plt.subplots(figsize=(7.4,4.2))
    for symbol in ['AAPL','MSFT','AMZN']:
        a=sorted([r for r in d if r['symbol']==symbol],key=lambda r:r['coarsening_seconds'])
        ax.plot([r['coarsening_seconds'] for r in a],
                [r['difference_per_heldout_event'] for r in a],marker='o',label=symbol)
    ax.set(xlabel='Within-mark time-bin coarsening (seconds)',
           ylabel='Hawkes minus Poisson holdout log likelihood per event',
           title='Sensitivity to the definition of one observed execution event')
    ax.grid(alpha=.2);ax.legend()
    fig.tight_layout();fig.savefig(outdir/'phase8_event_definition_sensitivity.png',dpi=200)
    plt.close(fig)

    fig,ax=plt.subplots(figsize=(7.4,4.2))
    for symbol in ['AAPL','MSFT','AMZN']:
        a=sorted([r for r in d if r['symbol']==symbol],key=lambda r:r['coarsening_seconds'])
        x=np.arange(len(a));
        ax.plot(x,[r['Poisson_KS_D'] for r in a],marker='x',linestyle='--',label=f'{symbol} Poisson')
        ax.plot(x,[r['Hawkes_KS_D'] for r in a],marker='o',label=f'{symbol} Hawkes')
    ax.set_xticks(range(3),['Timestamp','50 ms','500 ms'])
    ax.set(xlabel='Observed event definition',ylabel='Time-rescaled uniform KS distance (descriptive)',
           title='Predictive improvement is not a goodness-of-fit certificate')
    ax.grid(alpha=.2);ax.legend(ncol=2,fontsize=8)
    fig.tight_layout();fig.savefig(outdir/'phase8_residual_adequacy.png',dpi=200)
    plt.close(fig)

if __name__=='__main__':run('results/phase8')
