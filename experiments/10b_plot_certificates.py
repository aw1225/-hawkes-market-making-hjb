"""Phase 10B static diagnostics, using stored CSV only (no model refitting)."""
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

O=Path('results/phase10b')

def main():
    tail=pd.read_csv(O/'continuous_exit_envelope.csv')
    fig,ax=plt.subplots(figsize=(9,5.2))
    ax.semilogy(tail.cap,tail.truncation_regret_upper,'o-',label='Continuous stop-after-exit value-loss upper bound')
    ax.semilogy(tail.cap,tail.exit_probability_upper,'s--',label='First-exit probability upper bound')
    ax.set(xlabel='Upper cap on each Hawkes intensity',ylabel='Analytical upper bound (log scale)',
           title='Phase 10B: Conservative continuous Hawkes exit envelopes')
    ax.grid(True,which='both',alpha=.25); ax.legend(fontsize=9)
    fig.tight_layout();fig.savefig(O/'continuous_exit_bounds.png',dpi=180);plt.close(fig)

    sensitivity=pd.read_csv(O/'state_dependent_regret.csv')
    fig,ax=plt.subplots(figsize=(9,5.2))
    data=sensitivity[(sensitivity.policy=='grid_11')&(sensitivity.initial_inventory==2)].sort_values('initial_sell')
    ax.semilogy(data.initial_sell,data.fine_grid_regret,'o-',label='q=+2, 11x11 policy')
    data=sensitivity[(sensitivity.policy=='grid_11')&(sensitivity.initial_inventory==0)].sort_values('initial_sell')
    ax.semilogy(data.initial_sell,data.fine_grid_regret,'s--',label='q=0, 11x11 policy')
    ax.set(xlabel='Initial sell intensity (buy intensity follows experimental diagonal)',
           ylabel='Regret on common 41x41, 280-step grid',
           title='Phase 10B: State dependence of finite-grid policy regret')
    ax.grid(True,which='both',alpha=.25);ax.legend(fontsize=9)
    fig.tight_layout();fig.savefig(O/'state_dependent_policy_regret.png',dpi=180);plt.close(fig)

    df=pd.read_csv(O/'occupation_policy_regret.csv')
    df=df[df.source_nodes>0].sort_values('source_nodes')
    fig,ax=plt.subplots(figsize=(9,5.2))
    ax.semilogy(df.source_nodes,df.direct_fine_regret,'o-',label='Occupation-weighted (exact finite-grid regret)')
    ax.semilogy(df.source_nodes,df.global_sup_gap,'s--',label='Global sup-action-gap upper bound')
    ax.set(xlabel='Coarse HJB grid nodes per intensity axis',ylabel='Expected reward difference (log scale)',
           title='Phase 10B: Reachable-state weighting versus worst-state bound')
    ax.grid(True,which='both',alpha=.25);ax.legend(fontsize=9)
    fig.tight_layout();fig.savefig(O/'global_vs_occupation_regret.png',dpi=180);plt.close(fig)

if __name__=='__main__': main()
