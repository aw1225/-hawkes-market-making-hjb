"""Render Phase 10A finite-grid reference and independent Poisson ODE checks."""
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

R=Path('results/phase10')
D=pd.read_csv(R/'hjb_parameter_sensitivity.csv')
P=pd.read_csv(R/'finite_grid_policy_regret.csv')
E=pd.read_csv(R/'poisson_limit_refinement.csv')
S=D[D.group.eq('spatial_fixed_time_cap')].sort_values('nx').copy()
A=P[P.policy.str.startswith('grid_')].sort_values('source_n')
fig,ax=plt.subplots(figsize=(8.0,4.7))
ax.semilogy(S.nx,abs(S.delta_from_reference),marker='o',label='Absolute difference from 41×41 value')
ax.semilogy(A.source_n,A.initial_regret,marker='s',label='Coarse policy regret on 41×41 grid')
ax.set_xlabel('Number of intensity nodes per axis')
ax.set_ylabel('Absolute difference / finite-grid regret (log scale)')
ax.set_title('Phase 10A: Value approximation vs quoting-policy performance')
ax.grid(alpha=.25)
ax.legend(loc='best',fontsize=8.5)
fig.tight_layout()
fig.savefig(R/'value_vs_policy_regret.png',dpi=175)
plt.close(fig)
fig,ax=plt.subplots(figsize=(7.5,4.5))
ax.loglog(E["dt"],E.absolute_error,marker='o',label='HJB minus independent Poisson inventory ODE')
anchor=E.iloc[0]
ax.loglog(E["dt"],anchor.absolute_error*(E["dt"]/anchor["dt"]),ls='--',label='Reference: error proportional to Δt')
ax.set_xlabel('Time step Δt')
ax.set_ylabel('Absolute initial-value error')
ax.set_title('Phase 10A: Independent Poisson-limit temporal refinement')
ax.grid(alpha=.25)
ax.legend(fontsize=9)
fig.tight_layout()
fig.savefig(R/'poisson_first_order_check.png',dpi=175)
plt.close(fig)
