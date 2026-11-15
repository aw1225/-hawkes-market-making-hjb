"""Phase 3: paired, causally filtered Hawkes market-making model-risk evaluation.

The event process is EXOGENOUS to quotes. At each event the two quotes were
posted before the event; the matching quote is evaluated using the assumed
model's pre-event state reconstructed from observed times/marks, NEVER the
true hidden conditional intensity. Shared market events and fill uniforms
produce paired, correlated policy rewards. All results are synthetic.
"""
from __future__ import annotations
from dataclasses import dataclass
from collections.abc import Mapping, Sequence
import numpy as np
from scipy.integrate import solve_ivp
from .process import HawkesParameters, EventPath
from .simulation import pre_event_intensities
from .hawkes_hjb import HawkesHJB
from .evaluation import hawkes_quote
from .benchmarks import optimal_quote, poisson_inventory_rhs


@dataclass(frozen=True)
class Policy:
    name: str
    kind: str
    grid: HawkesHJB | None = None
    history: np.ndarray | None = None
    values: np.ndarray | None = None
    fixed_offsets: tuple[float, float] | None = None

    def __post_init__(self):
        if self.kind == 'hawkes':
            if self.grid is None or self.history is None:
                raise ValueError('Hawkes policy requires grid and history')
            if self.history.shape != (self.grid.c.steps+1,len(self.grid.c.q),self.grid.c.nx,self.grid.c.ny):
                raise ValueError('Hawkes history shape mismatch')
        elif self.kind == 'poisson':
            if self.values is None or self.grid is None or self.values.shape != (self.grid.c.steps+1,len(self.grid.c.q)):
                raise ValueError('Poisson policy needs matching time/inventory values')
        elif self.kind == 'fixed':
            if self.fixed_offsets is None or min(self.fixed_offsets) < 0:
                raise ValueError('Fixed strategy requires nonnegative offsets')
        else:
            raise ValueError('Unknown policy type')


def make_hawkes_policy(name: str, grid: HawkesHJB) -> Policy:
    _,history=grid.solve(record=True)
    return Policy(name=name,kind='hawkes',grid=grid,history=history)


def make_poisson_policy(name: str, grid: HawkesHJB, intensities) -> Policy:
    """Memoryless benchmark with disclosed, supplied rates (not necessarily mu)."""
    rates=np.asarray(intensities,float)
    if rates.shape!=(2,) or not np.all(np.isfinite(rates)) or np.any(rates<0):
        raise ValueError('Poisson rates must be nonnegative and finite')
    c=grid.c
    ts=np.linspace(0,c.T,c.steps+1)
    sol=solve_ivp(lambda t,v:poisson_inventory_rhs(v,tuple(rates),c.k,c.risk),
                  (0,c.T),-c.ell*c.q.astype(float)**2,t_eval=ts,
                  method='DOP853',rtol=2e-11,atol=2e-12)
    if not sol.success:raise RuntimeError(sol.message)
    return Policy(name=name,kind='poisson',grid=grid,values=sol.y.T)


def make_fixed_policy(name: str, offsets) -> Policy:
    offsets=tuple(float(x) for x in offsets)
    if len(offsets)!=2 or not np.all(np.isfinite(offsets)):
        raise ValueError('Two finite offsets required')
    return Policy(name=name,kind='fixed',fixed_offsets=offsets)


def _poisson_offset(policy: Policy,tau:float,q:int,mark:int):
    c=policy.grid.c
    dq=1 if mark==0 else -1
    if abs(q+dq)>c.Q:return np.inf
    i=min(max(int(tau/c.T*c.steps),0),c.steps-1)
    wt=np.clip((tau-i*c.T/c.steps)/(c.T/c.steps),0,1)
    pvec=(1-wt)*policy.values[i]+wt*policy.values[i+1]
    return float(optimal_quote(pvec[q+dq+c.Q]-pvec[q+c.Q],c.k[mark]))


def paired_policy_evaluation(
    true_model: HawkesParameters,
    policies: Sequence[Policy],
    paths: Sequence[EventPath],
    *,
    T:float,Q:int,k:tuple[float,float],ell:float,risk:float,seed:int=1,
):
    """Evaluate policies on same events and same per-event fill uniforms.

    Assumed Hawkes intensities are recomputed from *observable* event history.
    The EventPath's true pre_intensities are intentionally never accessed.
    Initial assumed intensity is the assumed baseline mu; this is a modelling
    convention, not a stationary prehistory. Actual paths start at true mu.

    Returns an array of per-path rewards and diagnostics for each policy.
    """
    if not policies or len({p.name for p in policies})!=len(policies):
        raise ValueError('Nonempty policies with unique names required')
    if Q<0 or T<=0 or ell<0 or risk<0 or len(k)!=2 or min(k)<=0:
        raise ValueError('Invalid common market-making objective')
    for p in policies:
        if p.grid is not None:
            c=p.grid.c
            if (c.Q!=Q or abs(c.T-T)>1e-12 or c.k!=tuple(k) or abs(c.ell-ell)>1e-12 or abs(c.risk-risk)>1e-12):
                raise ValueError('All policies must use identical objectives and constraints')
    rng=np.random.default_rng(seed)
    name_data={p.name:{'reward':[],'fills':[],'end_q':[],'max_abs_q':[],
                       'overflow_events':[],'sum_offset':[],'eligible_events':[]}
               for p in policies}
    for path in paths:
        if not isinstance(path,EventPath) or abs(path.horizon-T)>1e-12:
            raise ValueError('Mismatched path horizon')
        uniforms=rng.random(len(path.times))
        # Only observed times and marks, NEVER true-model hidden intensities.
        observable_path=EventPath(path.times,path.marks,path.horizon)
        assumed={p.name:pre_event_intensities(observable_path,p.grid.c.process)
                 for p in policies if p.kind=='hawkes'}
        for p in policies:
            q=0;last=0.;rew=0.;fills=0;maxq=0;overflow_count=0;offset_total=0.;eligible=0
            for j,(event_time,event_mark) in enumerate(zip(path.times,path.marks)):
                t=float(event_time);r=int(event_mark)
                rew-=risk*q*q*(t-last)
                dq=1 if r==0 else -1
                if abs(q+dq)>Q:
                    delta=np.inf
                elif p.kind=='hawkes':
                    delta,outside=hawkes_quote(p.grid,p.history,T-t,q,r,assumed[p.name][j])
                    overflow_count+=int(outside)
                elif p.kind=='poisson':
                    delta=_poisson_offset(p,T-t,q,r)
                else:
                    delta=p.fixed_offsets[r]
                if np.isfinite(delta):
                    eligible+=1;offset_total+=delta
                    if uniforms[j]<np.exp(-k[r]*delta):
                        rew+=delta;q+=dq;fills+=1
                maxq=max(maxq,abs(q));last=t
            rew-=risk*q*q*(T-last)+ell*q*q
            d=name_data[p.name]
            for key,val in [('reward',rew),('fills',fills),('end_q',q),('max_abs_q',maxq),
                            ('overflow_events',overflow_count),('sum_offset',offset_total),('eligible_events',eligible)]:
                d[key].append(val)
    return {name:{key:np.asarray(vals) for key,vals in raw.items()} for name,raw in name_data.items()}


def paired_summary(raw:Mapping[str,dict],reference='oracle'):
    """Paired normal-approximation intervals (descriptive, not multiple-testing adjusted)."""
    if reference not in raw:raise ValueError('Reference policy missing')
    ref=raw[reference]['reward']
    n=len(ref)
    if n<2:raise ValueError('At least two paths needed for standard error')
    out={}
    for name,d in raw.items():
        y=d['reward']; dif=y-ref
        mean=float(y.mean());se=float(y.std(ddof=1)/np.sqrt(n))
        difference=float(dif.mean()); diff_se=float(dif.std(ddof=1)/np.sqrt(n))
        out[name]={
            'n':n,'mean_reward':mean,'se_reward':se,
            'paired_difference_vs_oracle':difference,
            'paired_se':diff_se,
            'paired_95_ci':[difference-1.96*diff_se,difference+1.96*diff_se],
            'mean_fills':float(d['fills'].mean()),
            'mean_abs_terminal_inventory':float(np.abs(d['end_q']).mean()),
            'mean_max_abs_inventory':float(d['max_abs_q'].mean()),
            'mean_overflow_events':float(d['overflow_events'].mean()),
            'mean_quoted_offset':float(d['sum_offset'].sum()/d['eligible_events'].sum()) if d['eligible_events'].sum() else None,
        }
    return out


def fixed_poisson_reference(T:float,Q:int,k:tuple[float,float],rates,
                            offsets:tuple[float,float],ell:float,risk:float,
                            initial_inventory:int=0)->float:
    """Exact matrix-exponential reward for fixed quotes, Poisson flow.

    Finite-state inventory Markov reward process; independent of the HJB and
    the event-driven simulator. Used to audit expected reward and its units.
    """
    from scipy.linalg import expm
    rates=np.asarray(rates,float); offsets=np.asarray(offsets,float)
    if T<0 or Q<0 or initial_inventory<-Q or initial_inventory>Q or ell<0 or risk<0:
        raise ValueError('Invalid reference inputs')
    if rates.shape!=(2,) or offsets.shape!=(2,) or np.any(rates<0) or np.any(offsets<0) or not np.all(np.isfinite(rates)) or not np.all(np.isfinite(offsets)) or min(k)<=0:
        raise ValueError('Bad rates or offsets')
    n=2*Q+1;M=np.zeros((n+1,n+1));b=np.zeros(n)
    for i,q in enumerate(range(-Q,Q+1)):
        b[i]=-risk*q*q
        for mark,dq in [(0,1),(1,-1)]:
            if abs(q+dq)>Q:continue
            intensity=rates[mark]*np.exp(-k[mark]*offsets[mark])
            M[i,i+dq]+=intensity
            M[i,i]-=intensity
            b[i]+=intensity*offsets[mark]
    M[:n,n]=b
    initial=np.r_[-ell*np.arange(-Q,Q+1,dtype=float)**2,1.0]
    return float((expm(M*T)@initial)[initial_inventory+Q])
