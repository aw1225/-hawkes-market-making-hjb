"""Phase 4: exogenous Hawkes arrivals, adverse execution and compensated price jumps.

Mark 0 is a market SELL, potentially fills our bid (dq=+1), j_0<=0.
Mark 1 is a market BUY, potentially fills our ask (dq=-1), j_1>=0.
Every market order jumps the mid-price even if our limit order is not filled;
our quote executes against the pre-event mid. With risk-neutral compensator,
    dS = sigma dW + sum_r j_r (dN_r - lambda_r dt),
and predictable q, E[int q dS]=0. The jump still matters conditional on a fill:
    execution gain = delta + dq*j_r.
A clairvoyant policy must NEVER see the true Hawkes intensities from the path.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import expm
from .process import EventPath,HawkesParameters
from .simulation import pre_event_intensities
from .benchmarks import optimal_gain, optimal_quote
from .hawkes_hjb import HawkesHJB
from .evaluation import hawkes_quote


def poisson_adverse_rhs(v, rates, k, risk, jumps):
    v=np.asarray(v,float)
    if v.ndim!=1 or len(v)%2!=1 or min(rates)<0 or min(k)<=0 or risk<0:
        raise ValueError('invalid Poisson benchmark')
    q=np.arange(len(v))-(len(v)//2)
    ans=-risk*q.astype(float)**2
    for i in range(len(v)):
        if i+1<len(v):
            ans[i]+=rates[0]*optimal_gain(v[i+1]-v[i]+jumps[0],k[0])
        if i>0:
            ans[i]+=rates[1]*optimal_gain(v[i-1]-v[i]-jumps[1],k[1])
    return ans


def poisson_adverse_history(T,Q,k,ell,risk,jumps,rates,steps):
    rates=np.asarray(rates,float)
    jumps=np.asarray(jumps,float)
    if not (T>0 and Q>=0 and steps>=1 and np.all(np.isfinite(rates)) and rates.shape==(2,) and np.all(rates>=0) and jumps.shape==(2,) and jumps[0]<=0<=jumps[1] and np.all(np.isfinite(jumps))):
        raise ValueError('invalid inputs')
    inv=np.arange(-Q,Q+1,dtype=float)
    times=np.linspace(0,T,steps+1)
    sol=solve_ivp(lambda t,v:poisson_adverse_rhs(v,rates,k,risk,jumps),
                  (0,T),-ell*inv**2,t_eval=times,method='DOP853',atol=3e-13,rtol=3e-12)
    if not sol.success:raise RuntimeError(sol.message)
    return sol.y.T


def fixed_poisson_adverse_reference(T,Q,k,ell,risk,jumps,rates,offsets,inventory=0):
    """Exact matrix-exponential finite-inventory reward for fixed quotes.

    The compensated-price q*dS martingale has zero mean. Fill-increment adverse
    penalty dq*j enters b, but NOT the inventory transition rates.
    """
    rates=np.asarray(rates,float); offsets=np.asarray(offsets,float); jumps=np.asarray(jumps,float)
    if Q<0 or T<0 or not -Q<=inventory<=Q or ell<0 or risk<0 or np.any(rates<0) or min(k)<=0 or np.any(offsets<0) or rates.shape!=(2,) or offsets.shape!=(2,) or jumps.shape!=(2,) or jumps[0]>0 or jumps[1]<0 or not np.all(np.isfinite(np.r_[rates,offsets,jumps])):
        raise ValueError('invalid benchmark inputs')
    n=2*Q+1; M=np.zeros((n+1,n+1))
    for i,q in enumerate(range(-Q,Q+1)):
        M[i,n]=-risk*q*q
        for r,dq in [(0,1),(1,-1)]:
            if abs(q+dq)>Q:continue
            freq=rates[r]*np.exp(-k[r]*offsets[r])
            M[i,i+dq]+=freq
            M[i,i]-=freq
            M[i,n]+=freq*(offsets[r]+dq*jumps[r])
    v0=np.r_[-ell*np.arange(-Q,Q+1,dtype=float)**2,1.]
    return float((expm(M*T)@v0)[inventory+Q])


def exact_intensity_integral_segment(lam,p,dt):
    """Exact integral along a between-event exponential-decay segment."""
    if dt<0:raise ValueError('negative interval')
    return p.mu*dt+(np.asarray(lam)-p.mu)*(-np.expm1(-p.beta*dt))/p.beta


@dataclass(frozen=True)
class AdversePolicy:
    name: str
    kind: str
    jumps_assumed: tuple[float,float]
    grid: HawkesHJB | None = None
    history: np.ndarray | None = None
    poisson_history: np.ndarray | None = None
    quotes: tuple[float,float] | None = None

    def __post_init__(self):
        if self.kind == 'hawkes':
            if self.grid is None or self.history is None or self.history.shape != (self.grid.c.steps+1,2*self.grid.c.Q+1,self.grid.c.nx,self.grid.c.ny):
                raise ValueError('Hawkes grid and time history required')
            if tuple(self.grid.c.price_jumps)!=tuple(self.jumps_assumed):
                raise ValueError('Hawkes grid jumps do not match assumed jumps')
        elif self.kind == 'poisson':
            if self.grid is None or self.poisson_history is None or self.poisson_history.shape!=(self.grid.c.steps+1,2*self.grid.c.Q+1):
                raise ValueError('Poisson history required')
        elif self.kind=='fixed':
            if self.quotes is None or len(self.quotes)!=2 or any(d<0 for d in self.quotes):
                raise ValueError('two fixed quotes required')
        else:raise ValueError('unknown policy')


def hawkes_adverse_policy(name,grid):
    return AdversePolicy(name,'hawkes',grid.c.price_jumps,grid=grid,history=grid.solve(record=True)[1])


def poisson_adverse_policy(name,grid,rates,jumps=None):
    jumps=tuple(grid.c.price_jumps if jumps is None else jumps)
    c=grid.c
    h=poisson_adverse_history(c.T,c.Q,c.k,c.ell,c.risk,jumps,rates,c.steps)
    return AdversePolicy(name,'poisson',jumps,grid=grid,poisson_history=h)


def fixed_adverse_policy(name,offsets):
    return AdversePolicy(name,'fixed',(0.,0.),quotes=tuple(offsets))


def _quote(policy,rem,q,mark,pre):
    if policy.kind=='fixed':
        return float(policy.quotes[mark]),False
    c=policy.grid.c
    dq=1 if mark==0 else -1
    if abs(q+dq)>c.Q:return float('inf'),False
    if policy.kind=='hawkes':
        return hawkes_quote(policy.grid,policy.history,rem,q,mark,pre)
    x=np.clip(rem/c.T*c.steps,0,c.steps)
    i=min(int(x),c.steps-1)
    w=x-i
    vec=(1-w)*policy.poisson_history[i]+w*policy.poisson_history[i+1]
    d=vec[q+dq+c.Q]-vec[q+c.Q]+dq*policy.jumps_assumed[mark]
    return float(optimal_quote(d,c.k[mark])),False


def paired_adverse_evaluation(true_model,policies,paths,*,T,Q,k,ell,risk,true_jumps,seed=4,brownian_sigma=0.0):
    """Causal, paired marked-event evaluation with exact price-compensator integral.

    Q_t is predictable. The stored path.pre_intensities is intentionally ignored.
    Independent Brownian increments are optionally sampled for pathwise P&L,
    shared across policies, with q predictable on each inter-event interval.
    The HJB objective is unchanged because E[int q sigma dW] = 0.
    """
    jumps=np.asarray(true_jumps,float)
    if jumps.shape!=(2,) or jumps[0]>0 or jumps[1]<0 or not np.all(np.isfinite(jumps)):
        raise ValueError('market-order price jump signs must be sell <= 0, buy >= 0')
    if not np.isfinite(brownian_sigma) or brownian_sigma < 0:
        raise ValueError("brownian_sigma must be nonnegative and finite")
    if not policies or len({p.name for p in policies})!=len(policies):
        raise ValueError('unique nonempty policies required')
    for p in policies:
        if p.grid is not None:
            c=p.grid.c
            if c.T!=T or c.Q!=Q or c.k!=tuple(k) or c.ell!=ell or c.risk!=risk:
                raise ValueError('all policies must share true objective')
    rng=np.random.default_rng(seed)
    brown_rng=np.random.default_rng(np.random.SeedSequence([seed, 507]))
    results={p.name:{z:[] for z in ['reward','spread_revenue','fill_adverse','mark_price','compensator','brownian_pnl','inventory_time_integral',
                     'risk_cost','terminal_cost','end_q','fills','overflow','event_count']} for p in policies}
    for path in paths:
        if not isinstance(path,EventPath) or abs(path.horizon-T)>1e-12:raise ValueError('invalid path')
        observed=EventPath(path.times,path.marks,path.horizon)
        assumed={p.name:pre_event_intensities(observed,p.grid.c.process) for p in policies if p.kind=='hawkes'}
        us=rng.random(len(path.times))
        normals=brown_rng.standard_normal(len(path.times)+1) if brownian_sigma else None
        for p in policies:
            q=0;last=0.0;lam=true_model.mu.copy()
            spread=0.;fill_adverse=0.;mark_price=0.;comp=0.;running=0.;fills=0;overflow=0
            brown=0.;inventory_time=0.
            for i,(when,mark) in enumerate(zip(path.times,path.marks)):
                when=float(when);mark=int(mark);dt=when-last
                # Between market orders, S drifts by the predictable compensator;
                # Brownian mean-zero component intentionally excluded.
                integrated=exact_intensity_integral_segment(lam,true_model,dt)
                comp-=q*float(integrated@jumps)
                running-=risk*q*q*dt
                inventory_time+=q*q*dt
                if normals is not None:
                    brown+=brownian_sigma*q*np.sqrt(dt)*normals[i]
                lam=true_model.intensity_after_decay(lam,dt)
                dq=1 if mark==0 else -1
                mark_price+=q*jumps[mark]
                if abs(q+dq)<=Q:
                    pre=assumed[p.name][i] if p.kind=='hawkes' else None
                    quote,out=_quote(p,T-when,q,mark,pre)
                    overflow+=int(out)
                    if np.isfinite(quote) and us[i]<np.exp(-k[mark]*quote):
                        spread+=quote
                        fill_adverse+=dq*jumps[mark]
                        q+=dq;fills+=1
                # An exogenous market order updates Hawkes intensity irrespective of fill.
                lam=lam+true_model.A[:,mark]
                last=when
            dt=T-last
            comp-=q*float(exact_intensity_integral_segment(lam,true_model,dt)@jumps)
            running-=risk*q*q*dt
            inventory_time+=q*q*dt
            if normals is not None:
                brown+=brownian_sigma*q*np.sqrt(dt)*normals[-1]
            terminal=-ell*q*q
            reward=spread+fill_adverse+mark_price+comp+running+terminal+brown
            entry=results[p.name]
            for key,val in [('reward',reward),('spread_revenue',spread),('fill_adverse',fill_adverse),
                ('mark_price',mark_price),('compensator',comp),('brownian_pnl',brown),('inventory_time_integral',inventory_time),('risk_cost',running),
                ('terminal_cost',terminal),('end_q',q),('fills',fills),('overflow',overflow),
                ('event_count',len(path.times))]:entry[key].append(val)
    return {name:{key:np.asarray(vals) for key,vals in v.items()} for name,v in results.items()}


def pair_difference(stats,a,b):
    d=stats[a]['reward']-stats[b]['reward']
    n=len(d)
    if n<2:raise ValueError('two paths minimum')
    mean=float(d.mean());se=float(d.std(ddof=1)/np.sqrt(n))
    return {'n':n,'mean':mean,'se':se,'ci95':[mean-1.96*se,mean+1.96*se]}
