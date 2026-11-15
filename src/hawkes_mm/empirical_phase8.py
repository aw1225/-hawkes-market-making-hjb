"""Phase 8: bounded two-mark Hawkes likelihood and chronological single-day diagnostics.

Exogenous events are one observed execution timestamp per same-signed mark.
These are NOT recovered parent orders. Exchange quotes and synthetic maker fills
are deliberately excluded. All time units are physical seconds.

The central comparison is a smooth-in-time marked Poisson model against the
same baseline augmented by a subcritical bivariate exponential Hawkes kernel.
No across-day validation or structural adverse-selection inference is claimed.
"""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from scipy.optimize import minimize
from scipy.special import logsumexp
from scipy.stats import kstest
import numpy as np
import pandas as pd
import zipfile

START = 34200.0
END = 57600.0
SPLIT = 48600.0   # 13:30; train 09:30--13:30, test 13:30--16:00
BETA_GRID = (0.05, 0.2, 1.0, 5.0, 20.0)  # fixed before inspection of fitted results; seconds^-1


def load_collapsed_events(zip_path: str | Path):
    """Original LOBSTER Level-10 ZIP input, but only message file required.

    Type 4/5: direction is RESTING side (+1 bid -> sell aggressor/mark0).
    Drop mixed-sign timestamps instead of arbitrarily assigning a mark.
    Preserve float timestamps exactly; aggregation is one event/timestamp.
    """
    with zipfile.ZipFile(zip_path) as z:
        candidates = [n for n in z.namelist() if n.endswith('_message_10.csv')]
        book = [n for n in z.namelist() if n.endswith('_orderbook_10.csv')]
        if len(candidates) != 1 or len(book) != 1:
            raise ValueError('Expected one Level-10 message and orderbook pair')
        with z.open(candidates[0]) as f:
            m = pd.read_csv(f, header=None, usecols=[0, 1, 5])
    if m.isna().any().any() or not np.isfinite(m.to_numpy(float)).all():
        raise ValueError('Nonfinite message fields')
    if (m[0].diff().iloc[1:] < 0).any():
        raise ValueError('Unsorted message time')
    ex = m[m[1].isin([4, 5])]
    if not ex[5].isin([-1, 1]).all():
        raise ValueError('Invalid resting side')
    grouped = ex.groupby(0, sort=True)[5].agg(['min', 'max', 'first', 'size'])
    ambiguous = grouped['min'] != grouped['max']
    clean = grouped.loc[~ambiguous]
    t = clean.index.to_numpy(float)
    marks = np.where(clean['first'].to_numpy(int) == 1, 0, 1).astype(int)
    if len(t) == 0 or np.any(np.diff(t) <= 0) or t.min() < START or t.max() > END:
        raise ValueError('Invalid collapsed event sequence / session bounds')
    return t, marks, {'n_execution_rows': int(len(ex)),
                       'n_collapsed_timestamps': int(len(t)),
                       'n_mixed_sign_excluded': int(ambiguous.sum()),
                       'n_multirecord_timestamps': int(np.count_nonzero(grouped['size']>1))}



def coarsen_by_time_mark(t, mark, width, *, start=START):
    """Sensitivity ONLY: keep first (bin,mark) execution timestamp.

    Coarsened records are NOT reconstructed parent market orders. If both marks
    occur in one bin, retain each as a separate event at its first observed time.
    """
    t=np.asarray(t,float); mark=np.asarray(mark,int)
    if width<=0: raise ValueError('positive coarsening width required')
    if len(t)!=len(mark) or np.any(np.diff(t)<=0) or t[0]<start:
        raise ValueError('invalid source sequence')
    bucket=np.floor((t-start)/width).astype(np.int64)
    keys=bucket*2+mark
    _,first=np.unique(keys,return_index=True)
    idx=np.sort(first)
    return t[idx],mark[idx]

def design(t, degree, start=START, end=END):
    x = 2*(np.asarray(t, float)-start)/(end-start)-1
    if degree == 0:
        return np.ones((x.size,1))
    if degree == 2:
        return np.column_stack((np.ones(x.size),x,x*x))
    raise ValueError('degree must be 0 or 2')


def quadrature(a,b,degree,n=40):
    if not b>a:
        raise ValueError('empty integration interval')
    xx,ww = np.polynomial.legendre.leggauss(n)
    tt = (a+b)*0.5+(b-a)*0.5*xx
    return design(tt,degree), ww*(b-a)*.5


def excitation_memory(t, mark, beta, start=START):
    """Pre-event X_ij=sum_{k<i,mark_k=j} exp(-beta*(t_i-t_k))."""
    if not beta>0 or len(t)==0 or t[0]<start or np.any(np.diff(t)<=0) or len(t)!=len(mark):
        raise ValueError('invalid event path or beta')
    out=np.empty((len(t),2), dtype=float)
    s=np.zeros(2)
    prev=float(start)
    for i,(ti,r) in enumerate(zip(t,mark)):
        s*=np.exp(-beta*(ti-prev))
        out[i]=s
        s[r]+=1.
        prev=float(ti)
    return out


def pre_memory_at(t,mark,X,beta,a):
    k=np.searchsorted(t,a,side='left')
    if not k:
        return np.zeros(2)
    s=X[k-1].copy()
    s[mark[k-1]]+=1.
    return s*np.exp(-beta*(a-t[k-1]))


def integrated_memory(t,mark,X,beta,a,b):
    """Exact ∫ X_j(u)du for [a,b], including all pre-a event history."""
    if b<=a: raise ValueError('invalid window')
    start=np.searchsorted(t,a,side='left')
    stop=np.searchsorted(t,b,side='left')
    old=pre_memory_at(t,mark,X,beta,a)*(-np.expm1(-beta*(b-a)))/beta
    inside=(-np.expm1(-beta*(b-t[start:stop])))/beta
    return old+np.bincount(mark[start:stop],weights=inside,minlength=2)


def branching_matrix(z, beta, cap=0.95):
    """Column sums < cap*beta => spectral radius(A/beta)<cap."""
    z=np.asarray(z,float).reshape(2,2)
    logits=np.vstack((z,np.zeros(2)))
    pp=np.exp(logits-logsumexp(logits,axis=0,keepdims=True))[:2,:]
    return cap*beta*pp, pp


@dataclass
class Model:
    name: str
    degree: int
    theta: np.ndarray
    beta: float | None = None
    z: np.ndarray | None = None
    train_ll: float | None = None
    train_events: int | None = None
    converged: bool = True

    @property
    def A(self):
        if self.z is None: return np.zeros((2,2))
        return branching_matrix(self.z,self.beta)[0]

    def as_dict(self):
        return {'name':self.name,'degree':self.degree,'theta_log_baseline':self.theta.tolist(),
                'beta_per_second':self.beta,'A_per_second':self.A.tolist(),
                'branching_spectral_radius':None if self.beta is None else
                    float(np.max(np.abs(np.linalg.eigvals(self.A/self.beta)))),
                'train_log_likelihood':self.train_ll,'train_events':self.train_events,
                'converged':self.converged}


def likelihood(model,t,mark,a,b,X=None,with_gradient=False, quad_order=40):
    degree=model.degree
    lo=np.searchsorted(t,a,'left'); hi=np.searchsorted(t,b,'left')
    te=t[lo:hi]; rr=mark[lo:hi]
    B=design(te,degree)
    Bq,w=quadrature(a,b,degree,n=quad_order)
    mu_ev=np.exp(np.clip(B@model.theta.T,-40,40))
    mu_q=np.exp(np.clip(Bq@model.theta.T,-40,40))
    A=model.A
    if model.beta is not None:
        if X is None: X=excitation_memory(t,mark,model.beta)
        xe=X[lo:hi]
        im=integrated_memory(t,mark,X,model.beta,a,b)
    else:
        xe=np.zeros((len(te),2))
        im=np.zeros(2)
    lams=mu_ev+xe@A.T
    if np.any(lams<=0): raise ValueError('nonpositive intensity')
    selected=lams[np.arange(len(rr)),rr]
    integ=np.dot(w,mu_q.sum(axis=1))+np.sum(A*im[np.newaxis,:])
    ll=float(np.log(selected).sum()-integ)
    if not with_gradient: return ll
    gtheta=np.zeros_like(model.theta)
    gA=np.zeros((2,2))
    for r in (0,1):
        idx=(rr==r)
        if idx.any():
            gtheta[r] = np.sum((mu_ev[idx,r]/selected[idx])[:,None]*B[idx],axis=0)
            gA[r]=np.sum(xe[idx]/selected[idx,None],axis=0)
        gtheta[r]-=np.sum((w*mu_q[:,r])[:,None]*Bq,axis=0)
        gA[r]-=im
    if model.z is None:
        return ll,gtheta.ravel()
    pp=A/(.95*model.beta)
    gz=np.empty((2,2))
    for j in (0,1):
        s=np.dot(pp[:,j],gA[:,j])
        gz[:,j]=A[:,j]*(gA[:,j]-s)
    return ll, np.concatenate((gtheta.ravel(),gz.ravel()))


def fit_poisson(t,mark,degree,a=START,b=SPLIT):
    if degree == 0:
        mu=np.bincount(mark[(t>=a)&(t<b)],minlength=2)/float(b-a)
        theta=np.log(np.maximum(mu,1e-10))[:,None]
        model=Model('constant_poisson',0,theta)
        model.train_ll=likelihood(model,t,mark,a,b)
        model.train_events=int(np.sum((t>=a)&(t<b)))
        return model
    return fit_model(t,mark,degree,a,b,beta=None)


def fit_model(t,mark,degree,a=START,b=SPLIT,beta=None,start_theta=None):
    if start_theta is None:
        mu=np.bincount(mark[(t>=a)&(t<b)],minlength=2)/float(b-a)
        theta=np.log(np.maximum(mu,1e-10))[:,None]*np.ones((2,degree+1))
        theta[:,1:]=0
    else:
        theta=np.asarray(start_theta).copy()
    name=('seasonal_poisson' if beta is None else ('seasonal_hawkes' if degree==2 else 'constant_hawkes'))
    if beta is not None:
        X=excitation_memory(t,mark,beta)
        z=np.full((2,2),-3.5)
        z[0,0]=z[1,1]=-1.3
        x0=np.r_[theta.ravel(),z.ravel()]
        bounds=[(-9,4)]+[(-5,5)]*degree
        bounds=bounds*2+[(-9,9)]*4
    else:
        X=None
        x0=theta.ravel()
        bounds=([(-9,4)]+[(-5,5)]*degree)*2
    norm=max(1,int(np.sum((t>=a)&(t<b))))
    def fun(p):
        zz=p[2*(degree+1):].reshape(2,2) if beta is not None else None
        mm=Model(name,degree,p[:2*(degree+1)].reshape(2,degree+1),beta,zz)
        ll,grad=likelihood(mm,t,mark,a,b,X=X,with_gradient=True)
        return -ll/norm,-grad/norm
    ans=minimize(fun,x0,method='L-BFGS-B',jac=True,bounds=bounds,
                 options={'maxiter':200,'ftol':1e-11,'gtol':1e-8,'maxls':30})
    mm=Model(name,degree,ans.x[:2*(degree+1)].reshape(2,degree+1),beta,
             ans.x[2*(degree+1):].reshape(2,2) if beta is not None else None,
             converged=bool(ans.success))
    mm.train_ll=likelihood(mm,t,mark,a,b,X=X)
    mm.train_events=norm
    return mm


def fit_hawkes_beta_grid(t,mark,degree,a=START,b=SPLIT,betas=BETA_GRID,base_poisson=None):
    if base_poisson is None: base_poisson=fit_poisson(t,mark,degree,a,b)
    trials=[fit_model(t,mark,degree,a,b,beta=beta,start_theta=base_poisson.theta) for beta in betas]
    good=[x for x in trials if x.converged]
    if not good: raise RuntimeError('No beta-grid candidate converged')
    best=max(good,key=lambda x:x.train_ll)
    return best,[{'beta':m.beta,'train_ll':m.train_ll,'converged':m.converged} for m in trials]


def residual_diagnostics(model,t,mark,a,b,X=None,quad_order=12):
    """Unmarked ground-process compensator gaps, conditional on preceding observed history.

    The gaps inside [a,b] (starting at a, not before) can be time-rescaled.
    The terminal censored gap is excluded from the Exp(1) KS check.
    """
    lo=np.searchsorted(t,a,'left');hi=np.searchsorted(t,b,'left')
    te=t[lo:hi];rr=mark[lo:hi]
    if len(te)<4: raise ValueError('Too few events')
    starts=np.r_[a,te[:-1]]
    dt=te-starts
    xx,ww=np.polynomial.legendre.leggauss(quad_order)
    tq=(starts[:,None]+te[:,None])*0.5+dt[:,None]*.5*xx[None,:]
    B=design(tq.ravel(),model.degree).reshape(len(te),quad_order,model.degree+1)
    rates=np.exp(np.clip(np.einsum('nkd,rd->nkr',B,model.theta),-40,40))
    base_gaps=np.sum(rates.sum(axis=2)*ww[None,:],axis=1)*dt*.5
    gaps=base_gaps
    if model.beta is not None:
        if X is None: X=excitation_memory(t,mark,model.beta)
        pre=np.empty((len(te),2))
        pre[0]=pre_memory_at(t,mark,X,model.beta,a)
        if len(te)>1:
            pre[1:]=X[lo:hi-1]
            pre[np.arange(1,len(te)),rr[:-1]]+=1.
        fac=(-np.expm1(-model.beta*dt))/model.beta
        gaps=base_gaps + (pre@model.A.sum(axis=0))*fac
    p1=None
    be=design(te,model.degree)
    mu=np.exp(np.clip(be@model.theta.T,-40,40))
    if model.beta is not None:
        mu+=X[lo:hi]@model.A.T
    pr=mu[:,1]/mu.sum(axis=1)
    PIT=1.-np.exp(-gaps)
    ks=float(kstest(PIT,'uniform').statistic)
    corr=(float(np.corrcoef(gaps[:-1],gaps[1:])[0,1])
          if np.std(gaps[:-1])>1e-12 and np.std(gaps[1:])>1e-12 else None)
    return {'n_intervals':len(gaps),'rescaled_gap_mean':float(np.mean(gaps)),
            'rescaled_gap_variance':float(np.var(gaps,ddof=1)),
            'time_rescaling_KS_D_descriptive':ks,
            'lag1_rescaled_gap_correlation':corr,
            'fraction_gaps_over_Exp1_95pct':float(np.mean(gaps>-np.log(.05))),
            'mark_buy_brier_score':float(np.mean((pr-(rr==1))**2)),
            'observed_buy_fraction':float(np.mean(rr==1)),
            'mean_predicted_buy_probability':float(np.mean(pr)),
            'note':'Diagnostics, not calibrated p-values; single-day dependence and estimated parameters.'}


def compare_session(t,mark,*,a=START,split=SPLIT,b=END,betas=BETA_GRID):
    if not a<split<b: raise ValueError('Invalid split')
    cp=fit_poisson(t,mark,0,a,split)
    sp=fit_poisson(t,mark,2,a,split)
    ch,ch_trials=fit_hawkes_beta_grid(t,mark,0,a,split,betas=betas,base_poisson=cp)
    sh,sh_trials=fit_hawkes_beta_grid(t,mark,2,a,split,betas=betas,base_poisson=sp)
    models=[cp,sp,ch,sh]
    results=[]
    held=int(np.sum((t>=split)&(t<b)))
    for model in models:
        X=excitation_memory(t,mark,model.beta) if model.beta is not None else None
        test_ll=likelihood(model,t,mark,split,b,X=X)
        result={**model.as_dict(), 'test_log_likelihood':test_ll,
                'heldout_mean_loglik_per_event':test_ll/max(1,held),
                'heldout_n_events':held,
                'heldout_compensator_residuals':residual_diagnostics(model,t,mark,split,b,X=X)}
        results.append(result)
    return {'split_second':split,'split_time':'13:30 ET',
            'training_events':cp.train_events,'heldout_events':held,
            'model_comparison':results,
            'beta_grid_s_inverse':list(betas),
            'train_beta_candidates':{'constant_hawkes':ch_trials,'seasonal_hawkes':sh_trials},
            'causal_holdout_note':'Parameters fitted to events before split only. Later event times influence filtering only after they occur; no next-day test.'}
