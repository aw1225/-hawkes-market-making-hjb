"""Phase 10D: coupled Bernstein enclosures of the *continuous stopped* HJB residual.

On each source-grid cell, split at every shifted target-grid line (for both
Hawkes marks), including the first-exit boundaries. On each resulting prism,
source and post-event continuation are triaffine polynomials in (t,x,y) or
linear-in-time no-fill continuations. G_k(d)=max_{delta>=0} exp(-k delta)
(delta+d) is convex, and is enclosed by its secant and a supporting tangent.
The resulting residual envelopes are polynomials of coordinate degrees
at most (1 in time, 2 in x, 2 in y). Their tensor Bernstein coefficients
bound their global extrema on the ENTIRE prism, not just sampled points.

This verifies a real-arithmetic inequality conditional on valid input values
and configuration; ordinary numpy floats, exp, matrix-exponential, and the
branching tails are NOT an outward-rounded machine-proof certificate.
The implementation deliberately does not change the underlying HJB solver.
"""
from __future__ import annotations
from dataclasses import dataclass
import time
import numpy as np
from .hawkes_hjb import HawkesHJB
from .benchmarks import optimal_gain
from .phase10c_residual import ResidualEnclosure
from .hawkes_tail_certificate import certify_continuous_exit,generalized_poisson_tail


@dataclass(frozen=True)
class Phase10DStats:
    result: ResidualEnclosure
    examined_prisms: int
    shifted_splits_per_time: int
    elapsed_seconds: float
    method: str = 'coupled-tangent-secant-Bernstein'


def _split_axis(grid: np.ndarray, lo: float, hi: float, amplitudes: np.ndarray,
                subdivisions: int) -> np.ndarray:
    """Split at all shifted knot/cap interfaces; remove near-duplicate cuts."""
    cuts=[float(v) for v in np.linspace(lo,hi,subdivisions+1)]
    for amp in np.unique(amplitudes):
        shifted=grid-float(amp)
        cuts.extend(float(z) for z in shifted if lo<z<hi)
    cuts.sort()
    clean=[cuts[0]]
    for v in cuts[1:]:
        if v>clean[-1]:
            clean.append(v)
    if clean[-1]!=hi:
        clean.append(float(hi))
    return np.asarray(clean)


def _tensor_bernstein_range(sample:np.ndarray)->tuple[float,float]:
    """Exact polynomial range enclosure in real arithmetic.

    Sample locations: t = 0,1; x,y = 0,1/2,1. The input must be a
    polynomial of multidegree <=(1,2,2). The Bernstein convex-hull
    property then encloses all interior values.
    """
    if sample.shape!=(2,3,3):
        raise ValueError('need (time=2, x=3, y=3) values')
    b=sample.copy()
    b[:,1,:]=2*sample[:,1,:]-.5*(sample[:,0,:]+sample[:,2,:])
    temp=b.copy()
    b[:,:,1]=2*temp[:,:,1]-.5*(temp[:,:,0]+temp[:,:,2])
    return float(np.min(b)), float(np.max(b))


def _gain_affines(dlo:float,dhi:float,k:float):
    """G_lo(d)=sl*d+bl <= G_k(d) <= su*d+bu=G_hi(d) on [dlo,dhi].

    G is differentiable and convex. Supporting tangent is below G,
    whereas the secant chord of a convex function lies above G.
    """
    if dhi<dlo:raise ValueError('invalid gain interval')
    dmid=.5*(dlo+dhi)
    delta=max(0.,1./k-dmid)
    sl=float(np.exp(-k*delta))
    bl=float(optimal_gain(dmid,k)-sl*dmid)
    if dhi==dlo:
        return (sl,bl),(sl,bl)
    # stable numerical secant (tiny differences cause cancellation otherwise)
    if dhi-dlo<1e-11*max(1.,abs(dlo),abs(dhi)):
        # split cannot change G significantly at this scale; nevertheless
        # use a conservative Lipschitz chord with a tiny widening.
        gl=float(optimal_gain(dlo,k));gh=float(optimal_gain(dhi,k))
        su=(gh-gl)/(dhi-dlo)
    else:
        gl=float(optimal_gain(dlo,k));gh=float(optimal_gain(dhi,k))
        su=(gh-gl)/(dhi-dlo)
    bu=gl-su*dlo
    return (sl,bl),(su,bu)


def _prism_bernstein_bounds(U:np.ndarray,h:HawkesHJB,i:int,j:int,
                            xl:float,xh:float,yl:float,yh:float,
                            t0:float,t1:float,qi:int)->tuple[float,float]:
    """Continuous HJB residual enclosure on a shifted-knot-resolved prism.

    The two target grids are smooth (bilinear) inside this region, with
    separate post-exit continuations where the jump leaves the domain.
    The upper and lower residual polynomials are Bernstein-enclosed.
    """
    cfg=h.c;p=cfg.process;dt=t1-t0
    xx=np.array([xl,.5*(xl+xh),xh]); yy=np.array([yl,.5*(yl+yh),yh])
    X,Y=np.meshgrid(xx,yy,indexing='ij')
    xx3=X.reshape(1,3,3); yy3=Y.reshape(1,3,3)
    at=(xx3-h.x[i])/(h.x[i+1]-h.x[i]);bt=(yy3-h.y[j])/(h.y[j+1]-h.y[j])

    def eval_q(qindex:int, ox:float=0.,oy:float=0.,is_outside:bool=False)->np.ndarray:
        if is_outside:
            q=qindex-cfg.Q
            return -q*q*(cfg.ell+cfg.risk*np.array([t0,t1]).reshape(2,1,1))*np.ones((1,3,3))
        if ox==0 and oy==0:
            I=np.full((3,3),i,int);J=np.full((3,3),j,int)
            u=at;v=bt
        else:
            newx=X+ox;newy=Y+oy
            I=np.clip(np.searchsorted(h.x,newx,side='right')-1,0,cfg.nx-2)
            J=np.clip(np.searchsorted(h.y,newy,side='right')-1,0,cfg.ny-2)
            u=(newx.reshape(1,3,3)-h.x[I])/(h.x[I+1]-h.x[I])
            v=(newy.reshape(1,3,3)-h.y[J])/(h.y[J+1]-h.y[J])
        V=U[:,qindex]
        return V[:,I,J]*(1-u)*(1-v)+V[:,I+1,J]*u*(1-v)+V[:,I,J+1]*(1-u)*v+V[:,I+1,J+1]*u*v

    pre=eval_q(qi)
    tder=np.broadcast_to((pre[1]-pre[0])/dt,(2,3,3))
    # Gradients are calculated from the source parent interpolation patch,
    # using its exact bilinear slopes, not finite differences of sub-cells.
    V=U[:,qi]; u=at;v=bt
    ux=(((V[:,i+1,j]-V[:,i,j]).reshape(2,1,1)*(1-v)
        +(V[:,i+1,j+1]-V[:,i,j+1]).reshape(2,1,1)*v)/(h.x[i+1]-h.x[i]))
    uy=(((V[:,i,j+1]-V[:,i,j]).reshape(2,1,1)*(1-u)
        +(V[:,i+1,j+1]-V[:,i+1,j]).reshape(2,1,1)*u)/(h.y[j+1]-h.y[j]))
    base=tder + p.beta*(xx3-p.mu[0])*ux+p.beta*(yy3-p.mu[1])*uy+cfg.risk*(qi-cfg.Q)**2
    lower=base.copy();upper=base.copy()
    for r,dq in ((0,1),(1,-1)):
        ax=float(p.A[0,r]);ay=float(p.A[1,r])
        # All shifted-grid boundaries were added to the partition. Choose
        # interior/exterior continuation by the open subprism midpoint.
        outside=(.5*(xl+xh)+ax>h.x[-1]+1e-13 or
                 .5*(yl+yh)+ay>h.y[-1]+1e-13)
        after=eval_q(qi,ax,ay,outside)
        diff0=after-pre
        nxt=qi+dq
        if 0<=nxt<=2*cfg.Q:
            next_after=eval_q(nxt,ax,ay,outside)
            d=next_after-after+dq*cfg.price_jumps[r]
            # Multi-affine function attains its extrema on prism vertices.
            ends=d[:,::2,::2]; dlo=float(np.min(ends));dhi=float(np.max(ends))
            (slo,blo),(shi,bhi)=_gain_affines(dlo,dhi,cfg.k[r])
            event_lower=diff0+slo*d+blo
            event_upper=diff0+shi*d+bhi
        else:
            event_lower=event_upper=diff0
        intensity=xx3 if r==0 else yy3
        # R = U_t - F, so the UPPER gain bounds the LOWER residual.
        lower=lower-intensity*event_upper
        upper=upper-intensity*event_lower
    low_bound,_=_tensor_bernstein_range(lower)
    _,high_bound=_tensor_bernstein_range(upper)
    # Non-certified floating-point cushion. It covers common rounding noise,
    # but does NOT replace a directed-rounding proof for the full evaluation.
    cushion=2e-12*max(1.,float(np.max(np.abs(lower))),float(np.max(np.abs(upper))))
    return low_bound-cushion,high_bound+cushion


def certify_stopped_bernstein(h:HawkesHJB,history:np.ndarray, *,
                               subdiv:int=1, inventory:int=0,
                               exogenous_weighting:bool=True,
                               weight_mode:str='total')->Phase10DStats:
    """Full-domain real-arithmetic residual enclosure plus count weighting.

    Same theoretical stopped model as Phase 10C and same count-based bound,
    now with a coupled, shifted-grid-aligned Bernstein prism operator.
    """
    c=h.c;p=c.process;history=np.asarray(history,float)
    if c.boundary!='lower':raise ValueError('exact stopped continuation requires lower closure')
    if weight_mode not in ('total','multitype'):
        raise ValueError('weight_mode must be total or multitype')
    if not isinstance(subdiv,int) or not 1<=subdiv<=8:raise ValueError('subdiv must be in [1,8]')
    if not isinstance(inventory,int) or abs(inventory)>c.Q:raise ValueError('invalid initial inventory')
    if history.shape!=(c.steps+1,2*c.Q+1,c.nx,c.ny) or not np.all(np.isfinite(history)):
        raise ValueError('bad/nonfinite HJB history')
    term=-c.ell*c.q[:,None,None]**2*np.ones((1,c.nx,c.ny))
    if not np.allclose(history[0],term,atol=1e-12,rtol=0):
        raise ValueError('incorrect terminal data')
    # A jump landing exactly on an upper cap for a positive-duration no-event
    # baseline trajectory creates an isolated boundary-value branch. We do not
    # silently assign its inside value to the outside continuation branch.
    for r in (0,1):
        for dim in (0,1):
            if abs(c.caps[dim]-p.A[dim,r]-p.mu[dim])<5e-13:
                raise ValueError('degenerate jump-cap coincidence needs a separate boundary-face audit')
    started=time.monotonic(); dt=c.T/c.steps
    x_parts=[];y_parts=[]
    for i in range(c.nx-1):
        x_parts.append(_split_axis(h.x,h.x[i],h.x[i+1],p.A[0,:],subdiv))
    for j in range(c.ny-1):
        y_parts.append(_split_axis(h.y,h.y[j],h.y[j+1],p.A[1,:],subdiv))
    boxes=[(i,j,float(xs[si]),float(xs[si+1]),float(ys[sj]),float(ys[sj+1]))
           for i,xs in enumerate(x_parts) for j,ys in enumerate(y_parts)
           for si in range(len(xs)-1) for sj in range(len(ys)-1)]
    counts_per_time=len(boxes)*(2*c.Q+1)
    rowmax=np.max(p.A,axis=1)
    if exogenous_weighting:
        # Existing Phase 10B event-count envelope requires max column sum < 1.
        b=certify_continuous_exit(c)
        offspring=float(np.max(np.sum(p.A,axis=0)/p.beta))
        if weight_mode=='total':
            K=b.required_total_events or 1
        else:
            from .phase10d_multitype import precompute_tilts,table_tail
            ttable=precompute_tilts(p)
            rowtot=np.sum(p.A,axis=1)
            K=1+max([int(np.ceil((cap-mu)/a))
                     for cap,mu,a in zip(c.caps,p.mu,rowtot) if a>0] or [0])
    plus=[];minus=[];Eplus=Eminus=0.;maxraw=0.;done=0
    for step in range(c.steps):
        t0=step*dt;t1=(step+1)*dt;U=history[step:step+2]
        min_r=np.inf;max_r=-np.inf
        cellbounds=[]
        for i,j,xl,xh,yl,yh in boxes:
            cp=cm=0.
            for qi in range(2*c.Q+1):
                lo,hi=_prism_bernstein_bounds(U,h,i,j,xl,xh,yl,yh,t0,t1,qi)
                min_r=min(min_r,lo);max_r=max(max_r,hi)
                cp=max(cp,max(0.,hi));cm=max(cm,max(0.,-lo))
                done+=1
            if exogenous_weighting:
                cellbounds.append((xl,yl,cp,cm))
        plus.append(max(0.,max_r));minus.append(max(0.,-min_r));maxraw=max(maxraw,abs(max_r),abs(min_r))
        if exogenous_weighting:
            arr=np.asarray(cellbounds,float)
            mu=p.mu
            # No-arrival intensity remains exactly at its baseline, including
            # on the initial spatial grid edge; resolve its singleton prism.
            p0=m0=0.
            for qi in range(2*c.Q+1):
                lo,hi=_prism_bernstein_bounds(U,h,0,0,mu[0],mu[0],mu[1],mu[1],t0,t1,qi)
                p0=max(p0,0.,hi);m0=max(m0,0.,-lo)
            rplus=[p0];rminus=[m0]
            for n in range(1,K):
                if weight_mode=='total':
                    reach=mu+rowmax*n
                else:
                    reach=mu+np.sum(p.A,axis=1)*n
                mask=(arr[:,0]<=reach[0]+1e-12)&(arr[:,1]<=reach[1]+1e-12)
                rp=float(arr[mask,2].max()) if np.any(mask) else 0.
                rm=float(arr[mask,3].max()) if np.any(mask) else 0.
                rplus.append(max(rplus[-1],rp));rminus.append(max(rminus[-1],rm))
            rplus.append(max(rplus[-1],plus[-1]));rminus.append(max(rminus[-1],minus[-1]))
            a=(c.T-t0)*float(p.mu.sum())
            if weight_mode=='total':
                tails=[generalized_poisson_tail(a,offspring,n) for n in range(1,K+1)]
            else:
                physical_latest=c.T-t0
                tails=[min(generalized_poisson_tail(a,offspring,n),
                           table_tail(ttable,physical_latest,0,n)+
                           table_tail(ttable,physical_latest,1,n))
                       for n in range(1,K+1)]
            Eplus+=dt*(rplus[0]+sum((rplus[n]-rplus[n-1])*tails[n-1] for n in range(1,K+1)))
            Eminus+=dt*(rminus[0]+sum((rminus[n]-rminus[n-1])*tails[n-1] for n in range(1,K+1)))
    est=float(h.value_at_initial(history[-1],inventory=inventory))
    pos=dt*sum(plus);neg=dt*sum(minus)
    result=ResidualEnclosure(est,est-pos,est+neg,pos,neg,maxraw,np.asarray(plus),np.asarray(minus),
         'Bernstein-covered continuous stopped HJB with coupled shifted-jump residuals; floating endpoints not formally verified.',
         Eplus if exogenous_weighting else None,Eminus if exogenous_weighting else None)
    return Phase10DStats(result,done,counts_per_time,time.monotonic()-started,
                         'coupled-Bernstein + '+weight_mode+'-count envelope')
