"""Phase 10C: a-posteriori HJB residual envelopes for CONTINUOUS stopped control.

The intensity-space check uses interval enclosures of the residual over every
spacetime prism of a piecewise-linear-in-time, bilinear-in-space candidate.
It does not infer global validity from a finite sample of residual points.

The stopped control problem applies exact no-fill continuation
B(tau,q)=-(ell+risk*tau)*q^2 after the FIRST intensity cap exit.
For the event causing the exit, the maker's already posted quote may fill.
No drift can cross an upper cap for nonnegative Hawkes excitations started at
or above the baseline. The original unbounded problem differs by the
separately justified Phase 10B continuous stopping-loss inequality.

Analytical enclosure signs are guaranteed under exact real arithmetic. Floating
numerical evaluations here are NOT outward-rounded verified intervals.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from .hawkes_hjb import HawkesHJB
from .benchmarks import optimal_gain, poisson_inventory_rhs


@dataclass(frozen=True)
class ResidualEnclosure:
    initial_approximation: float
    continuous_stopped_lower: float
    continuous_stopped_upper: float
    lower_padding: float
    upper_padding: float
    max_residual_enclosure: float
    time_residual_plus: np.ndarray
    time_residual_minus: np.ndarray
    description: str
    exogenous_lower_padding: float | None = None
    exogenous_upper_padding: float | None = None


def _prod_interval(a:tuple[float,float], b:tuple[float,float])->tuple[float,float]:
    v=[a[0]*b[0],a[0]*b[1],a[1]*b[0],a[1]*b[1]]
    return min(v),max(v)


def _range_inside(V:np.ndarray,x:np.ndarray,y:np.ndarray,
                  box:tuple[float,float,float,float]):
    """Exact min/max of bilinear interpolant over subrectangle, at both time endpoints.

    A bilinear patch has extrema at corners. Intersect with all grid lines so
    each subrectangle is contained in one patch. Time interpolation is affine,
    hence extrema over a spacetime box occur at its temporal endpoints.
    """
    xl,xh,yl,yh=box
    if xl>xh or yl>yh:
        return None
    sx=np.r_[xl,x[(x>xl)&(x<xh)],xh]
    sy=np.r_[yl,y[(y>yl)&(y<yh)],yh]
    gx,gy=np.meshgrid(sx,sy,indexing='ij')
    X=gx.ravel();Y=gy.ravel()
    i=np.clip(np.searchsorted(x,X,side='right')-1,0,len(x)-2)
    j=np.clip(np.searchsorted(y,Y,side='right')-1,0,len(y)-2)
    a=(X-x[i])/(x[i+1]-x[i]);b=(Y-y[j])/(y[j+1]-y[j])
    values=(V[:,i,j]*(1-a)*(1-b)+V[:,i+1,j]*a*(1-b)
            +V[:,i,j+1]*(1-a)*b+V[:,i+1,j+1]*a*b)
    return float(values.min()),float(values.max())


def _continuation_range(V:np.ndarray,x:np.ndarray,y:np.ndarray, cfg,qix:int,
                        box:tuple[float,float,float,float], tlo:float,thi:float):
    xl,xh,yl,yh=box
    lower_x=max(xl,x[0]);upper_x=min(xh,x[-1]);lower_y=max(yl,y[0]);upper_y=min(yh,y[-1])
    vals=[]
    if lower_x<=upper_x and lower_y<=upper_y:
        out=_range_inside(V[:,qix],x,y,(lower_x,upper_x,lower_y,upper_y))
        if out is not None: vals.extend(out)
    # Intensity can cross the upper boundary *only by jump*; outside continuation is
    # the no-further-fills conditional expectation from first exit.
    overflow=xh>x[-1] or yh>y[-1] or xl<x[0] or yl<y[0]
    if overflow:
        q=float(qix-cfg.Q)
        vals.extend([-(cfg.ell+cfg.risk*tlo)*q*q,
                     -(cfg.ell+cfg.risk*thi)*q*q])
    if not vals: raise RuntimeError('invalid continuation bounding rectangle')
    return min(vals),max(vals)


def _prism_range(U:np.ndarray, h:HawkesHJB, i:int,j:int,
                 xxlo:float,xxhi:float,yylo:float,yyhi:float,
                 t0:float,t1:float, qi:int)->tuple[float,float]:
    c=h.c; dt=t1-t0
    x=h.x;y=h.y
    # All sub-boxes remain inside a single piecewise bilinear parent cell.
    def e(tidx,xv,yv):
        a=(xv-x[i])/(x[i+1]-x[i]);b=(yv-y[j])/(y[j+1]-y[j])
        Z=U[tidx,qi]
        return (Z[i,j]*(1-a)*(1-b)+Z[i+1,j]*a*(1-b)
                +Z[i,j+1]*(1-a)*b+Z[i+1,j+1]*a*b)
    corners=[(xv,yv) for xv in (xxlo,xxhi) for yv in (yylo,yyhi)]
    pre=[e(t,xv,yv) for t in (0,1) for xv,yv in corners]
    prelo=min(pre);prehi=max(pre)
    time_der=[(e(1,xv,yv)-e(0,xv,yv))/dt for xv,yv in corners]
    uder=(min(time_der),max(time_der))
    bx=(-c.process.beta*(xxhi-c.process.mu[0]),
        -c.process.beta*(xxlo-c.process.mu[0]))
    by=(-c.process.beta*(yyhi-c.process.mu[1]),
        -c.process.beta*(yylo-c.process.mu[1]))
    ux=[];uy=[]
    for ti in (0,1):
        for yv in (yylo,yyhi):
            ux.append((e(ti,x[i+1],yv)-e(ti,x[i],yv))/(x[i+1]-x[i]))
        for xv in (xxlo,xxhi):
            uy.append((e(ti,xv,y[j+1])-e(ti,xv,y[j]))/(y[j+1]-y[j]))
    dx=_prod_interval(bx,(min(ux),max(ux)))
    dy=_prod_interval(by,(min(uy),max(uy)))
    f_lo=dx[0]+dy[0]-c.risk*(qi-c.Q)**2
    f_hi=dx[1]+dy[1]-c.risk*(qi-c.Q)**2
    for r,dq in ((0,1),(1,-1)):
        a=c.process.A[:,r]
        pbox=(xxlo+a[0],xxhi+a[0],yylo+a[1],yyhi+a[1])
        qlo,qhi=_continuation_range(U,x,y,c,qi,pbox,t0,t1)
        eventlo=qlo-prehi;eventhi=qhi-prelo
        nextqi=qi+dq
        if 0<=nextqi<2*c.Q+1:
            nlo,nhi=_continuation_range(U,x,y,c,nextqi,pbox,t0,t1)
            dmin=nlo-qhi+dq*c.price_jumps[r]
            dmax=nhi-qlo+dq*c.price_jumps[r]
            eventlo+=optimal_gain(dmin,c.k[r]);eventhi+=optimal_gain(dmax,c.k[r])
        lam=(xxlo,xxhi) if r==0 else (yylo,yyhi)
        pl,ph=_prod_interval(lam,(eventlo,eventhi))
        f_lo+=pl;f_hi+=ph
    # r = derivative - continuous exact nonlocal HJB RHS.
    return uder[0]-f_hi, uder[1]-f_lo


def certify_stopped_hawkes(h:HawkesHJB, history:np.ndarray, *, subdiv:int=1,
                           initial=None,inventory:int=0,
                           exogenous_weighting:bool=False)->ResidualEnclosure:
    """Conservative full-domain residual enclosure for stopped continuous Hawkes control.

    Every time-intensity prism is enclosed via interval arithmetic with exact
    piecewise-bilinear range extrema (up to floating point evaluation).
    Tested policy/nonlinear HJB is bounded through Dynkin + dynamic programming;
    no viscosity smoothness of the exact value is required. The candidate is
    piecewise Lipschitz, which suffices for chain rule along deterministic drift.

    More subdivisions give tighter bounds at higher computational cost; this is
    not a proof about the *unbounded* HJB without the Phase 10B exit coupling.
    """
    c=h.c
    if c.boundary!='lower':
        raise ValueError('stopped control uses exact no-fill outside continuation (lower)')
    if exogenous_weighting and initial is not None and not np.allclose(initial,c.process.mu,atol=1e-12,rtol=0):
        raise ValueError('branching count weighting assumes lambda_initial=mu (empty Hawkes prehistory)')
    if not isinstance(subdiv,int) or subdiv<1 or subdiv>12:
        raise ValueError('subdiv must be integer in [1,12]')
    history=np.asarray(history,float)
    if history.shape!=(c.steps+1,2*c.Q+1,c.nx,c.ny):
        raise ValueError('bad history shape')
    if not np.all(np.isfinite(history)):
        raise ValueError('nonfinite history')
    terminal=-c.ell*c.q[:,None,None]**2*np.ones((1,c.nx,c.ny))
    if not np.allclose(history[0],terminal,atol=1e-12,rtol=0):
        raise ValueError('candidate must have exact terminal condition')
    dt=c.T/c.steps
    plus=[];minus=[];maxraw=0.
    eplus=eminus=0.0
    if exogenous_weighting:
        from .hawkes_tail_certificate import certify_continuous_exit,generalized_poisson_tail
        b=certify_continuous_exit(c)
        if b.required_total_events is None:
            K=1  # A=0: no intensity jumps and lambda always starts at mu.
        else: K=b.required_total_events
        rowmax=np.max(c.process.A,axis=1)
        offspring=float(np.max(np.sum(c.process.A,axis=0)/c.process.beta))
    for k in range(c.steps):
        t0=k*dt;t1=(k+1)*dt
        U=history[k:k+2]
        maxr=-np.inf;minr=np.inf
        cellbounds=[]
        for i in range(c.nx-1):
            xs=np.linspace(h.x[i],h.x[i+1],subdiv+1)
            for j in range(c.ny-1):
                ys=np.linspace(h.y[j],h.y[j+1],subdiv+1)
                for u in range(subdiv):
                    for v in range(subdiv):
                        for qi in range(2*c.Q+1):
                            lo,hi=_prism_range(U,h,i,j,xs[u],xs[u+1],ys[v],ys[v+1],t0,t1,qi)
                            minr=min(minr,lo);maxr=max(maxr,hi)
                            if exogenous_weighting:
                                cellbounds.append((xs[u],ys[v],max(0.,hi),max(0.,-lo)))
        plus.append(max(0.,maxr));minus.append(max(0.,-minr))
        if exogenous_weighting:
            arr=np.asarray(cellbounds,float)
            # If no events occur, lambda(t)=mu EXACTLY. Evaluate this singleton
            # over the entire time slab rather than using the first full cell.
            mu=c.process.mu
            r0lo=[];r0hi=[]
            for qi in range(2*c.Q+1):
                lo,hi=_prism_range(U,h,0,0,mu[0],mu[0],mu[1],mu[1],t0,t1,qi)
                r0lo.append(lo);r0hi.append(hi)
            rs_plus=[max(0.,max(r0hi))]
            rs_minus=[max(0.,-min(r0lo))]
            for n in range(1,K):
                reach=mu+rowmax*n
                mask=(arr[:,0] <= reach[0]+1e-12)&(arr[:,1]<=reach[1]+1e-12)
                rp=float(arr[mask,2].max()) if np.any(mask) else 0.0
                rm=float(arr[mask,3].max()) if np.any(mask) else 0.0
                rs_plus.append(max(rs_plus[-1],rp))
                rs_minus.append(max(rs_minus[-1],rm))
            rs_plus.append(max(rs_plus[-1],plus[-1]))
            rs_minus.append(max(rs_minus[-1],minus[-1]))
            physical_latest=c.T-t0
            immigrant_a=physical_latest*float(c.process.mu.sum())
            tail=[generalized_poisson_tail(immigrant_a,offspring,n) for n in range(1,K+1)]
            weighted_plus=rs_plus[0]+sum((rs_plus[n]-rs_plus[n-1])*tail[n-1] for n in range(1,K+1))
            weighted_minus=rs_minus[0]+sum((rs_minus[n]-rs_minus[n-1])*tail[n-1] for n in range(1,K+1))
            eplus+=dt*weighted_plus
            eminus+=dt*weighted_minus
        maxraw=max(maxraw,abs(minr),abs(maxr))
    lowerpad=dt*sum(plus)
    upperpad=dt*sum(minus)
    val=float(h.value_at_initial(history[-1],initial=initial,inventory=inventory))
    return ResidualEnclosure(val,val-lowerpad,val+upperpad,lowerpad,upperpad,maxraw,
                             np.asarray(plus),np.asarray(minus),
                             'True continuous HJB until first cap exit, with exact no-fill continuation after exit; NOT the unbounded HJB.',
                             eplus if exogenous_weighting else None,
                             eminus if exogenous_weighting else None)


def certify_poisson_ode(Q:int,T:float,mu:tuple[float,float],k:tuple[float,float],
                        ell:float,risk:float,history:np.ndarray, *, quadrature_subdiv:int=1,
                        price_jumps:tuple[float,float]=(0.,0.),inventory:int=0)->ResidualEnclosure:
    """Full continuous-time Poisson inventory HJB a-posteriori enclosure.

    The time-linear candidate's residual has a *known* Lipschitz modulus on
    each slab because G_k(d) is 1-Lipschitz. Midpoint Riemann integration with
    an analytic error allowance bounds each one-sided residual integral.
    No intensity truncation exists in this A=0 special case.
    """
    U=np.asarray(history,float)
    if U.ndim!=2 or U.shape[1] != 2*Q+1 or U.shape[0]<2:
        raise ValueError('wrong history shape')
    if quadrature_subdiv<1 or not isinstance(quadrature_subdiv,int):
        raise ValueError('invalid subdivision count')
    if any(x<0 for x in (*mu,ell,risk)) or min(k)<=0 or T<=0 or not np.all(np.isfinite([*mu,*k,ell,risk,T,*price_jumps])):
        raise ValueError('invalid parameters')
    if price_jumps[0]>0 or price_jumps[1]<0:
        raise ValueError('jump signs must be adverse (sell<=0,buy>=0)')
    if not isinstance(inventory,int) or abs(inventory)>Q:
        raise ValueError('inventory outside allowed range')
    qs=np.arange(-Q,Q+1)
    if not np.allclose(U[0],-ell*qs**2,atol=1e-12,rtol=0):
        raise ValueError('nonterminal candidate')
    def f(z):
        out=-risk*qs.astype(float)**2
        # Must not mutate z.
        if Q>0:
            out=out.copy()
            out[:-1]+=mu[0]*optimal_gain(z[1:]-z[:-1]+price_jumps[0],k[0])
            out[1:]+=mu[1]*optimal_gain(z[:-1]-z[1:]-price_jumps[1],k[1])
        return out
    dt=T/(len(U)-1)
    pos=neg=0.;pstats=[];nstats=[];rmax=0.
    for j in range(len(U)-1):
        slope=(U[j+1]-U[j])/dt
        # Each derivative |d/dt F_q| <= sum mu_r |slope_(q+dq)-slope_q|.
        C=np.zeros(len(qs))
        if Q:
            C[:-1]+=mu[0]*np.abs(slope[1:]-slope[:-1])
            C[1:]+=mu[1]*np.abs(slope[:-1]-slope[1:])
        cmax=float(C.max())
        pstep=nstep=0.
        for h in range(quadrature_subdiv):
            w=dt/quadrature_subdiv
            mid=(h+.5)/quadrature_subdiv
            midU=U[j]+mid*dt*slope
            res=slope-f(midU)
            pstep+=w*max(0.,float(res.max()))+cmax*w*w/4
            nstep+=w*max(0.,float(-res.min()))+cmax*w*w/4
            rmax=max(rmax,float(np.max(np.abs(res)))+cmax*w/2)
        pstats.append(pstep/dt);nstats.append(nstep/dt)
        pos+=pstep;neg+=nstep
    estimate=float(U[-1,inventory+Q]);return ResidualEnclosure(
        estimate,estimate-pos,estimate+neg,pos,neg,rmax,np.asarray(pstats),np.asarray(nstats),
        'Exact continuous Poisson inventory-control ODE; verified residual integration up to floating error.')

@dataclass(frozen=True)
class UnboundedControlEnclosure:
    """A *model-level* enclosure, combining separate proved inequalities."""
    stopped: ResidualEnclosure
    exit_value_allowance: float
    unbounded_lower: float
    unbounded_upper: float
    interpretation: str


def combine_with_exit_bound(stopped:ResidualEnclosure, continuous_exit_bound,
                            *, initial_at_baseline:bool=True)->UnboundedControlEnclosure:
    """Combine exact-model stopped HJB enclosure and analytic stopping-loss bound.

    Use ONLY when the Hawkes model/caps/horizon are identical in both and
    the starting intensity is mu. The caller must verify the matching input
    configuration (the two result types don't contain all model parameters).
    """
    if not initial_at_baseline or not np.isfinite(stopped.continuous_stopped_lower):
        raise ValueError('continuous-exit result requires lambda_0=mu and finite residual bounds')
    b=float(continuous_exit_bound.truncation_regret_upper)
    if b<0 or not np.isfinite(b): raise ValueError('invalid exit bound')
    return UnboundedControlEnclosure(
        stopped,b,stopped.continuous_stopped_lower,
        stopped.continuous_stopped_upper+b,
        'Exact unbounded continuous model, subject to identical model/cap inputs, '
        'empty Hawkes prehistory and column-sum branching condition; '
        'decimals are not outward-rounded machine certificates.')

@dataclass(frozen=True)
class FullModelCertificate:
    """Joint result with model/cap identity enforced by one HJBConfig input."""
    stopped: ResidualEnclosure
    continuous_exit_bound: object
    weighted_stopped_lower: float
    weighted_stopped_upper: float
    raw_unbounded_lower: float
    raw_unbounded_upper: float
    feasible_no_fill_lower: float
    risk_free_expected_spread_upper: float
    intersected_unbounded_lower: float
    intersected_unbounded_upper: float
    continuous_greedy_stopped_policy_regret_upper: float


def certify_full_continuous_model(h:HawkesHJB, history:np.ndarray, *,
                                  subdiv:int=1, inventory:int=0)->FullModelCertificate:
    """End-to-end continuous Hawkes value enclosure, at lambda(0)=mu.

    (i) A fully covered nonlocal residual bound for the exact stopped control;
    (ii) exogenous event-count weighting for the expected residual;
    (iii) the Phase 10B cluster domination to recover original unbounded flow;
    (iv) independent simple feasible-policy and risk-free spread bounds.

    All inequalities are mathematical under the declared model assumptions,
    but their decimal implementations use ordinary floating-point arithmetic.
    """
    from .hawkes_tail_certificate import certify_continuous_exit
    from .benchmarks import risk_neutral_reference
    c=h.c
    if not isinstance(inventory,int) or abs(inventory)>c.Q:
        raise ValueError('invalid initial inventory')
    stopped=certify_stopped_hawkes(h,history,subdiv=subdiv,inventory=inventory,
                                   exogenous_weighting=True)
    exitb=certify_continuous_exit(c)
    lo=stopped.initial_approximation-stopped.exogenous_lower_padding
    up=stopped.initial_approximation+stopped.exogenous_upper_padding
    raw_upper=up+exitb.truncation_regret_upper
    feasible=-(c.ell+c.risk*c.T)*inventory**2
    analytic_upper=risk_neutral_reference(c.process,c.T,k=c.k,initial=c.process.mu)
    # Sup-reward upper: expected counts times maximum quote revenue/arrival,
    # because adverse jump costs and inventory penalties are nonpositive.
    final_lower=max(lo,feasible)
    final_upper=min(raw_upper,analytic_upper)
    if final_lower>final_upper+1e-9:
        raise ArithmeticError('incompatible residual/tail/analytic bounds; check method')
    return FullModelCertificate(stopped,exitb,lo,up,lo,raw_upper,feasible,
                                analytic_upper,final_lower,final_upper,
                                stopped.exogenous_lower_padding+
                                stopped.exogenous_upper_padding+
                                exitb.truncation_regret_upper)
