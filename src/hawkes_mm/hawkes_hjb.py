"""Monotone, time-to-maturity nonlocal HJB for exogenous 2-mark Hawkes flow.

Wealth objective: expected cash+q*S minus terminal ell*q**2 and running
risk*q**2; S martingale independent of market orders (no adverse selection).
The market order event occurs whether or not our quote fills. Optional
compensated mark-to-market price jumps j_r (sell <=0, buy >=0) produce a
fill-adverse-selection shift dq*j_r in the Bellman gain. The predictable
price compensator cancels the pre-existing inventory q*j_r in expectation. A market sell
(mark 0) can fill our BID, increasing q; a market buy (mark 1) can fill ASK,
decreasing q. Conditional fill probability exp(-k*delta), delta>=0.

Semi-Lagrangian drift-exact, event-explicit time update is a first-order
monotone Bellman approximation if dt*max(lambda_b+lambda_a)<=1. Bilinear
interpolation uses nonnegative weights. Excursions outside the finite rectangle
use EXPLICIT lower/upper continuation envelopes, never silent clamping.
These two discretisations are not claimed as exact continuous HJB bounds
without additional consistency/verification analysis.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy.linalg import expm
from .process import HawkesParameters
from .benchmarks import optimal_gain, optimal_quote, poisson_hjb_reference


@dataclass(frozen=True)
class HJBConfig:
    process: HawkesParameters
    T: float
    Q: int
    k: tuple[float,float]
    ell: float
    risk: float
    nx: int
    ny: int
    caps: tuple[float,float]
    steps: int
    boundary: str = 'lower'
    price_jumps: tuple[float,float] = (0.0,0.0)

    def __post_init__(self):
        p=self.process
        if self.T<=0 or self.Q < 0 or self.nx < 2 or self.ny < 2 or self.steps < 1:
            raise ValueError('positive horizon, >=2 intensity nodes, valid inventory/steps')
        if self.ell<0 or self.risk<0 or len(self.k)!=2 or min(self.k)<=0:
            raise ValueError('nonnegative penalty, positive fill-sensitivity')
        if len(self.caps)!=2 or any(c<=b for c,b in zip(self.caps,p.mu)):
            raise ValueError('caps must exceed baseline intensities')
        if self.boundary not in ('lower','upper'):
            raise ValueError('boundary must be lower or upper')
        if len(self.price_jumps)!=2 or not np.all(np.isfinite(self.price_jumps)):
            raise ValueError('two finite price-jump coefficients required')
        if self.price_jumps[0]>0 or self.price_jumps[1]<0:
            raise ValueError('market sell jump must be <=0 and market buy >=0')
        if not np.all(np.isfinite([self.T,self.ell,self.risk,*self.k,*self.caps])):
            raise ValueError('nonfinite parameter')
        dt=self.T/self.steps
        if dt * sum(self.caps) > 1 + 1e-14:
            raise ValueError('CFL violated: dt*(cap_b + cap_a) must be <=1')

    @property
    def x(self):
        return np.linspace(self.process.mu[0],self.caps[0],self.nx)

    @property
    def y(self):
        return np.linspace(self.process.mu[1],self.caps[1],self.ny)

    @property
    def q(self):
        return np.arange(-self.Q,self.Q+1)


@dataclass(frozen=True)
class _Stencil:
    i0: np.ndarray
    j0: np.ndarray
    wx: np.ndarray
    wy: np.ndarray
    overflow: np.ndarray
    coords: np.ndarray

    @classmethod
    def build(cls,x,y,coords):
        coords=np.asarray(coords,dtype=float)
        tol=5e-12
        outside=(coords[...,0]<x[0]-tol)|(coords[...,0]>x[-1]+tol)| (coords[...,1]<y[0]-tol)|(coords[...,1]>y[-1]+tol)
        i0=np.clip(np.searchsorted(x,coords[...,0],side='right')-1,0,len(x)-2)
        j0=np.clip(np.searchsorted(y,coords[...,1],side='right')-1,0,len(y)-2)
        wx=np.clip((coords[...,0]-x[i0])/(x[i0+1]-x[i0]),0,1)
        wy=np.clip((coords[...,1]-y[j0])/(y[j0+1]-y[j0]),0,1)
        return cls(i0,j0,wx,wy,outside,coords)

    def apply(self,V,boundary_vals):
        a,b=self.wx,self.wy
        out=(V[:,self.i0,self.j0]*(1-a)*(1-b)+V[:,self.i0+1,self.j0]*a*(1-b)+
             V[:,self.i0,self.j0+1]*(1-a)*b+V[:,self.i0+1,self.j0+1]*a*b)
        if np.any(self.overflow):
            out[:,self.overflow]=boundary_vals[:,self.overflow]
        return out


class HawkesHJB:
    """Build once; solve both lower- and upper-tail conventions independently."""
    def __init__(self,config:HJBConfig):
        self.c=config
        self.x=config.x; self.y=config.y
        xx,yy=np.meshgrid(self.x,self.y,indexing='ij')
        self.lam=np.stack((xx,yy),axis=-1)
        dt=config.T/config.steps
        p=config.process
        decay=p.mu+(self.lam-p.mu)*np.exp(-p.beta*dt)
        self.stencils=[_Stencil.build(self.x,self.y,decay)]
        for r in range(2):
            self.stencils.append(_Stencil.build(self.x,self.y,decay+p.A[:,r]))
        self.overflow_count=sum(int(np.sum(s.overflow)) for s in self.stencils[1:])
        self._B=p.A-p.beta*np.eye(2)
        self._bar=p.stationary_mean

    def _outside(self,points,tau,kind):
        """Outside values at remaining time tau, in q x nx x ny order."""
        c=self.c
        qs=c.q[:,None,None].astype(float)
        if kind=='lower':
            return np.broadcast_to(-(c.ell+c.risk*tau)*qs**2,(len(c.q),c.nx,c.ny)).copy()
        # Unconstrained/risk-neutral expected spread revenue is an upper bound.
        p=c.process
        k=np.asarray(c.k)
        if tau==0:
            gain=np.zeros(points.shape[:-1])
        else:
            F=np.linalg.solve(self._B,expm(self._B*tau)-np.eye(2))
            counts=tau*self._bar+np.einsum('ij,...j->...i',F,points-self._bar)
            gain=counts @ (1/(np.e*k))
        return np.broadcast_to(gain,(len(c.q),c.nx,c.ny)).copy()

    def step(self,V,tau):
        c=self.c; dt=c.T/c.steps
        V=np.asarray(V,float)
        if V.shape!=(len(c.q),c.nx,c.ny):
            raise ValueError('incorrect value tensor shape')
        # V is the result at time-to-maturity tau; dt produces result at tau+dt.
        V0=self.stencils[0].apply(V,self._outside(self.stencils[0].coords,tau,c.boundary))
        nextV=(1-dt*(self.lam[...,0]+self.lam[...,1]))[None,:,:]*V0
        for r in range(2):
            s=self.stencils[r+1]
            post=s.apply(V,self._outside(s.coords,tau,c.boundary))
            event=post.copy() # Every order updates intensity, including non-fills.
            if r==0 and c.Q>0:
                d=post[1:]-post[:-1] + c.price_jumps[0]
                event[:-1]+=optimal_gain(d,c.k[0])
            elif r==1 and c.Q>0:
                d=post[:-1]-post[1:] - c.price_jumps[1]
                event[1:]+=optimal_gain(d,c.k[1])
            nextV+=dt*self.lam[...,r][None,:,:]*event
        nextV-=dt*c.risk*c.q[:,None,None]**2
        return nextV

    def solve(self,record=False):
        c=self.c
        V=-c.ell*c.q[:,None,None].astype(float)**2 *np.ones((1,c.nx,c.ny))
        snapshots=[V.copy()] if record else None
        for j in range(c.steps):
            V=self.step(V,j*c.T/c.steps)
            if record:
                snapshots.append(V.copy())
        return (V,np.stack(snapshots)) if record else V

    def quote_surfaces(self,history,index):
        """Compute controls using the CONTINUATION VALUE at tau_index.

        This is the policy for one transition from tau_index to tau_index+dt,
        after deterministic drift and an exogenous order arrival.
        """
        c=self.c; tau=index*c.T/c.steps
        V=np.asarray(history[index])
        bid=np.full(V.shape,np.nan); ask=np.full(V.shape,np.nan)
        for r in range(2):
            s=self.stencils[r+1]
            post=s.apply(V,self._outside(s.coords,tau,c.boundary))
            if r==0 and c.Q>0:
                bid[:-1]=optimal_quote(post[1:]-post[:-1]+c.price_jumps[0],c.k[0])
            elif r==1 and c.Q>0:
                ask[1:]=optimal_quote(post[:-1]-post[1:]-c.price_jumps[1],c.k[1])
        return bid,ask

    def value_at_initial(self,V,initial=None,inventory=0,tau=None):
        initial=self.c.process.mu if initial is None else np.asarray(initial,float)
        if inventory not in self.c.q:
            raise ValueError('Inventory outside limits')
        coords=np.broadcast_to(initial,(self.c.nx,self.c.ny,2))
        s=_Stencil.build(self.x,self.y,coords)
        if np.any(s.overflow):
            raise ValueError('Initial intensity outside domain')
        return float(s.apply(np.asarray(V),np.zeros_like(V))[int(inventory+self.c.Q),0,0])
