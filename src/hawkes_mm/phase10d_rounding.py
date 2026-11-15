"""Independent directed-rounding audit of Phase 10D's scalar execution gain.

This checks *one part* of the continuous-HJB residual calculation: convex
G_k(d)=max_{delta>=0}e^{-k delta}(delta+d). Its convex tangent is made
rounding-safe from below; a secant with outward rounded endpoint values
is made rounding-safe from above. All inputs are the EXACT binary values
of Python float inputs. Decimal exponential is correctly rounded to nearest;
we expand by a decimal ULP to enclose the mathematical exp, and use directed
arithmetic for interval products and quotients.

This is NOT an end-to-end verified certificate for all HJB residual cells;
other operations and the Hawkes branching tail solver remain IEEE floats.
"""
from __future__ import annotations
from dataclasses import dataclass
from decimal import (Decimal,Context,localcontext,ROUND_FLOOR,ROUND_CEILING,
                     ROUND_HALF_EVEN)
import math
import numpy as np

PREC=110


def _binary(x:float)->Decimal:
    if not math.isfinite(float(x)):raise ValueError('finite float required')
    return Decimal.from_float(float(x))


def _op(a:Decimal,b:Decimal,op:str,upper:bool)->Decimal:
    with localcontext(Context(prec=PREC,rounding=ROUND_CEILING if upper else ROUND_FLOOR)):
        if op=='+':return a+b
        if op=='-':return a-b
        if op=='*':return a*b
        if op=='/':return a/b
        raise ValueError(op)


def _exp_lo_hi(xlo:Decimal,xhi:Decimal)->tuple[Decimal,Decimal]:
    with localcontext(Context(prec=PREC,rounding=ROUND_HALF_EVEN)) as context:
        lo=xlo.exp().next_minus(context)
        hi=xhi.exp().next_plus(context)
    return lo,hi


def _G_interval(x:Decimal,k:Decimal)->tuple[Decimal,Decimal]:
    # x,k are EXACT decimal representations of the binary float inputs.
    # The branch condition is exact (Decimal has arbitrary precision here).
    with localcontext(Context(prec=200,rounding=ROUND_HALF_EVEN)):
        c=k*x
    if c>=1:return x,x
    zl=_op(_op(k,x,'*',False),Decimal(1),'-',False)
    zh=_op(_op(k,x,'*',True),Decimal(1),'-',True)
    el,eh=_exp_lo_hi(zl,zh)
    return _op(el,k,'/',False),_op(eh,k,'/',True)


def _p_interval(x:Decimal,k:Decimal)->tuple[Decimal,Decimal]:
    with localcontext(Context(prec=200,rounding=ROUND_HALF_EVEN)):
        c=k*x
    if c>=1:return Decimal(1),Decimal(1)
    zl=_op(_op(k,x,'*',False),Decimal(1),'-',False)
    zh=_op(_op(k,x,'*',True),Decimal(1),'-',True)
    return _exp_lo_hi(zl,zh)


def _float_outward(x:Decimal,upper:bool)->float:
    y=float(x)
    exact=_binary(y)
    if upper and exact<x:y=np.nextafter(y,np.inf)
    if not upper and exact>x:y=np.nextafter(y,-np.inf)
    return float(y)


@dataclass(frozen=True)
class RoundedGainAffine:
    lower_slope:float
    lower_intercept:float
    upper_slope:float
    upper_intercept:float
    decimal_precision:int
    interpretation:str


def rounded_gain_affines(dlo:float,dhi:float,k:float)->RoundedGainAffine:
    """Outward-rounded scalar affine support in the exact-input-float model.

    For all d in [dlo,dhi] (interpreted as exact stored floats):
      lower_slope*d+lower_intercept <= G_k(d)
      G_k(d) <= upper_slope*d+upper_intercept,
    under correct Decimal directed arithmetic and exponential rounding.
    """
    if not (math.isfinite(dlo) and math.isfinite(dhi) and math.isfinite(k) and
            dlo<=dhi and k>0):raise ValueError('finite dlo<=dhi, k>0 required')
    left=_binary(dlo);right=_binary(dhi);kk=_binary(k)
    with localcontext(Context(prec=200,rounding=ROUND_HALF_EVEN)):
        mid=(left+right)/2
    plo,phi=_p_interval(mid,kk)
    # Slope may be any representable binary float; compensate its difference
    # from the true derivative when constructing the tangent intercept.
    with localcontext(Context(prec=200,rounding=ROUND_HALF_EVEN)):
        desired=(plo+phi)/2
    sl=float(desired);sl_d=_binary(sl)
    gmidlo,_=_G_interval(mid,kk)
    with localcontext(Context(prec=200,rounding=ROUND_HALF_EVEN)):
        maxs=max(abs(sl_d-plo),abs(sl_d-phi))
        radius=max(mid-left,right-mid)
    sprod=_op(sl_d,mid,'*',True)
    err=_op(maxs,radius,'*',True)
    blo=_op(_op(gmidlo,sprod,'-',False),err,'-',False)
    blo_float=_float_outward(blo,False)
    # The actual secant between the two true G values majorises convex G.
    # A line above both outward-enclosed endpoint values majorises that
    # secant on the complete interval, regardless of its stored slope.
    gl_hi=_G_interval(left,kk)[1]
    gh_hi=_G_interval(right,kk)[1]
    with localcontext(Context(prec=200,rounding=ROUND_HALF_EVEN)):
        ratio=(gh_hi-gl_hi)/(right-left) if right>left else (plo+phi)/2
    su=float(ratio);su_d=_binary(su)
    intercept=max(_op(gl_hi,_op(su_d,left,'*',False),'-',True),
                  _op(gh_hi,_op(su_d,right,'*',False),'-',True))
    upper_float=_float_outward(intercept,True)
    return RoundedGainAffine(sl,blo_float,su,upper_float,PREC,
       'Directed scalar gain envelope only; full residual and tails not outward-certified.')
