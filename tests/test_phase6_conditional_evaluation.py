"""Independent finite-event/tree checks of the Rao--Blackwell Phase 6 evaluator."""
from itertools import product
import numpy as np
import pytest
from hawkes_mm.process import HawkesParameters, EventPath
from hawkes_mm.adverse_selection import fixed_adverse_policy, exact_intensity_integral_segment
from hawkes_mm.conditional_evaluation import conditional_policy_evaluation, paired_conditional_summary

P = HawkesParameters([1.05, .90], [[.48, .13], [.10, .42]], 1.30)
JUMPS = (-.34, +.30)


def independent_binary_tree(path, T=1.4, Q=1, k=(2.1, 2.2), offsets=(.41, .45), ell=.09, risk=.038):
    """Enumerate all 2**n fill sequences, including price compensator per path.

    This implementation does not use the conditional evaluator's inventory
    probability recursion and is deliberately limited to small event histories.
    """
    result = 0.0
    for bits in product((0, 1), repeat=len(path.times)):
        lam = P.mu.copy()
        q = 0
        last = 0.0
        payoff = 0.0
        probability = 1.0
        for bit, t, mark in zip(bits, path.times, path.marks):
            dt = t - last
            payoff -= risk * q*q * dt
            payoff -= q * float(exact_intensity_integral_segment(lam, P, dt) @ JUMPS)
            lam = P.intensity_after_decay(lam, dt)
            dq = 1 if mark == 0 else -1
            payoff += q * JUMPS[mark]
            if abs(q+dq) <= Q:
                pi = np.exp(-k[mark]*offsets[mark])
                probability *= pi if bit else 1-pi
                if bit:
                    payoff += offsets[mark] + dq*JUMPS[mark]
                    q += dq
            elif bit:
                probability = 0.0
            lam += P.A[:,mark]
            last = float(t)
        payoff -= risk*q*q*(T-last)
        payoff -= q*float(exact_intensity_integral_segment(lam,P,T-last)@JUMPS)
        payoff -= ell*q*q
        result += probability*payoff
    return result


def conditional(path, Q=1):
    return conditional_policy_evaluation(P,[fixed_adverse_policy('fixed',(.41,.45))],[path],
        T=1.4,Q=Q,k=(2.1,2.2),ell=.09,risk=.038,true_jumps=JUMPS)['fixed']


def test_zero_events():
    out=conditional(EventPath([],[],1.4))
    assert out['reward'][0] == 0
    assert out['mean_fills'][0] == 0


@pytest.mark.parametrize('times,marks',[
    ([.45],[0]),
    ([.29,.71],[0,1]),
    ([.1,.23,.60],[0,0,1]),
    ([.13,.42,.86,1.1],[1,0,0,1]),
])
def test_small_paths_against_all_binary_fill_outcomes(times,marks):
    path=EventPath(times, marks, 1.4)
    out=conditional(path)
    expected=independent_binary_tree(path)
    assert out['reward'][0] == pytest.approx(expected, abs=2e-14)


def test_no_inventory_possible():
    path=EventPath([.2,.7,1.1],[1,0,1],1.4)
    out=conditional(path,Q=0)
    assert out['reward'][0] == 0
    assert out['mean_fills'][0] == 0


def test_does_not_use_simulator_hidden_true_intensities():
    t=[.25,.62,1.2];r=[0,1,0]
    a=EventPath(t,r,1.4,np.zeros((3,2)))
    b=EventPath(t,r,1.4,np.full((3,2),100000.))
    assert conditional(a)['reward'][0] == conditional(b)['reward'][0]


def test_rejects_wrong_policy_objective_and_mismatched_horizon():
    with pytest.raises(ValueError):
        conditional_policy_evaluation(P,[fixed_adverse_policy('x',(.3,.3))],
          [EventPath([],[],1.3)],T=1.4,Q=1,k=(2.1,2.2),ell=.09,risk=.038,true_jumps=JUMPS)


def test_paired_summary_identical_reference_zero_regret():
    r={'a':{'reward':np.array([.1,.2,.4])},'b':{'reward':np.array([.1,.2,.4])}}
    s=paired_conditional_summary(r,'a')
    assert s['b']['paired_se'] == 0
    assert s['b']['matched_minus_comparator'] == 0


def test_inventory_dependent_hawkes_policy_against_explicit_branch_tree():
    from hawkes_mm.hawkes_hjb import HJBConfig, HawkesHJB
    from hawkes_mm.adverse_selection import hawkes_adverse_policy
    from hawkes_mm.evaluation import hawkes_quote
    from hawkes_mm.simulation import pre_event_intensities
    T=1.4;Q=1;k=(2.1,2.2);ell=.09;risk=.038
    grid=HawkesHJB(HJBConfig(P,T,Q,k,ell,risk,9,9,(5.,5.),100,'lower',JUMPS))
    policy=hawkes_adverse_policy('adaptive',grid)
    path=EventPath([.2,.57,1.21],[1,0,0],T)
    rb=conditional_policy_evaluation(P,[policy],[path],T=T,Q=Q,k=k,ell=ell,risk=risk,
                                     true_jumps=JUMPS)['adaptive']
    pre=pre_event_intensities(path,P)
    result=0.0;int_q2=0.0;expected_fills=0.0
    for bits in product((0,1),repeat=len(path.times)):
        q=0;last=0.;lam=P.mu.copy();w=1.;pay=0.;used_q2=0.;nfill=0
        for i,(t,mark,bit) in enumerate(zip(path.times,path.marks,bits)):
            dt=float(t-last)
            pay-=risk*q*q*dt
            used_q2+=q*q*dt
            pay-=q*float(exact_intensity_integral_segment(lam,P,dt)@JUMPS)
            lam=P.intensity_after_decay(lam,dt)
            dq=1 if mark==0 else -1
            pay+=q*JUMPS[mark]
            if abs(q+dq)<=Q:
                delta,_=hawkes_quote(grid,policy.history,T-float(t),q,mark,pre[i])
                pi=np.exp(-k[mark]*delta)
                w*=pi if bit else 1-pi
                if bit:
                    pay+=delta+dq*JUMPS[mark]
                    q+=dq
                    nfill+=1
            elif bit:
                w=0.0
            lam=lam+P.A[:,mark]
            last=float(t)
        dt=T-last
        pay-=risk*q*q*dt
        used_q2+=q*q*dt
        pay-=q*float(exact_intensity_integral_segment(lam,P,dt)@JUMPS)
        pay-=ell*q*q
        result+=w*pay
        int_q2+=w*used_q2
        expected_fills+=w*nfill
    assert rb['reward'][0]==pytest.approx(result,abs=2e-13)
    assert rb['mean_inventory_time_integral'][0]==pytest.approx(int_q2,abs=2e-13)
    assert rb['mean_fills'][0]==pytest.approx(expected_fills,abs=2e-13)
