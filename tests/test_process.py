import numpy as np
import pytest
from hawkes_mm.process import HawkesParameters, EventPath
from hawkes_mm.simulation import simulate_ogata, simulate_branching, pre_event_intensities


def sample():
    return HawkesParameters([0.6,0.4],[[0.27,0.08],[0.06,0.23]],1.3)


def test_column_excitation_convention():
    p=HawkesParameters([1,2],[[0.3,0.1],[0.2,0.4]],1)
    path=EventPath([0.25,0.75],[0,1],1)
    pre=pre_event_intensities(path,p)
    np.testing.assert_allclose(pre[0],p.mu,atol=1e-14)
    np.testing.assert_allclose(pre[1],p.mu+p.A[:,0]*np.exp(-0.5),atol=1e-14)


@pytest.mark.parametrize('A',[[[1,0],[0,0]],[[.5,.5],[.5,.5]]])
def test_reject_nonstationary(A):
    with pytest.raises(ValueError): HawkesParameters([.5,.5],A,1.0)


@pytest.mark.parametrize('mu,A,beta', [([-0.1,0.2],[[0,0],[0,0]],1), ([0.2,0.2],[[-.1,0],[0,0]],1),([0,0],[[0,0],[0,0]],0)])
def test_reject_invalid_parameters(mu,A,beta):
    with pytest.raises(ValueError):HawkesParameters(mu,A,beta)


def test_immutable_parameter_arrays():
    p=sample()
    with pytest.raises(ValueError): p.mu[0]=0
    with pytest.raises(ValueError): p.A[0,0]=0


@pytest.mark.parametrize('simulator',[simulate_ogata,simulate_branching])
def test_path_validity_and_determinism(simulator):
    p=sample()
    path=simulator(p,20,123)
    copy=simulator(p,20,123)
    assert np.array_equal(path.times,copy.times)
    assert np.array_equal(path.marks,copy.marks)
    assert np.all(np.diff(path.times)>0)
    assert np.all(path.pre_intensities>=p.mu)
    np.testing.assert_allclose(path.pre_intensities,pre_event_intensities(path,p),atol=1e-12)


def test_no_arrivals_simulators():
    p=HawkesParameters([0,0],np.zeros((2,2)),1)
    assert len(simulate_ogata(p,10,0).times)==0
    assert len(simulate_branching(p,10,0).times)==0


def test_ogata_custom_initial_changes_pre_event():
    p=sample()
    path=simulate_ogata(p,12,0,initial=[2.,1.])
    np.testing.assert_allclose(path.pre_intensities,pre_event_intensities(path,p,[2.,1.]))


def test_invalid_path_mark_and_order():
    with pytest.raises(ValueError):EventPath([2,1],[0,1],3)
    with pytest.raises(ValueError):EventPath([1],[2],3)
