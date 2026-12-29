import numpy as np
import pytest
from rp_v.solvers import solve_stochastic
from rp_v.initialisation import build_stochastic_initial_state, make_step4_rng


def run(B, exposures=(0,), vaccinated=(), gamma=.1, seed=0, t=None):
    n=len(B)
    return solve_stochastic(B,build_stochastic_initial_state(n,exposures,vaccinated),np.arange(101) if t is None else t,gamma,
        transmission_rng=make_step4_rng(2,'BA',0,seed,'stochastic_transmission'),recovery_rng=make_step4_rng(2,'BA',0,seed,'stochastic_recovery'),store_nodes=True)

@pytest.mark.parametrize('vaccinated',[(),(1,),(0,1,2)])
def test_conservation(vaccinated):
    r=run(np.ones((3,3))-np.eye(3),vaccinated=vaccinated)
    assert np.all(r['counts'].sum(axis=1)==3)
    assert np.all(np.diff(r['counts'][:,0])<=0)
    assert np.all(np.diff(r['counts'][:,2])>=0)
    assert np.all(np.diff(r['Z'])>=0)
    assert np.all(r['node_states'][:,list(vaccinated)]==2)

@pytest.mark.parametrize('seed',[0,1,2])
def test_reproducible(seed):
    B=np.ones((4,4))-np.eye(4)
    assert np.array_equal(run(B,seed=seed)['node_states'],run(B,seed=seed)['node_states'])

def test_zero_transmission():
    r=run(np.zeros((3,3)),vaccinated=(1,))
    assert np.all(r['Z']==1/3)
    assert r['horizon_complete']

def test_synchronous():
    B=np.array([[0,1e6,0],[1e6,0,1e6],[0,1e6,0]])
    r=run(B,gamma=1e6,t=[0,1,2])
    assert np.array_equal(r['node_states'],[[1,0,0],[2,1,0],[2,2,1]])
    assert not r['horizon_complete']

def test_no_recovery():
    r=run(np.zeros((3,3)),gamma=0)
    assert np.all(r['I']==1/3) and r['extinction_time'] is None

def test_blocked():
    r=run(np.ones((3,3)),vaccinated=(0,))
    assert r['extinction_time']==0 and np.all(r['Z']==0)

@pytest.mark.parametrize('B,t,gamma',[(np.array([[0,-1],[1,0]]),[0,1],.1),(np.zeros((2,2)),[0,0],.1),(np.zeros((2,2)),[0,1],-1)])
def test_invalid(B,t,gamma):
    with pytest.raises(ValueError): run(B,t=t,gamma=gamma)

def test_probability():
    # One-step infection frequency against exact hazard, independent replicates.
    B=np.array([[0,.4],[.4,0]])
    observed=np.mean([run(B,seed=i,gamma=0,t=[0,1])['Z'][-1]==1 for i in range(1000)])
    assert abs(observed-(-np.expm1(-.4)))<.06
