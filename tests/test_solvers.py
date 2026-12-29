import numpy as np
import pytest
from scipy import sparse
from rp_v.solvers import solve_deterministic, solve_published_euler
from rp_v.initialisation import build_deterministic_initial_state

@pytest.mark.parametrize('method',['RK45','DOP853','Radau','BDF'])
def test_recovery(method):
    t=np.linspace(0,20,101); y=build_deterministic_initial_state(3,[0],[2])
    r=solve_deterministic(sparse.csr_matrix((3,3)),y,t,method=method,store_nodes=True)
    np.testing.assert_allclose(r['I'],np.exp(-.1*t)/3,atol=2e-8)
    np.testing.assert_allclose(r['Z'],1/3,atol=1e-12)
    assert r['mass_error']<1e-8 and not r['horizon_complete']

@pytest.mark.parametrize('vaccinated',[[],[0,1,2]])
def test_disease_free(vaccinated):
    y=build_deterministic_initial_state(3,[],vaccinated)
    r=solve_deterministic(np.ones((3,3))-np.eye(3),y,[0,10])
    assert np.all(r['I']==0) and np.all(r['Z']==0) and r['horizon_complete']

def test_historical():
    B=np.array([[0,8.],[8.,0]]); t=np.linspace(0,2,11); y=build_deterministic_initial_state(2,[0]); x=np.stack([y[k] for k in ('S','I','R')]); expected=[x.copy()]
    for _ in t[1:]:
        S,I,R=x; lam=B@I; x=np.clip(x+.2*np.stack([-S*lam,S*lam-.1*I,.1*I]),0,1); x=x/(x.sum(axis=0)+1e-12); expected.append(x.copy())
    r=solve_published_euler(B,y,t,store_nodes=True)
    np.testing.assert_allclose(r['node_states'],expected,atol=1e-14)

def test_convergence():
    B=np.array([[0,2.],[2.,0]]); y=build_deterministic_initial_state(2,[0]); t=np.linspace(0,20,101)
    a=solve_deterministic(B,y,t); b=solve_deterministic(B,y,t,method='Radau',rtol=1e-10,atol=1e-13)
    np.testing.assert_allclose(a['Z'],b['Z'],atol=1e-8); assert np.min(np.diff(a['Z']))>=-1e-9

@pytest.mark.parametrize('B,t,gamma',[(np.eye(2),[0,0],.1),(np.eye(2),[0,1],-1),(np.array([[0,-1],[0,0]]),[0,1],.1)])
def test_invalid(B,t,gamma):
    with pytest.raises(ValueError): solve_deterministic(B,build_deterministic_initial_state(2,[0]),t,gamma)

def test_stiff():
    y=build_deterministic_initial_state(2,[0]); r=solve_deterministic([[0,1e6],[1e6,0]],y,[0,.01,1],method='Radau'); assert r['Z'][-1]>.999
