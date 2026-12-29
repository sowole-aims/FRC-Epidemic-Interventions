import networkx as nx
import numpy as np
import pandas as pd
import pytest
from scipy import sparse
from rp_v.networks import build_network_index, load_network
from rp_v.features import compute_structural_features, build_intervention_rankings
from rp_v.empirical import compute_empirical_features, build_empirical_rankings
from rp_v.transmission import get_transmission_matrix
from rp_v.initialisation import generate_common_exposure_set, build_deterministic_initial_state, build_stochastic_initial_state
from rp_v.interventions import get_intervention_ranking, select_targets, calculate_vaccination_budget
from rp_v.storage import PersistentCache, graph_cache_identity

@pytest.fixture(scope='module', params=['ER','WS','BA','PLC'])
def synthetic(request):
    g=load_network(request.param,0)
    return request.param,g,compute_structural_features(g,request.param)

def check_alignment(g,f,B,p):
    idx=build_network_index(g); e=idx['edge_index']; n=len(g)
    np.testing.assert_array_equal(f['nodes'].Node,idx['nodes'])
    np.testing.assert_array_equal(f['nodes'].Node_Index,np.arange(n))
    np.testing.assert_array_equal(f['edges'].Edge_Index,np.arange(len(e)))
    np.testing.assert_array_equal(f['edges'][['Source_Index','Target_Index']],e)
    np.testing.assert_array_equal(f['edges'][['Source','Target']],np.asarray(idx['edges']).reshape(-1,2))
    assert sparse.isspmatrix_csr(B) and B.shape==(n,n)
    assert (B-B.T).nnz==0 and not B.diagonal().any()
    assert np.isfinite(B.data).all() and (B.data>=0).all()
    assert B.nnz==2*len(e)
    np.testing.assert_allclose(np.asarray(B[e[:,0],e[:,1]]).ravel(),.3*p['dimensionless_intensity'])

def test_synthetic_alignment(synthetic):
    family,g,f=synthetic
    B,p=get_transmission_matrix(g,'FRC',features=f,return_metadata=True)
    check_alignment(g,f,B,p)
    assert B.sum()==pytest.approx(.6*g.number_of_edges())
    np.testing.assert_array_equal(f['edges'].FRC,4-f['edges'].Endpoint_Degree_Sum)
    r=build_intervention_rankings(f)['edge_rankings']
    np.testing.assert_array_equal(r['FRC'],r['Degree_Sum'])

def test_matched_interventions(synthetic):
    family,g,f=synthetic; n=len(g); r=build_intervention_rankings(f)
    exposure=generate_common_exposure_set(family,n,0,0,2)
    for strategy in ['FRC','EdgeBetweenness','Degree','Random']:
        ranking=get_intervention_ranking(r,strategy,kind='node',size=n,family=family,pairing_group_id=2)
        previous=np.array([],dtype=int)
        for coverage in [0,.05,.1,.2]:
            b=calculate_vaccination_budget(n,coverage); v=select_targets(ranking,b,size=n)
            np.testing.assert_array_equal(previous,v[:len(previous)]); previous=v
            d=build_deterministic_initial_state(n,exposure,v); s=build_stochastic_initial_state(n,exposure,v)
            np.testing.assert_array_equal(d['S']+d['I']+d['R'],np.ones(n))
            np.testing.assert_array_equal(d['metadata']['exposure_indices'],exposure)
            assert d['I'].sum()+d['metadata']['n_blocked_exposures']==6 and d['R'].sum()==b
            np.testing.assert_array_equal(s['states'],d['I']+2*d['R'])

@pytest.fixture
def weighted():
    g=nx.Graph(); g.add_nodes_from([40,10,30,20]); g.add_weighted_edges_from([(10,20,.1),(20,30,1),(30,40,.4)],weight='w_dur_norm')
    for u,v in g.edges: g[u][v]['duration_s']=20*g[u][v]['w_dur_norm']
    return g,compute_empirical_features(g)

@pytest.mark.parametrize('mechanism',['ContactWeighted','WeightedFRC'])
def test_weighted_alignment(weighted,mechanism):
    g,f=weighted; B,p=get_transmission_matrix(g,mechanism,protocol='empirical',features=f,return_metadata=True)
    check_alignment(g,f,B,p)
    assert B.sum()==pytest.approx(.6*f['edges'].Contact_Weight.sum())
    assert f['nodes'].Strength.sum()==pytest.approx(2*f['edges'].Contact_Weight.sum())
    r=build_empirical_rankings(f)
    for ranking in r['edge_rankings'].values(): np.testing.assert_array_equal(np.sort(ranking),np.arange(g.number_of_edges()))

def test_cache_pipeline(tmp_path,weighted):
    g,f=weighted; c=PersistentCache(tmp_path); key={'graph':graph_cache_identity(g),'protocol':'empirical','mechanism':'WeightedFRC','alpha':1.,'beta0':.3,'normalisation':'contact_weighted_mean'}
    fresh=get_transmission_matrix(g,'WeightedFRC',protocol='empirical',features=f)
    _,hit=c.get_or_compute('features',key,lambda:f); assert not hit
    cached,hit=PersistentCache(tmp_path).get_or_compute('features',key,lambda:pytest.fail('recomputed')); assert hit
    pd.testing.assert_frame_equal(cached['edges'],f['edges'])
    _,hit=c.get_or_compute('transmission',key,lambda:get_transmission_matrix(g,'WeightedFRC',protocol='empirical',features=cached)); assert not hit
    B,hit=PersistentCache(tmp_path).get_or_compute('transmission',key,lambda:pytest.fail('recomputed')); assert hit and (B-fresh).nnz==0

def test_boundary():
    g=nx.empty_graph(6); B=get_transmission_matrix(g,'Uniform'); assert B.nnz==0
    d=build_deterministic_initial_state(6,[0,1],[0,1]); assert d['I'].sum()==0 and d['R'].sum()==2
    assert d['metadata']['zero_initial_infections']
    np.testing.assert_array_equal(d['S']+d['I']+d['R'],np.ones(6))
