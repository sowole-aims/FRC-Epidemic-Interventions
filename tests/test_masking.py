import numpy as np
import networkx as nx
import pytest
from scipy import sparse
from rp_v.interventions import apply_edge_removal, prepare_vaccination
from rp_v.transmission import get_transmission_matrix
from rp_v.networks import build_network_index

@pytest.mark.parametrize('weighted',[False,True])
@pytest.mark.parametrize('targets',[[],[0],[0,1,2]])
def test_mask(weighted,targets):
    G=nx.Graph(); G.add_nodes_from([30,10,20,40]); G.add_edges_from([(10,20),(10,30),(20,30)])
    for k,(u,v) in enumerate(build_network_index(G)['edges']): G[u][v]['w_dur_norm']=(k+1)/3
    B=get_transmission_matrix(G,'ContactWeighted' if weighted else 'Uniform',protocol='empirical' if weighted else 'synthetic')
    original=B.copy(); out,meta=apply_edge_removal(B,G,targets,weight_attribute='w_dur_norm' if weighted else None)
    assert sparse.isspmatrix_csr(out) and (B-original).nnz==0 and (out-out.T).nnz==0
    for k,(u,v) in enumerate(build_network_index(G)['edge_index']): assert out[u,v]==(0 if k in targets else B[u,v])
    assert out.nnz==2*(3-len(targets)) and meta['removed_edges']==len(targets)
    assert np.isclose(meta['removed_contact_weight'],sum((k+1)/3 if weighted else 1 for k in targets))
    assert np.isclose(out.sum()+meta['removed_transmission_intensity'],B.sum())
    assert not meta['renormalised']

@pytest.mark.parametrize('targets',[[0,0],[-1],[3],[0.5],[True]])
def test_invalid_targets(targets):
    G=nx.complete_graph(3); B=get_transmission_matrix(G,'Uniform')
    with pytest.raises(ValueError): apply_edge_removal(B,G,targets)

def test_invalid_support():
    G=nx.path_graph(3); B=sparse.csr_matrix(np.ones((3,3))-np.eye(3))
    with pytest.raises(ValueError): apply_edge_removal(B,G,[])

def test_zero_rates():
    G=nx.path_graph(3); B=get_transmission_matrix(G,'Uniform',beta0=0)
    out,meta=apply_edge_removal(B,G,[0]); assert out.nnz==0 and meta['removed_edges']==1

def test_empty():
    G=nx.empty_graph(3); out,meta=apply_edge_removal(sparse.csr_matrix((3,3)),G,[])
    assert out.nnz==0 and meta['removed_contact_fraction']==0

@pytest.mark.parametrize('vaccinated',[[],[1],[1,2]])
def test_vaccination(vaccinated):
    p=prepare_vaccination(4,[1,2],vaccinated); d=p['deterministic']; s=p['stochastic']['states']
    assert np.all(d['S']+d['I']+d['R']==1)
    assert np.array_equal(s, d['I']+2*d['R'])
    assert d['I'].sum()==2-len(vaccinated) and d['R'].sum()==len(vaccinated)
