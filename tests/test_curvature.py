import numpy as np
import networkx as nx
import pytest
from rp_v.networks import build_network_index, load_network
from rp_v.curvature import *
from rp_v.features import *
from rp_v.empirical import load_empirical_network, compute_empirical_features, build_empirical_rankings

@pytest.mark.parametrize("family", ["ER","WS","BA","PLC"])
def test_historical_frc(family):
    G=load_network(family,0)
    idx=build_network_index(G)
    a=compute_frc_analytical(G)
    assert a==edge_feature_frc(G)
    np.testing.assert_array_equal(compute_frc_vectorized(G),[a[e] for e in idx["edges"]])
    np.testing.assert_array_equal(rank_feature(list(a[e] for e in idx["edges"]),False),rank_feature([G.degree(u)+G.degree(v) for u,v in idx["edges"]]))

@pytest.mark.parametrize("weights", [[1,1,1],[.1,.4,1]])
def test_weighted(weights):
    G=nx.path_graph(4); idx=build_network_index(G)
    for (u,v),w in zip(idx["edges"],weights): G[u][v]["w_dur_norm"]=w
    a=compute_weighted_frc(4,idx["edge_index"],weights)
    np.testing.assert_allclose(a,compute_reference_weighted_frc(G,idx["edges"]),atol=1e-12,rtol=1e-12)
    if weights==[1,1,1]: np.testing.assert_array_equal(a,compute_frc_vectorized(G))

def test_invalid_weight():
    with pytest.raises(ValueError): compute_weighted_frc(2,[[0,1]],[0])

def test_standardisation():
    z=standardize_feature_vector([1,2,4]); assert abs(z.mean())<1e-12; assert np.isclose(z.std(),1)
    np.testing.assert_array_equal(standardize_feature_vector([2,2]),[0,0])

def test_features():
    G=nx.path_graph(5); G.add_node(9)
    f=compute_structural_features(G,"test")
    assert f["nodes"].Degree.sum()==8
    assert np.isclose(f["nodes"].Incident_EB.sum(),2*f["edges"].Edge_Betweenness.sum())
    r=build_intervention_rankings(f)
    np.testing.assert_array_equal(r["edge_rankings"]["FRC"],r["edge_rankings"]["Degree_Sum"])

def test_ties():
    np.testing.assert_array_equal(rank_feature([2,3,3,1]),[1,2,0,3])

def test_empirical(tmp_path):
    c=tmp_path/"contacts.txt"; m=tmp_path/"metadata.txt"
    c.write_text("20 1 2 A B\n40 2 1 B A\n60 2 3 B A\n")
    m.write_text("1 A F\n2 B M\n3 A F\n4 A F\n")
    G=load_empirical_network(c,m)
    assert len(G)==3 and G.number_of_edges()==2
    assert G[1][2]["duration_s"]==40 and G[2][3]["w_dur_norm"]==.5
    f=compute_empirical_features(G)
    assert np.isclose(f["nodes"].Strength.sum(),3)
    assert np.isclose(f["nodes"].Incident_EB.sum(),2*f["edges"].Edge_Betweenness.sum())
    assert "inverse_contact_distance" not in G[1][2]
    r=build_empirical_rankings(f); assert r["node_rankings"]["Strength"][0]==1
