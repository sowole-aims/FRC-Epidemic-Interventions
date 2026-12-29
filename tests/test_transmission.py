import numpy as np
import networkx as nx
import pytest
from rp_v.networks import load_network
from rp_v.features import compute_structural_features
from rp_v.empirical import compute_empirical_features
from rp_v.transmission import prepare_transmission, build_transmission_matrix, get_transmission_matrix, exponential_modifier, normalise_modifiers
from rp_v.calibration import spectral_radius, calibrate_beta0, transmission_diagnostics

@pytest.mark.parametrize('family,rho',[('ER',11.402733563121),('WS',42.541802026238),('BA',9.923326184314),('PLC',9.653747200936)])
def test_published(family,rho):
    Q=get_transmission_matrix(load_network(family,protocol='published'),protocol='published',beta0=1)
    assert spectral_radius(Q)==pytest.approx(rho,rel=1e-10)
    assert calibrate_beta0(Q)==.3

@pytest.mark.parametrize('mechanism',['Uniform','FRC','Degree','EdgeBetweenness','Eigenvector'])
def test_synthetic(mechanism):
    G=nx.barabasi_albert_graph(30,2,seed=42)
    f=compute_structural_features(G,'BA')
    for alpha in [0,.25,.5,.75,1,1.5,2]:
        p=prepare_transmission(G,mechanism,alpha=alpha,features=f)
        B=build_transmission_matrix(p); D=build_transmission_matrix(p,matrix_format='dense')
        assert np.array_equal(B.toarray(),D)
        assert (B-B.T).nnz==0 and not B.diagonal().any()
        assert B.nnz==2*G.number_of_edges()
        assert B.sum()==pytest.approx(.6*G.number_of_edges())
        assert np.allclose(build_transmission_matrix(p,.6).data,2*B.data)
        if alpha==0 or mechanism=='Uniform': assert np.all(p['normalised_modifier']==1)
        raw=prepare_transmission(G,mechanism,alpha=alpha,features=f,normalisation='none')
        assert np.allclose(raw['original_modifier'],p['normalised_modifier']*p['normalisation_factor'])

@pytest.mark.parametrize('mechanism',['ContactWeighted','WeightedFRC'])
def test_empirical(mechanism):
    G=nx.path_graph(4)
    for (u,v),w in zip(G.edges(),[.1,.5,1.]): G[u][v].update(w_dur_norm=w,duration_s=20*w,count=w)
    f=compute_empirical_features(G)
    for alpha in [0,1,2]:
        B,p=get_transmission_matrix(G,mechanism,protocol='empirical',alpha=alpha,features=f,return_metadata=True)
        assert B.sum()==pytest.approx(.6*1.6)
        assert np.allclose(p['dimensionless_intensity'],p['contact_weights']*p['normalised_modifier'])
        if alpha==0 or mechanism=='ContactWeighted': assert np.allclose(p['dimensionless_intensity'],[.1,.5,1])

def test_calibration_and_diagnostics():
    Q=np.array([[0.,.1],[.1,0.]])
    assert calibrate_beta0(Q)==pytest.approx(1.1)
    assert calibrate_beta0(np.zeros((2,2)))==.3
    d=transmission_diagnostics(Q,dt=11)
    assert not d['euler_sufficient_condition'] and d['sufficient_dt_bound']==pytest.approx(10)
    assert d['spectral_reproduction_indicator']==pytest.approx(1)

def test_invalid():
    for z,a in [([np.nan],1),([1],-1),([1000],1),([-1000],1)]:
        with pytest.raises((ValueError,FloatingPointError,OverflowError)): exponential_modifier(z,a)
    with pytest.raises(ValueError): normalise_modifiers([1],[0],'none')
    with pytest.raises(ValueError): get_transmission_matrix(nx.DiGraph([(0,1)]))
    with pytest.raises(ValueError): get_transmission_matrix(nx.path_graph(3),beta0=-1)

def test_empty_and_zero():
    assert get_transmission_matrix(nx.empty_graph(3)).nnz==0
    assert get_transmission_matrix(nx.path_graph(3),'Uniform',beta0=0).nnz==0
