import random
import numpy as np
import pytest
import networkx as nx
from rp_v.initialisation import *
from rp_v.networks import load_network

@pytest.mark.parametrize('family,expected',[('ER',[470,55,80,104,218,29]),('WS',[739,163,918,10,58,261]),('BA',[4,499,786,845,924,39]),('PLC',[3,559,744,106,131,135])])
def test_published_seeds(family,expected):
    G=load_network(family,protocol='published')
    assert pick_seeds_negfrc_maxmin(G,6)==expected
    assert published_seed_indices(G).tolist()==expected

def test_streams():
    args=(2,'ER',0,1)
    a=make_step4_rng(*args,'exposure_selection').integers(0,2**32,32)
    assert np.array_equal(a,make_step4_rng(*args,'exposure_selection').integers(0,2**32,32))
    for stream in list(STEP4_RANDOM_STREAM_IDS)[1:]:
        assert not np.array_equal(a,make_step4_rng(*args,stream).integers(0,2**32,32))
    assert not np.array_equal(a,make_step4_rng(2,'ER',0,2,'exposure_selection').integers(0,2**32,32))

@pytest.mark.parametrize('family,protocol,n',[('BA','synthetic',1000),('HighSchool','empirical',327)])
def test_exposures(family,protocol,n):
    a=generate_common_exposure_set(family,n,0,1,2,protocol)
    assert len(a)==len(set(a))==6 and np.all((a>=0)&(a<n))
    assert np.array_equal(a,generate_common_exposure_set(family,n,0,1,2,protocol))

@pytest.mark.parametrize('vaccinated,blocked',[([],0),([1,4],1),([0,1,2],3)])
def test_states(vaccinated,blocked):
    d=build_deterministic_initial_state(8,[0,1,2],vaccinated)
    s=build_stochastic_initial_state(8,[0,1,2],vaccinated)
    assert d['metadata']['n_blocked_exposures']==blocked
    assert d['I'].sum()==3-blocked and d['R'].sum()==len(vaccinated)
    assert np.all(d['S']+d['I']+d['R']==1)
    for k,i in [('S',0),('I',1),('R',2)]: assert np.array_equal(d[k],s['states']==i)
    assert d['initial_immunity']==s['initial_immunity']==len(vaccinated)

def test_invalid():
    for a in [[1,1],[-1],[8],[1.5]]:
        with pytest.raises(ValueError): build_deterministic_initial_state(8,a)
    with pytest.raises(ValueError): build_stochastic_initial_state(8,[1],vaccine_efficacy=.5)
    with pytest.raises(ValueError): select_common_exposure_indices(3,4,np.random.default_rng(1))

def test_fallback_rng():
    G=nx.star_graph(4); G.add_nodes_from([5,6])
    before=random.getstate(); np_before=np.random.get_state()
    a=pick_seeds_negfrc_maxmin(G,7,rng=random.Random(42))
    assert len(set(a))==7 and a==pick_seeds_negfrc_maxmin(G,7,rng=random.Random(42))
    assert before==random.getstate() and np.array_equal(np_before[1],np.random.get_state()[1])
