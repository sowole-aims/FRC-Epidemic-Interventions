import numpy as np
import pytest
import networkx as nx
from rp_v.interventions import *
from rp_v.features import compute_structural_features,build_intervention_rankings

@pytest.mark.parametrize('n,q,b',[(327,.05,16),(327,.1,32),(1000,.075,75),(5818,.025,145)])
def test_budgets(n,q,b):
    assert calculate_vaccination_budget(n,q)==calculate_edge_removal_budget(n,q)==b

def test_nested_random():
    args=dict(family='BA',realisation_id=0,replicate_id=1,pairing_group_id=2)
    a=random_ranking(100,**args); b=random_ranking(100,**args,kind='edge')
    assert np.array_equal(a,random_ranking(100,**args)) and not np.array_equal(a,b)
    assert np.array_equal(select_targets(a,10,size=100),select_targets(a,20,size=100)[:10])

def test_aliases():
    G=nx.path_graph(8); r=build_intervention_rankings(compute_structural_features(G,'BA'))
    for kind,size,a,b in [('node',8,'EB','EdgeBetweenness'),('edge',7,'Degree_Sum','EndpointDegree'),('edge',7,'FRC','EndpointDegree')]:
        assert np.array_equal(get_intervention_ranking(r,a,kind=kind,size=size,family='BA'),get_intervention_ranking(r,b,kind=kind,size=size,family='BA'))

@pytest.mark.parametrize('strategy',['FRC','EdgeBetweenness'])
def test_published_exclusion(strategy):
    G=nx.star_graph(9); seeds=[0,1]
    r=published_vaccination_ranking(G,strategy)
    a=build_published_initial_state(G,seeds,strategy,3,ranking=r)
    b=build_published_initial_state(G,seeds,strategy,5,ranking=r)
    assert a['I'].sum()==2 and a['R'].sum()==3
    assert np.array_equal(a['metadata']['vaccinated_indices'],b['metadata']['vaccinated_indices'][:3])
    assert not set(seeds)&set(b['metadata']['vaccinated_indices'])

def test_invalid_targets():
    for r in [[0,0],[0],[0,2]]:
        with pytest.raises(ValueError): select_targets(r,1,size=2)
    with pytest.raises(ValueError): select_targets([0,1],2,size=2,excluded=[0])
    assert select_targets([],0,size=0).size==0
    with pytest.raises(ValueError): calculate_edge_removal_budget(5,1.1)
