import networkx as nx
import numpy as np
import pytest
from rp_v.experiments import run_matched
from rp_v.features import compute_structural_features, build_intervention_rankings
from rp_v.transmission import get_transmission_matrix

@pytest.mark.parametrize('solver',['deterministic','stochastic'])
def test_runner(solver):
    G=nx.path_graph(8); f=compute_structural_features(G,'BA'); ranks=build_intervention_rankings(f); B=get_transmission_matrix(G,'Uniform',features=f)
    kw=dict(family='BA',tvec=np.arange(0,11),scenarios=[('vaccination','FRC',1.),('edge_removal','FRC',1.),('vaccination','Random',0.)],replicates=2,n_targets=2,solver=solver,max_extensions=1)
    a=run_matched(G,B,ranks,**kw); b=run_matched(G,B,ranks,**kw)
    assert a.equals(b) and len(a)==8
    assert (a[a.coverage==1].groupby('kind').cumulative_cases.max()['vaccination']==0)
    assert np.allclose(a[a.kind=='edge_removal'].cumulative_cases,2)
    assert np.allclose(a[a.strategy=='Random'].cases_averted,0)
