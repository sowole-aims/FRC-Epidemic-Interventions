import pytest
import numpy as np
import networkx as nx
from rp_v.networks import load_network, network_fingerprint, build_sparse_adjacency, make_published_graphs
from rp_v.config import get_run_profile, PUBLISHED_CONFIG, VACCINATION_BUDGETS, sensitivity_parameter_df

# Historical fingerprint prefixes from original cell 46 stored output.
EXPECTED = [('ER', 0, 1469, '4fb1151473858501'), ('WS', 0, 5000, 'c4bd302c244ab1dd'), ('BA', 0, 2991, 'ff17c9751ce16ad6'), ('PLC', 0, 2991, '9a42622a2b1ddddc'), ('ER', 1, 1487, '3ecdd43724b5b117'), ('ER', 2, 1481, 'ff632f9f23d54377'), ('WS', 1, 5000, 'e1eb69fdaa86ac99'), ('WS', 2, 5000, 'cc720a90249147c9'), ('BA', 1, 2991, '1c79ab53488a39f8'), ('BA', 2, 2991, '23146bd418c83f9e'), ('PLC', 1, 2991, '993a161214611d5c'), ('PLC', 2, 2991, '6d0c1d105826fbb3')]

@pytest.mark.parametrize("family,rid,edges,prefix", EXPECTED)
def test_historical_network(family,rid,edges,prefix):
    G = load_network(family,rid)
    assert len(G) == 1000 and G.number_of_edges() == edges
    assert network_fingerprint(G).startswith(prefix)
    A = build_sparse_adjacency(G)
    assert A.shape == (1000,1000) and A.nnz == 2*edges
    assert (A != A.T).nnz == 0 and not A.diagonal().any()
    assert np.array_equal(np.asarray(A.sum(axis=1)).ravel(), [G.degree(v) for v in sorted(G)])

@pytest.mark.parametrize("family", ["ER","WS","BA","PLC"])
def test_published_order(family):
    original = make_published_graphs()[family]
    migrated = load_network(family, protocol="published")
    assert list(original.nodes) == list(migrated.nodes)
    assert list(original.edges) == list(migrated.edges)

def test_config():
    assert PUBLISHED_CONFIG["n_reps"] == 10
    assert VACCINATION_BUDGETS == [0,10,20,30,40,50,75,100,150,200]
    assert len(sensitivity_parameter_df) == 15
    assert get_run_profile("full")["independent_networks"] == 20
    assert get_run_profile("full")["n_jobs"] == 1
