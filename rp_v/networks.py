"""Network functions extracted from original cells 27–46; no import-time generation."""
import hashlib
import json
import numpy as np
import networkx as nx
from scipy import sparse
from .config import PUBLISHED_CONFIG, NETWORK_CONFIG, NETWORK_FAMILIES, derive_seed


def make_published_graphs():
    """
    Reproduce the network-generation procedure from
    public_health_implication.ipynb.

    Source:
        Sowole et al. (2025).
        Analysing Disease Spread on Complex Networks
        Using Forman-Ricci Curvature.
    """
    n = PUBLISHED_CONFIG['n_nodes']
    params = PUBLISHED_CONFIG['network_parameters']
    published_seed = 42
    return {'ER': nx.erdos_renyi_graph(n, params['ER']['p'], seed=published_seed), 'WS': nx.watts_strogatz_graph(n, params['WS']['k'], params['WS']['p'], seed=published_seed), 'BA': nx.barabasi_albert_graph(n, params['BA']['m'], seed=published_seed), 'PLC': nx.powerlaw_cluster_graph(n, params['PLC']['m'], params['PLC']['p'], seed=published_seed)}

def generate_synthetic_network(family: str, realisation_id: int=0, seed=None, parameters=None) -> nx.Graph:
    """
    Generate a reproducible synthetic network.

    Parameters
    ----------
    family : str
        ER, WS, BA, or PLC.

    realisation_id : int
        Network realisation identifier.

    seed : int or None
        Optional explicit random seed.

    parameters : dict or None
        Optional network parameter overrides.

    Returns
    -------
    nx.Graph
        Undirected, unweighted synthetic network.
    """
    if family not in NETWORK_CONFIG:
        raise ValueError(f'Unsupported network family: {family}')
    config = NETWORK_CONFIG[family].copy()
    if parameters is not None:
        config.update(parameters)
    if seed is None:
        seed = derive_seed(family=family, realisation_id=realisation_id, stream='network_generation')
    n = int(config['n'])
    if family == 'ER':
        G = nx.erdos_renyi_graph(n=n, p=float(config['p']), seed=int(seed))
    elif family == 'WS':
        G = nx.watts_strogatz_graph(n=n, k=int(config['k']), p=float(config['p']), seed=int(seed))
    elif family == 'BA':
        G = nx.barabasi_albert_graph(n=n, m=int(config['m']), seed=int(seed))
    elif family == 'PLC':
        G = nx.powerlaw_cluster_graph(n=n, m=int(config['m']), p=float(config['p']), seed=int(seed))
    G.graph.update({'family': family, 'realisation_id': int(realisation_id), 'generation_seed': int(seed), 'parameters': config, 'weighted': False, 'directed': False})
    if G.number_of_nodes() != n:
        raise RuntimeError('Unexpected number of generated nodes.')
    if G.is_directed() or G.is_multigraph():
        raise RuntimeError('Expected a simple undirected graph.')
    if nx.number_of_selfloops(G) != 0:
        raise RuntimeError('Unexpected self-loops detected.')
    return G

def canonical_edge(u, v):
    """
    Return a canonical undirected edge.
    """
    return (u, v) if u <= v else (v, u)

def canonicalise_network(G: nx.Graph) -> nx.Graph:
    """
    Create a graph with deterministic node and edge
    insertion order.

    Node attributes, edge attributes, and graph
    metadata are preserved.
    """
    if G.is_directed() or G.is_multigraph():
        raise ValueError('Expected a simple undirected graph.')
    H = nx.Graph()
    H.graph.update(G.graph)
    for node in sorted(G.nodes()):
        H.add_node(node, **dict(G.nodes[node]))
    edges = sorted((canonical_edge(u, v) for u, v in G.edges()))
    for u, v in edges:
        H.add_edge(u, v, **dict(G.edges[u, v]))
    return H

def build_network_index(G: nx.Graph) -> dict:
    """
    Construct consistent node and edge index mappings.
    """
    nodes = tuple(sorted(G.nodes()))
    edges = tuple(sorted((canonical_edge(u, v) for u, v in G.edges())))
    node_to_idx = {node: idx for idx, node in enumerate(nodes)}
    edge_to_idx = {edge: idx for idx, edge in enumerate(edges)}
    edge_index = np.asarray([[node_to_idx[u], node_to_idx[v]] for u, v in edges], dtype=np.int64).reshape(-1, 2)
    return {'nodes': nodes, 'edges': edges, 'node_to_idx': node_to_idx, 'idx_to_node': {idx: node for idx, node in enumerate(nodes)}, 'edge_to_idx': edge_to_idx, 'edge_index': edge_index, 'n_nodes': len(nodes), 'n_edges': len(edges)}

def degree_gini(degrees) -> float:
    """
    Compute the Gini coefficient of the degree
    distribution.
    """
    x = np.sort(np.asarray(degrees, dtype=float))
    n = len(x)
    if n == 0 or x.sum() == 0:
        return 0.0
    ranks = np.arange(1, n + 1, dtype=float)
    gini = 2.0 * np.sum(ranks * x) / (n * np.sum(x)) - (n + 1.0) / n
    return float(gini)

def characterise_network(G: nx.Graph, family: str, realisation_id: int=0, compute_path_metrics: bool=True) -> dict:
    """
    Compute structural statistics for an undirected
    synthetic network.
    """
    n = G.number_of_nodes()
    m = G.number_of_edges()
    if n == 0:
        raise ValueError('Cannot characterise an empty network.')
    degrees = np.asarray([d for _, d in G.degree()], dtype=float)
    mean_degree = float(degrees.mean())
    degree_std = float(degrees.std(ddof=0))
    second_moment = float(np.mean(degrees ** 2))
    degree_cv = degree_std / mean_degree if mean_degree > 0 else np.nan
    degree_heterogeneity = second_moment / mean_degree ** 2 if mean_degree > 0 else np.nan
    components = sorted(nx.connected_components(G), key=len, reverse=True)
    largest_component = components[0]
    lcc_size = len(largest_component)
    lcc_fraction = lcc_size / n
    H = G.subgraph(largest_component)
    clustering = nx.clustering(G)
    average_clustering = float(np.mean(list(clustering.values())))
    triangles = int(sum(nx.triangles(G).values()) // 3)
    if m > 0 and degree_std > 0:
        with np.errstate(divide='ignore', invalid='ignore'):
            assortativity = float(nx.degree_assortativity_coefficient(G))
    else:
        assortativity = np.nan
    if compute_path_metrics:
        average_path_length = float(nx.average_shortest_path_length(H)) if lcc_size > 1 else 0.0
        diameter = int(nx.diameter(H)) if lcc_size > 1 else 0
        global_efficiency = float(nx.global_efficiency(G))
    else:
        average_path_length = np.nan
        diameter = np.nan
        global_efficiency = np.nan
    return {'Network': family, 'Realisation': realisation_id, 'Generation_Seed': G.graph.get('generation_seed'), 'Nodes': n, 'Edges': m, 'Density': nx.density(G), 'Mean_Degree': mean_degree, 'Degree_SD': degree_std, 'Min_Degree': int(degrees.min()), 'Max_Degree': int(degrees.max()), 'Median_Degree': float(np.median(degrees)), 'Degree_CV': degree_cv, 'Degree_Second_Moment': second_moment, 'Degree_Heterogeneity': degree_heterogeneity, 'Degree_Gini': degree_gini(degrees), 'Average_Clustering': average_clustering, 'Transitivity': nx.transitivity(G), 'Triangles': triangles, 'Degree_Assortativity': assortativity, 'Connected': len(components) == 1, 'Components': len(components), 'Isolated_Nodes': nx.number_of_isolates(G), 'LCC_Size': lcc_size, 'LCC_Fraction': lcc_fraction, 'Average_Path_Length_LCC': average_path_length, 'Diameter_LCC': diameter, 'Global_Efficiency': global_efficiency}

def build_sparse_adjacency(G: nx.Graph, network_index=None):
    """
    Construct a CSR adjacency matrix using canonical
    node ordering.
    """
    if network_index is None:
        network_index = build_network_index(G)
    nodes = network_index['nodes']
    A = nx.to_scipy_sparse_array(G, nodelist=list(nodes), dtype=np.float64, weight=None, format='csr')
    A = sparse.csr_matrix(A)
    A.sum_duplicates()
    A.sort_indices()
    return A

def network_fingerprint(G: nx.Graph) -> str:
    """
    Generate a deterministic SHA-256 fingerprint
    for an unweighted undirected network topology.

    Includes isolated nodes.
    """
    payload = {'directed': G.is_directed(), 'nodes': [int(node) for node in sorted(G.nodes())], 'edges': [[int(u), int(v)] for u, v in sorted((canonical_edge(u, v) for u, v in G.edges()))]}
    serialised = json.dumps(payload, sort_keys=True, separators=(',', ':'))
    return hashlib.sha256(serialised.encode('utf-8')).hexdigest()

def load_network(family, realisation_id=0, *, protocol="synthetic"):
    """Generate a reference graph on demand; fixed topology uses seed 42."""
    if family not in NETWORK_FAMILIES or not isinstance(realisation_id, (int, np.integer)) or realisation_id < 0:
        raise ValueError("Invalid family or realisation")
    if protocol not in ("published", "synthetic"):
        raise ValueError("Unknown protocol")
    if protocol == "published" and realisation_id != 0:
        raise ValueError("Published protocol only has realisation 0")
    if realisation_id == 0:
        # Published graph insertion order is intentionally preserved.
        G = generate_synthetic_network(family, seed=42)
        G.graph["network_role"] = "principal_fixed"
    else:
        G = generate_synthetic_network(family, realisation_id)
        G.graph["network_role"] = "independent_realisation"
    return G if protocol == "published" else canonicalise_network(G)
