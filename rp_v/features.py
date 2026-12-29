"""Structural features migrated from notebook cells 53, 57–59, 67."""
import time
import numpy as np
import pandas as pd
import networkx as nx
from .networks import build_network_index, network_fingerprint
from .curvature import compute_frc_vectorized, edge_feature_frc
FEATURE_CONFIG = {"eigenvector_max_iter": 5000, "eigenvector_tol": 1e-10}

def standardize_edge_feature(z):
    """
    Original published standardisation function.
    """

    vals = np.array(list(z.values()), dtype=float)

    mu, sd = vals.mean(), vals.std()

    if sd <= 0 or not np.isfinite(sd):
        return {e: 0.0 for e in z}

    return {
        e: (v - mu) / sd
        for e, v in z.items()
    }

def edge_feature_edge_betweenness(G):

    eb = nx.edge_betweenness_centrality(
        G,
        normalized=True
    )

    return {
        tuple(sorted(k)): v
        for k, v in eb.items()
    }

def node_score_from_negative_frc(G, F):

    scores = {u: 0.0 for u in G.nodes()}

    for (u, v), f in F.items():

        w = max(0.0, -float(f))

        scores[u] += w
        scores[v] += w

    return scores

def node_score_from_edge_betweenness(G, EB):

    scores = {u: 0.0 for u in G.nodes()}

    for (u, v), w in EB.items():

        scores[u] += float(w)
        scores[v] += float(w)

    return scores
def standardize_feature_vector(values):
    """
    Standardise a numerical feature vector.

    Constant features are mapped to zero.
    """

    values = np.asarray(
        values,
        dtype=np.float64
    )

    if values.ndim != 1:
        raise ValueError(
            "Expected a one-dimensional feature vector."
        )

    if values.size == 0:
        return values.copy()

    if not np.isfinite(values).all():
        raise ValueError(
            "Feature vector contains non-finite values."
        )

    mean = values.mean()
    std = values.std(ddof=0)

    if std == 0:
        return np.zeros_like(values)

    return (values - mean) / std
def compute_eigenvector_scores(G):
    """
    Compute eigenvector centrality on the largest
    connected component.

    Nodes outside the LCC receive zero.
    """

    scores = {
        u: 0.0
        for u in G.nodes()
    }

    if G.number_of_nodes() == 0:
        return scores

    components = sorted(
        nx.connected_components(G),
        key=lambda c: (-len(c), min(c))
    )

    H = G.subgraph(components[0])

    if H.number_of_nodes() == 1:
        scores[next(iter(H.nodes()))] = 1.0
        return scores

    eigenvector = nx.eigenvector_centrality(
        H,
        max_iter=FEATURE_CONFIG[
            "eigenvector_max_iter"
        ],
        tol=FEATURE_CONFIG[
            "eigenvector_tol"
        ],
        weight=None
    )

    scores.update(eigenvector)

    return scores

def aggregate_incident_edge_values(
    edge_values,
    edge_index,
    n_nodes
):
    """
    Sum edge values over incident edges for every node.
    """

    edge_values = np.asarray(
        edge_values,
        dtype=np.float64
    )

    edge_index = np.asarray(
        edge_index,
        dtype=np.int64
    )

    if edge_values.shape != (len(edge_index),):
        raise ValueError(
            "Edge values and edge indices are misaligned."
        )

    scores = np.zeros(
        n_nodes,
        dtype=np.float64
    )

    np.add.at(
        scores,
        edge_index[:, 0],
        edge_values
    )

    np.add.at(
        scores,
        edge_index[:, 1],
        edge_values
    )

    return scores
def compute_structural_features(
    G,
    family,
    realisation_id=0,
    network_index=None
):
    """
    Compute aligned node-level and edge-level features
    for an unweighted synthetic network.
    """

    if network_index is None:
        network_index = build_network_index(G)

    nodes = network_index["nodes"]
    edges = network_index["edges"]

    edge_index = network_index["edge_index"]

    n = len(nodes)
    m = len(edges)

    u_idx = edge_index[:, 0]
    v_idx = edge_index[:, 1]

    # --------------------------------------------------------
    # Node degree and clustering
    # --------------------------------------------------------

    degrees = np.asarray(
        [G.degree(u) for u in nodes],
        dtype=np.float64
    )

    clustering_dict = nx.clustering(G)

    clustering = np.asarray([
        clustering_dict[u]
        for u in nodes
    ])

    # --------------------------------------------------------
    # Forman-Ricci curvature
    # --------------------------------------------------------

    frc = compute_frc_vectorized(
        G,
        network_index
    )

    frc_z = standardize_feature_vector(frc)

    negative_frc = np.maximum(
        0.0,
        -frc
    )

    # --------------------------------------------------------
    # Edge betweenness centrality
    # --------------------------------------------------------

    start_eb = time.perf_counter()

    eb_dict = edge_feature_edge_betweenness(G)

    edge_betweenness = np.asarray([
        eb_dict[e]
        for e in edges
    ])

    eb_time = time.perf_counter() - start_eb

    # --------------------------------------------------------
    # Eigenvector centrality
    # --------------------------------------------------------

    eigenvector_dict = compute_eigenvector_scores(G)

    eigenvector = np.asarray([
        eigenvector_dict[u]
        for u in nodes
    ])

    edge_eigenvector = (
        eigenvector[u_idx]
        + eigenvector[v_idx]
    )

    # --------------------------------------------------------
    # Endpoint degree features
    # --------------------------------------------------------

    endpoint_degree_sum = (
        degrees[u_idx]
        + degrees[v_idx]
    )

    endpoint_degree_product = (
        degrees[u_idx]
        * degrees[v_idx]
    )

    log_degree_product = np.log(
        np.maximum(
            endpoint_degree_product,
            1.0
        )
    )

    # --------------------------------------------------------
    # Common neighbours
    # --------------------------------------------------------

    neighbour_sets = {
        u: set(G.neighbors(u))
        for u in nodes
    }

    common_neighbours = np.asarray([
        len(
            neighbour_sets[u]
            & neighbour_sets[v]
        )
        for u, v in edges
    ], dtype=np.int64)

    # --------------------------------------------------------
    # Node-level aggregated scores
    # --------------------------------------------------------

    frc_burden = aggregate_incident_edge_values(
        negative_frc,
        edge_index,
        n
    )

    incident_eb = aggregate_incident_edge_values(
        edge_betweenness,
        edge_index,
        n
    )

    incident_frc = aggregate_incident_edge_values(
        frc,
        edge_index,
        n
    )

    neighbour_degree_sum = aggregate_incident_edge_values(
        endpoint_degree_sum,
        edge_index,
        n
    ) - degrees ** 2

    mean_neighbour_degree = np.divide(
        neighbour_degree_sum,
        degrees,
        out=np.zeros_like(degrees),
        where=degrees > 0
    )

    # --------------------------------------------------------
    # Node-level feature table
    # --------------------------------------------------------

    node_df = pd.DataFrame({
        "Network": family,
        "Realisation": realisation_id,
        "Node": list(nodes),
        "Node_Index": np.arange(n),
        "Degree": degrees.astype(int),
        "Clustering": clustering,
        "Eigenvector": eigenvector,
        "FRC_Burden": frc_burden,
        "Incident_FRC": incident_frc,
        "Incident_EB": incident_eb,
        "Neighbour_Degree_Sum": neighbour_degree_sum,
        "Mean_Neighbour_Degree": mean_neighbour_degree
    })

    # --------------------------------------------------------
    # Edge-level feature table
    # --------------------------------------------------------

    edge_df = pd.DataFrame({
        "Network": family,
        "Realisation": realisation_id,
        "Edge_Index": np.arange(m),
        "Source": [u for u, v in edges],
        "Target": [v for u, v in edges],
        "Source_Index": u_idx,
        "Target_Index": v_idx,
        "FRC": frc,
        "FRC_Z": frc_z,
        "Negative_FRC": negative_frc,
        "Edge_Betweenness": edge_betweenness,
        "Edge_Betweenness_Z":
            standardize_feature_vector(
                edge_betweenness
            ),
        "Endpoint_Degree_Sum": endpoint_degree_sum,
        "Endpoint_Degree_Product": endpoint_degree_product,
        "Log_Degree_Product": log_degree_product,
        "Log_Degree_Product_Z":
            standardize_feature_vector(
                log_degree_product
            ),
        "Endpoint_Eigenvector": edge_eigenvector,
        "Endpoint_Eigenvector_Z":
            standardize_feature_vector(
                edge_eigenvector
            ),
        "Common_Neighbours": common_neighbours
    })

    # --------------------------------------------------------
    # Metadata
    # --------------------------------------------------------

    metadata = {
        "family": family,
        "realisation_id": int(realisation_id),
        "n_nodes": n,
        "n_edges": m,
        "network_fingerprint": network_fingerprint(G),
        "edge_betweenness_time_seconds": eb_time,
        "feature_configuration": FEATURE_CONFIG.copy()
    }

    return {
        "nodes": node_df,
        "edges": edge_df,
        "metadata": metadata
    }
def rank_feature(values, descending=True):
    """
    Return canonical indices sorted by feature value.

    Exact ties are resolved by ascending index.
    """

    values = np.asarray(
        values,
        dtype=np.float64
    )

    if not np.isfinite(values).all():
        raise ValueError(
            "Ranking feature contains non-finite values."
        )

    indices = np.arange(
        len(values),
        dtype=np.int64
    )

    primary_key = (
        -values if descending else values
    )

    return np.lexsort(
        (indices, primary_key)
    )

def build_intervention_rankings(features):

    node_df = features["nodes"]

    edge_df = features["edges"]

    node_rankings = {
        "FRC": rank_feature(
            node_df["FRC_Burden"]
        ),
        "EB": rank_feature(
            node_df["Incident_EB"]
        ),
        "Degree": rank_feature(
            node_df["Degree"]
        ),
        "Eigenvector": rank_feature(
            node_df["Eigenvector"]
        )
    }

    edge_rankings = {
        "FRC": rank_feature(
            edge_df["FRC"],
            descending=False
        ),
        "EB": rank_feature(
            edge_df["Edge_Betweenness"]
        ),
        "Degree_Sum": rank_feature(
            edge_df["Endpoint_Degree_Sum"]
        )
    }

    return {
        "node_rankings": node_rankings,
        "edge_rankings": edge_rankings
    }
