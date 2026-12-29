"""Curvature implementations migrated from notebook cells 53, 54, 149."""
import math
import numpy as np
import networkx as nx
from .networks import canonical_edge, build_network_index

class FormanRicciUndirected:
    """
    Original unit-weight Forman-Ricci curvature
    implementation from Sowole et al. (2025).
    """

    def __init__(self, G: nx.Graph):

        if not isinstance(G, nx.Graph) or G.is_directed():
            raise ValueError(
                "FormanRicciUndirected requires "
                "an undirected Graph."
            )

        self.G = G

    def compute(self):

        F = {}

        for u, v in self.G.edges():

            we = wu = wv = 1.0

            su = sum(
                wu / math.sqrt(we * 1.0)
                for x in self.G.neighbors(u)
                if x != v
            )

            sv = sum(
                wv / math.sqrt(we * 1.0)
                for y in self.G.neighbors(v)
                if y != u
            )

            key = (u, v) if u < v else (v, u)

            F[key] = we * (
                (wu / we)
                + (wv / we)
                - su
                - sv
            )

        return F

def edge_feature_frc(G):
    return FormanRicciUndirected(G).compute()
def compute_frc_analytical(G: nx.Graph):
    """
    Compute standard unweighted Forman-Ricci
    curvature in O(N + M) time.

    F(u,v) = 4 - degree(u) - degree(v)
    """

    if G.is_directed() or G.is_multigraph():
        raise ValueError(
            "Expected a simple undirected graph."
        )

    if nx.number_of_selfloops(G) > 0:
        raise ValueError(
            "Self-loops are not supported."
        )

    degrees = dict(G.degree())

    return {
        canonical_edge(u, v):
            float(4 - degrees[u] - degrees[v])
        for u, v in G.edges()
    }

def compute_frc_vectorized(G, network_index=None):
    """
    Compute curvature in canonical edge order.
    """

    if network_index is None:
        network_index = build_network_index(G)

    nodes = network_index["nodes"]
    edge_index = network_index["edge_index"]

    degrees = np.asarray(
        [G.degree(u) for u in nodes],
        dtype=np.float64
    )

    u_idx = edge_index[:, 0]
    v_idx = edge_index[:, 1]

    curvature = (
        4.0
        - degrees[u_idx]
        - degrees[v_idx]
    )

    return curvature
def compute_step4_weighted_frc(
    n_nodes,
    edge_index,
    edge_weights
):
    """
    Compute weighted Forman-Ricci curvature under
    unit node weights.

    F_ij = 4 - sqrt(w_ij) * (h_i + h_j)

    where:

        h_i = sum_j 1 / sqrt(w_ij)

    Assumes a simple undirected graph with each edge
    represented exactly once.
    """

    edge_index = np.asarray(edge_index)
    weights = np.asarray(
        edge_weights,
        dtype=np.float64
    )

    if edge_index.ndim != 2 or edge_index.shape[0] != 2:
        raise ValueError("Invalid edge-index dimensions.")

    if not np.issubdtype(edge_index.dtype, np.integer):
        raise ValueError("Edge indices must be integers.")

    if weights.ndim != 1:
        raise ValueError("Edge weights must be one-dimensional.")

    if edge_index.shape[1] != len(weights):
        raise ValueError("Edge-weight alignment failed.")

    if not np.isfinite(weights).all():
        raise ValueError("Nonfinite edge weights detected.")

    if np.any(weights <= 0):
        raise ValueError("Edge weights must be positive.")

    src, dst = edge_index

    if np.any(edge_index < 0) or np.any(edge_index >= n_nodes):
        raise ValueError("Invalid node indices.")

    if np.any(src >= dst):
        raise ValueError(
            "Expected canonical undirected edges with src < dst."
        )

    if np.unique(edge_index.T, axis=0).shape[0] != len(weights):
        raise ValueError("Duplicate edges detected.")

    inverse_sqrt_weights = 1.0 / np.sqrt(weights)

    h = (

        np.bincount(
            src,
            weights=inverse_sqrt_weights,
            minlength=n_nodes
        )

        +

        np.bincount(
            dst,
            weights=inverse_sqrt_weights,
            minlength=n_nodes
        )
    )

    curvature = (

        4.0

        - np.sqrt(weights) * (
            h[src] + h[dst]
        )
    )

    if not np.isfinite(curvature).all():
        raise ValueError("Nonfinite curvature detected.")

    return curvature

def compute_step4_reference_weighted_frc(
    graph,
    canonical_edges,
    weight_attribute="w_dur_norm"
):
    """
    Neighbourhood-based formulation adapted from the
    FormanRicci class in the RP IV reference notebook.

    Unit node weights are explicitly enforced.

    The original 1e-12 edge-weight floor is retained.
    """

    curvature = []

    for u, v in canonical_edges:

        w_e = max(
            float(graph[u][v][weight_attribute]),
            1e-12
        )

        sum_u = 0.0
        sum_v = 0.0

        for neighbour in graph.neighbors(u):

            if neighbour == v:
                continue

            w_adjacent = max(
                float(
                    graph[u][neighbour][weight_attribute]
                ),
                1e-12
            )

            sum_u += 1.0 / np.sqrt(
                w_e * w_adjacent
            )

        for neighbour in graph.neighbors(v):

            if neighbour == u:
                continue

            w_adjacent = max(
                float(
                    graph[v][neighbour][weight_attribute]
                ),
                1e-12
            )

            sum_v += 1.0 / np.sqrt(
                w_e * w_adjacent
            )

        F_e = w_e * (

            1.0 / w_e

            + 1.0 / w_e

            - sum_u

            - sum_v
        )

        curvature.append(float(F_e))

    return np.asarray(
        curvature,
        dtype=np.float64
    )


def compute_weighted_frc(n_nodes, edge_index, edge_weights):
    """Canonical (M, 2) indices, consistent with networks.py."""
    return compute_step4_weighted_frc(n_nodes, np.asarray(edge_index).T, edge_weights)

compute_reference_weighted_frc = compute_step4_reference_weighted_frc
