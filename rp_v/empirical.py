"""SocioPatterns processing migrated from cells 145–150; explicit inputs."""
import numpy as np
import pandas as pd
import networkx as nx
from .networks import build_network_index
from .curvature import compute_weighted_frc
from .features import aggregate_incident_edge_values, rank_feature

def load_step4_empirical_contacts(path):
    """
    Load SocioPatterns contact events using the original
    whitespace-separated five-column format.
    """

    contacts = pd.read_csv(
        path,
        sep=r"\s+",
        header=None,
        dtype=str
    )

    if contacts.shape[1] != 5:
        raise ValueError(
            "Expected five contact-data columns."
        )

    contacts.columns = [
        "t",
        "i",
        "j",
        "class_i",
        "class_j"
    ]

    for column in ("t", "i", "j"):

        values = pd.to_numeric(
            contacts[column],
            errors="raise"
        )

        if (
            not np.isfinite(values).all()
            or not (values == np.floor(values)).all()
        ):
            raise ValueError(
                f"Invalid integer values in {column}."
            )

        contacts[column] = values.astype(np.int64)

    return contacts

def load_step4_empirical_metadata(path):
    """
    Load participant metadata using the original
    whitespace-separated three-column format.
    """

    metadata = pd.read_csv(
        path,
        sep=r"\s+",
        header=None,
        dtype=str
    )

    if metadata.shape[1] != 3:
        raise ValueError(
            "Expected three metadata columns."
        )

    metadata.columns = [
        "id",
        "class",
        "gender"
    ]

    values = pd.to_numeric(
        metadata["id"],
        errors="raise"
    )

    if (
        not np.isfinite(values).all()
        or not (values == np.floor(values)).all()
    ):
        raise ValueError(
            "Invalid participant identifiers."
        )

    metadata["id"] = values.astype(np.int64)

    return metadata
def aggregate_step4_empirical_edges(
    contacts,
    dt_seconds=20
):
    """
    Aggregate repeated pairwise contact events into
    undirected weighted edges.

    Adapted from Section 1 of the RP IV reference notebook.
    """

    uv = np.sort(

        contacts[["i", "j"]].to_numpy(
            dtype=np.int64
        ),

        axis=1
    )

    pairs = pd.DataFrame({

        "u": uv[:, 0],

        "v": uv[:, 1]
    })

    aggregated = (

        pairs.groupby(
            ["u", "v"],
            sort=True
        )

        .size()

        .reset_index(name="count")
    )

    aggregated["duration_s"] = (

        aggregated["count"] * dt_seconds
    )

    return aggregated
def build_step4_empirical_graph(
    edge_table,
    metadata
):
    """
    Construct the static weighted empirical graph.

    Preserves the RP IV reference notebook conventions:
      - observed contact participants only;
      - undirected graph;
      - count and duration edge attributes;
      - maximum-normalised contact weights;
      - metadata attached to observed participants.
    """

    graph = nx.Graph()

    # Preserve original aggregated edge insertion order.

    for row in edge_table.itertuples(index=False):

        graph.add_edge(

            int(row.u),

            int(row.v),

            count=float(row.count),

            duration_s=float(row.duration_s)
        )

    # Attach participant metadata.

    metadata_lookup = (

        metadata.set_index("id")[
            ["class", "gender"]
        ]

        .to_dict(orient="index")
    )

    for node in graph.nodes():

        attributes = metadata_lookup.get(
            node,
            {
                "class": "Unknown",
                "gender": "Unknown"
            }
        )

        graph.nodes[node]["class"] = (

            str(attributes["class"])

            if pd.notna(attributes["class"])

            else "Unknown"
        )

        graph.nodes[node]["gender"] = (

            str(attributes["gender"])

            if pd.notna(attributes["gender"])

            else "Unknown"
        )

    # Recover maximum edge weights.

    max_count = max(

        data["count"]

        for _, _, data in graph.edges(data=True)
    )

    max_duration = max(

        data["duration_s"]

        for _, _, data in graph.edges(data=True)
    )

    if max_count <= 0 or max_duration <= 0:
        raise ValueError(
            "Invalid maximum contact weight."
        )

    # Preserve original normalisation convention.

    for _, _, data in graph.edges(data=True):

        data["w_count_norm"] = (

            data["count"] / max_count
        )

        data["w_dur_norm"] = (

            data["duration_s"] / max_duration
        )

    return graph
def align_step4_empirical_edge_scores(
    edge_scores,
    canonical_edges
):
    """
    Convert an edge-score dictionary into an array
    aligned with the canonical empirical edge order.
    """

    canonical_scores = {}

    for (u, v), score in edge_scores.items():

        edge = (
            min(u, v),
            max(u, v)
        )

        if edge in canonical_scores:
            raise ValueError(
                f"Duplicate edge score: {edge}"
            )

        canonical_scores[edge] = float(score)

    if set(canonical_scores) != set(canonical_edges):
        raise ValueError(
            "Edge-score membership mismatch."
        )

    aligned = np.array([

        canonical_scores[edge]

        for edge in canonical_edges

    ], dtype=np.float64)

    if not np.isfinite(aligned).all():
        raise ValueError(
            "Nonfinite aligned edge scores."
        )

    return aligned

def standardise_step4_empirical_feature(values):

    values = np.asarray(
        values,
        dtype=np.float64
    )

    if not np.isfinite(values).all():
        raise ValueError(
            "Nonfinite structural feature."
        )

    standard_deviation = values.std(ddof=0)

    if standard_deviation <= 1e-12:

        return np.zeros_like(values)

    return (

        values - values.mean()

    ) / standard_deviation

load_contacts = load_step4_empirical_contacts
load_metadata = load_step4_empirical_metadata
aggregate_contacts = aggregate_step4_empirical_edges
build_empirical_graph = build_step4_empirical_graph

def load_empirical_network(contact_path, metadata_path):
    contacts = load_contacts(contact_path)
    metadata = load_metadata(metadata_path)
    if contacts.empty or (contacts.i == contacts.j).any():
        raise ValueError("Expected nonempty contacts without self-loops")
    return build_empirical_graph(aggregate_contacts(contacts), metadata)

def compute_empirical_features(graph):
    index = build_network_index(graph)
    nodes, edges, ei = index["nodes"], index["edges"], index["edge_index"]
    n = len(nodes)
    weights = np.array([graph[u][v]["w_dur_norm"] for u,v in edges])
    frc = compute_weighted_frc(n, ei, weights)
    H = graph.copy()
    for u,v in edges:
        H[u][v]["inverse_contact_distance"] = 1 / H[u][v]["w_dur_norm"]
    eb, ref = [align_step4_empirical_edge_scores(nx.edge_betweenness_centrality(H, normalized=True, weight=key), edges) for key in ("inverse_contact_distance", "duration_s")]
    def incident(x):
        return aggregate_incident_edge_values(x, ei, n)
    neg = np.maximum(0, -frc)
    z = standardise_step4_empirical_feature
    node_df = pd.DataFrame(dict(Node=list(nodes), Node_Index=np.arange(n), Degree=[graph.degree(u) for u in nodes], Strength=incident(weights), FRC_Burden=incident(neg), Incident_FRC=incident(frc), Incident_EB=incident(eb), Incident_EB_Duration=incident(ref)))
    edge_df = pd.DataFrame(dict(Edge_Index=np.arange(len(edges)), Source=[u for u,v in edges], Target=[v for u,v in edges], Source_Index=ei[:,0], Target_Index=ei[:,1], Contact_Weight=weights, FRC=frc, FRC_Z=z(frc), Negative_FRC=neg, Edge_Betweenness=eb, Edge_Betweenness_Z=z(eb), Edge_Betweenness_Duration=ref, Edge_Betweenness_Duration_Z=z(ref), Inverse_Contact_Distance=1/weights))
    return {"nodes":node_df,"edges":edge_df,"metadata":{"family":"HighSchool","realisation_id":0,"n_nodes":n,"n_edges":len(edges),"weight_attribute":"w_dur_norm"}}

def build_empirical_rankings(features):
    nodes, edges = features["nodes"], features["edges"]
    return {"node_rankings":{k:rank_feature(nodes[v]) for k,v in {"FRC":"FRC_Burden","EdgeBetweenness":"Incident_EB","Degree":"Degree","Strength":"Strength"}.items()},"edge_rankings":{k:rank_feature(edges[v],descending=k!="FRC") for k,v in {"FRC":"FRC","EdgeBetweenness":"Edge_Betweenness","ContactWeight":"Contact_Weight"}.items()}}
