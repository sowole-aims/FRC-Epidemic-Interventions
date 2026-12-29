"""Static intervention selection and solver-ready intervention masking."""
from decimal import Decimal, ROUND_FLOOR
import numpy as np
from .initialisation import (validate_nonnegative_integer, validate_population_size, validate_node_indices, make_step4_rng, build_deterministic_initial_state)
from .networks import build_network_index
from .curvature import edge_feature_frc
from .features import edge_feature_edge_betweenness, node_score_from_negative_frc, node_score_from_edge_betweenness

def calculate_vaccination_budget(n_nodes, coverage):
    """
    Calculate floor(coverage * n_nodes).

    Decimal arithmetic avoids floating-point
    boundary errors in configured coverage levels.

    This convention applies to extended experiments.
    """
    n_nodes = validate_population_size(n_nodes)
    if isinstance(coverage, (bool, np.bool_)):
        raise ValueError('Coverage must be a numerical fraction.')
    if not isinstance(coverage, (int, float, np.integer, np.floating, Decimal)):
        raise ValueError('Coverage must be a numerical fraction.')
    coverage_decimal = Decimal(str(coverage))
    if not coverage_decimal.is_finite() or coverage_decimal < 0 or coverage_decimal > 1:
        raise ValueError('Coverage must lie between zero and one.')
    budget = int((coverage_decimal * Decimal(n_nodes)).to_integral_value(rounding=ROUND_FLOOR))
    return budget

def calculate_edge_removal_budget(n_edges, coverage):
    n_edges = validate_nonnegative_integer(n_edges,'n_edges')
    if isinstance(coverage,(bool,np.bool_)): raise ValueError('Invalid coverage')
    try: q = Decimal(str(coverage))
    except Exception as exc: raise ValueError('Invalid coverage') from exc
    if not q.is_finite() or not 0 <= q <= 1: raise ValueError('Invalid coverage')
    return int((Decimal(n_edges)*q).to_integral_value(rounding=ROUND_FLOOR))

def validate_ranking(ranking, size):
    size = validate_nonnegative_integer(size,'size')
    a = np.asarray(ranking)
    if size == 0 and a.shape == (0,): return np.empty(0,dtype=np.int64)
    a = validate_node_indices(a,size,'ranking')
    if len(a)!=size: raise ValueError('Ranking must be a complete permutation')
    return a

def random_ranking(size, *, family, realisation_id, replicate_id, pairing_group_id, kind='node'):
    size = validate_nonnegative_integer(size,'size')
    if kind not in ('node','edge'): raise ValueError('Invalid kind')
    rng = make_step4_rng(pairing_group_id,family,realisation_id,replicate_id,'random_vaccination' if kind=='node' else 'random_edge_removal')
    return rng.permutation(size).astype(np.int64)

def select_targets(ranking, budget, *, size, excluded=None):
    a = validate_ranking(ranking,size)
    budget = validate_nonnegative_integer(budget,'budget')
    if excluded is not None:
        excluded = validate_node_indices(excluded,size,'excluded') if size else validate_ranking(excluded,0)
        a = a[~np.isin(a,excluded)]
    if budget > len(a): raise ValueError('Budget exceeds eligible targets')
    return a[:budget].copy()

def get_intervention_ranking(rankings, strategy, *, kind, size, family, realisation_id=0, replicate_id=0, pairing_group_id=0):
    if kind not in ('node','edge'): raise ValueError('Invalid kind')
    if strategy == 'Random': return random_ranking(size,family=family,realisation_id=realisation_id,replicate_id=replicate_id,pairing_group_id=pairing_group_id,kind=kind)
    registry = rankings[kind+'_rankings']
    aliases = {'EdgeBetweenness': 'EB','EB':'EdgeBetweenness','EndpointDegree':'Degree_Sum','Degree_Sum':'EndpointDegree'}
    key = strategy if strategy in registry else aliases.get(strategy,strategy)
    if key not in registry: raise ValueError('Unknown strategy: '+strategy)
    return validate_ranking(registry[key],size)

def published_vaccination_ranking(G, strategy, *, frc=None, eb=None):
    if strategy == 'FRC': scores = node_score_from_negative_frc(G,edge_feature_frc(G) if frc is None else frc)
    elif strategy in ('EB','EdgeBetweenness'): scores = node_score_from_edge_betweenness(G,edge_feature_edge_betweenness(G) if eb is None else eb)
    else: raise ValueError('Unknown published strategy')
    idx = build_network_index(G)['node_to_idx']
    return np.array([idx[u] for u,_ in sorted(scores.items(),key=lambda kv:-kv[1])],dtype=np.int64)

def build_published_initial_state(G, seed_indices, strategy='FRC', budget=0, *, ranking=None):
    seeds = validate_node_indices(seed_indices,len(G),'seed_indices')
    if ranking is None: ranking = published_vaccination_ranking(G,strategy)
    vaccinated = select_targets(ranking,budget,size=len(G),excluded=seeds)
    state = build_deterministic_initial_state(len(G),seeds,vaccinated)
    state['metadata']['initialisation_protocol'] = 'published_seed_exclusion'
    return state


def apply_edge_removal(B, graph, removed_indices, *, weight_attribute=None):
    """Mask canonical undirected edges without modifying or renormalising B.

    Returns a CSR matrix and accounting metadata. Zero-rate edges are valid.
    """
    from scipy import sparse
    if graph.is_directed() or graph.is_multigraph() or any(u == v for u,v in graph.edges()):
        raise ValueError('Expected simple undirected loop-free graph')
    idx = build_network_index(graph)
    n, m = idx['n_nodes'], idx['n_edges']
    raw = np.asarray(removed_indices)
    if raw.ndim != 1 or (raw.size and (not np.issubdtype(raw.dtype,np.integer) or np.any(raw<0) or np.any(raw>=m) or len(np.unique(raw))!=len(raw))):
        raise ValueError('Invalid removed edge indices')
    targets = raw.astype(np.int64)
    if np.iscomplexobj(B): raise ValueError('Complex transmission rates')
    A = sparse.csr_matrix(B, dtype=float, copy=True)
    A.sum_duplicates(); A.eliminate_zeros(); A.sort_indices()
    if A.shape != (n,n) or not np.isfinite(A.data).all() or np.any(A.data<0) or np.any(A.diagonal()) or (A-A.T).nnz:
        raise ValueError('Invalid symmetric transmission matrix')
    ei = idx['edge_index']; u,v = ei.T
    support = sparse.csr_matrix((np.ones(2*m),(np.r_[u,v],np.r_[v,u])),shape=(n,n))
    if (A-A.multiply(support)).nnz: raise ValueError('Transmission outside graph support')
    weights = np.ones(m) if weight_attribute is None else np.asarray([graph[a][b][weight_attribute] for a,b in idx['edges']],dtype=float)
    if not np.isfinite(weights).all() or np.any(weights<=0): raise ValueError('Invalid contact weights')
    x,y = ei[targets].T
    mask = sparse.csr_matrix((np.ones(2*len(targets)),(np.r_[x,y],np.r_[y,x])),shape=(n,n))
    removed = A.multiply(mask)
    out = (A-removed).tocsr(); out.eliminate_zeros(); out.sort_indices()
    total_w = float(weights.sum()); removed_w = float(weights[targets].sum())
    return out, dict(removed_indices=targets.copy(), removed_edges=len(targets), remaining_edges=m-len(targets), removed_contact_weight=removed_w, total_contact_weight=total_w, removed_contact_fraction=removed_w/total_w if total_w else 0., removed_transmission_intensity=float(removed.sum()), baseline_transmission_intensity=float(A.sum()), remaining_transmission_intensity=float(out.sum()), renormalised=False)


def prepare_vaccination(n_nodes, exposure_indices, vaccinated_indices, *, vaccine_efficacy=1.):
    """Solver-ready matched initial states; vaccination acts through initial immunity."""
    from .initialisation import build_stochastic_initial_state
    deterministic = build_deterministic_initial_state(n_nodes, exposure_indices, vaccinated_indices, vaccine_efficacy)
    stochastic = build_stochastic_initial_state(n_nodes, exposure_indices, vaccinated_indices, vaccine_efficacy)
    return dict(deterministic=deterministic, stochastic=stochastic, initial_immunity=deterministic['initial_immunity'])
