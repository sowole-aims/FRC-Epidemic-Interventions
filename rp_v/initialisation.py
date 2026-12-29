"""Initialisation migrated from STEP 4.4.2–4.4.9; no global RNG mutation."""
import random
from numbers import Integral
import numpy as np
import networkx as nx
from .config import NETWORK_IDS, SEED, EPIDEMIC_CONFIG, EMPIRICAL_CONFIG
from .curvature import edge_feature_frc
from .features import edge_feature_edge_betweenness
from .networks import build_network_index
STATE_S, STATE_I, STATE_R = 0, 1, 2
STEP4_RANDOM_STREAM_IDS = dict(exposure_selection=0, random_vaccination=1, random_edge_removal=2, stochastic_transmission=3, stochastic_recovery=4)
STEP4_INITIALISATION_CONFIG = {'master_seed': SEED}
STEP4_FAMILIES = ('ER','WS','BA','PLC')
STEP4_SIMULATION_PROTOCOLS = {'synthetic': EPIDEMIC_CONFIG, 'empirical': EMPIRICAL_CONFIG}

def validate_nonnegative_integer(value, name):
    if not isinstance(value, Integral) or isinstance(value, (bool, np.bool_)) or value < 0:
        raise ValueError(f'{name} must be a nonnegative integer.')
    return int(value)

def make_step4_rng(pairing_group_id, family, realisation_id, replicate_id, stream, master_seed=None):
    """
    Construct a reproducible random number generator.

    Use the same pairing_group_id for scenarios that
    must share common exposure sets.

    This function does not modify NumPy's global RNG.
    """
    if family not in NETWORK_IDS:
        raise ValueError(f'Unknown network family: {family}')
    if stream not in STEP4_RANDOM_STREAM_IDS:
        raise ValueError(f'Unknown random stream: {stream}')
    if master_seed is None:
        master_seed = STEP4_INITIALISATION_CONFIG['master_seed']
    seed_components = [validate_nonnegative_integer(master_seed, 'master_seed'), validate_nonnegative_integer(pairing_group_id, 'pairing_group_id'), validate_nonnegative_integer(NETWORK_IDS[family], 'network_id'), validate_nonnegative_integer(realisation_id, 'realisation_id'), validate_nonnegative_integer(replicate_id, 'replicate_id'), STEP4_RANDOM_STREAM_IDS[stream]]
    seed_sequence = np.random.SeedSequence(seed_components)
    return np.random.Generator(np.random.PCG64(seed_sequence))

def validate_population_size(n_nodes):
    n_nodes = validate_nonnegative_integer(n_nodes, 'n_nodes')
    if n_nodes == 0:
        raise ValueError('Population size must be positive.')
    return n_nodes

def validate_node_indices(indices, n_nodes, name='node_indices'):
    """
    Validate unique integer node indices.

    Empty index sets are permitted.
    """
    n_nodes = validate_population_size(n_nodes)
    indices = np.asarray(indices)
    if indices.ndim != 1:
        raise ValueError(f'{name} must be one-dimensional.')
    if indices.size == 0:
        return np.empty(0, dtype=np.int64)
    if not np.issubdtype(indices.dtype, np.integer):
        raise ValueError(f'{name} must contain integer indices.')
    if np.any(indices < 0) or np.any(indices >= n_nodes):
        raise ValueError(f'{name} contains out-of-range indices.')
    if np.unique(indices).size != indices.size:
        raise ValueError(f'{name} contains duplicate indices.')
    return indices.astype(np.int64, copy=True)

def select_common_exposure_indices(n_nodes, n_targets, rng):
    """
    Sample potential initial infection targets
    uniformly without replacement.

    Vaccination is deliberately not considered here.
    """
    n_nodes = validate_population_size(n_nodes)
    n_targets = validate_nonnegative_integer(n_targets, 'n_targets')
    if n_targets > n_nodes:
        raise ValueError('Initial exposure targets exceed population.')
    if not isinstance(rng, np.random.Generator):
        raise TypeError('rng must be a NumPy Generator.')
    exposure_indices = rng.choice(n_nodes, size=n_targets, replace=False)
    exposure_indices = np.sort(exposure_indices)
    return validate_node_indices(exposure_indices, n_nodes, name='exposure_indices')

def generate_common_exposure_set(family, n_nodes, realisation_id, replicate_id, pairing_group_id, protocol='synthetic', n_targets=None):
    """
    Generate a reproducible common exposure set.

    Supported protocols:
        synthetic
        empirical

    Published replication requires its original
    negative-FRC max-min selection procedure.
    """
    if protocol not in {'synthetic', 'empirical'}:
        raise ValueError('Common uniform exposure selection is restricted to synthetic and empirical protocols.')
    if protocol == 'empirical' and family != 'HighSchool':
        raise ValueError('The empirical protocol requires HighSchool.')
    if protocol == 'synthetic' and family not in STEP4_FAMILIES:
        raise ValueError('The synthetic protocol requires a synthetic network family.')
    if n_targets is None:
        n_targets = STEP4_SIMULATION_PROTOCOLS[protocol]['n_initial_infected']
    rng = make_step4_rng(pairing_group_id=pairing_group_id, family=family, realisation_id=realisation_id, replicate_id=replicate_id, stream='exposure_selection')
    return select_common_exposure_indices(n_nodes=n_nodes, n_targets=n_targets, rng=rng)

def construct_initial_exposure_accounting(n_nodes, exposure_indices, vaccinated_indices=None, vaccine_efficacy=1.0):
    """
    Construct initial exposure and immunity accounting.

    Assumptions:
        - Vaccination occurs before exposure.
        - Vaccination is fully effective.
        - Blocked exposures are not reassigned.
        - No previous infection-induced immunity exists.
    """
    n_nodes = validate_population_size(n_nodes)
    if vaccine_efficacy != 1.0:
        raise ValueError('This initialisation procedure currently requires fully effective vaccination.')
    exposure_indices = validate_node_indices(exposure_indices, n_nodes, name='exposure_indices')
    if vaccinated_indices is None:
        vaccinated_indices = np.empty(0, dtype=np.int64)
    vaccinated_indices = validate_node_indices(vaccinated_indices, n_nodes, name='vaccinated_indices')
    blocked_exposure_indices = np.intersect1d(exposure_indices, vaccinated_indices, assume_unique=True)
    infected_indices = np.setdiff1d(exposure_indices, vaccinated_indices, assume_unique=True)
    susceptible_mask = np.ones(n_nodes, dtype=bool)
    susceptible_mask[vaccinated_indices] = False
    susceptible_mask[infected_indices] = False
    susceptible_indices = np.flatnonzero(susceptible_mask)
    n_exposed = int(exposure_indices.size)
    n_vaccinated = int(vaccinated_indices.size)
    n_blocked = int(blocked_exposure_indices.size)
    n_infected = int(infected_indices.size)
    n_susceptible = int(susceptible_indices.size)
    if n_exposed != n_infected + n_blocked:
        raise RuntimeError('Initial exposure accounting violated.')
    if n_susceptible + n_infected + n_vaccinated != n_nodes:
        raise RuntimeError('Initial population conservation violated.')
    if np.intersect1d(infected_indices, vaccinated_indices).size != 0:
        raise RuntimeError('Vaccinated and infected sets overlap.')
    return {'n_nodes': n_nodes, 'exposure_indices': exposure_indices.copy(), 'vaccinated_indices': vaccinated_indices.copy(), 'blocked_exposure_indices': blocked_exposure_indices.copy(), 'infected_indices': infected_indices.copy(), 'susceptible_indices': susceptible_indices.copy(), 'n_exposure_targets': n_exposed, 'n_vaccinated': n_vaccinated, 'n_blocked_exposures': n_blocked, 'n_initial_infected': n_infected, 'n_initial_susceptible': n_susceptible, 'n_initial_recovered': n_vaccinated, 'initial_immunity': float(n_vaccinated), 'realised_vaccination_coverage': n_vaccinated / n_nodes, 'initial_epidemic_cases': n_infected, 'zero_initial_infections': n_infected == 0}

def build_deterministic_initial_state(n_nodes, exposure_indices, vaccinated_indices=None, vaccine_efficacy=1.0):
    a = construct_initial_exposure_accounting(n_nodes, exposure_indices, vaccinated_indices, vaccine_efficacy)
    S = np.ones(n_nodes, dtype=np.float64)
    I = np.zeros_like(S); R = np.zeros_like(S)
    S[a['vaccinated_indices']] = 0; R[a['vaccinated_indices']] = 1
    S[a['infected_indices']] = 0; I[a['infected_indices']] = 1
    mask = R.astype(bool); mask.setflags(write=False)
    return dict(S=S,I=I,R=R,initial_immunity=a['initial_immunity'],vaccinated_mask=mask,metadata=a)

def build_stochastic_initial_state(n_nodes, exposure_indices, vaccinated_indices=None, vaccine_efficacy=1.0):
    a = construct_initial_exposure_accounting(n_nodes, exposure_indices, vaccinated_indices, vaccine_efficacy)
    states = np.full(n_nodes, STATE_S, dtype=np.int8)
    states[a['vaccinated_indices']] = STATE_R
    states[a['infected_indices']] = STATE_I
    return dict(states=states,initial_immunity=a['initial_immunity'],metadata=a)

def pick_seeds_negfrc_maxmin(G, k, frc=None, *, rng=None, eb=None):
    """Original candidate order and tie semantics; cache single-source distances."""
    k = validate_nonnegative_integer(k,'k')
    if k > len(G): raise ValueError('Too many seeds')
    if not k: return []
    if rng is None: rng = random.Random(SEED)
    if frc is None: frc = edge_feature_frc(G)
    neg_nodes = set()
    for (u,v), f in frc.items():
        if f < 0: neg_nodes.add(u); neg_nodes.add(v)
    cand = list(neg_nodes) if neg_nodes else list(G.nodes())
    if eb is None: eb = edge_feature_edge_betweenness(G)
    by_bridge = sorted(cand,key=lambda u: sum(eb.get(tuple(sorted((u,v))),0.) for v in G.neighbors(u)),reverse=True)
    chosen = [by_bridge[0]]
    distances = [nx.single_source_shortest_path_length(G,chosen[0])]
    while len(chosen) < k:
        best_u,best_d = None,-1
        for u in cand:
            if u in chosen: continue
            d = min((d[u] for d in distances if u in d),default=0)
            if d > best_d: best_u,best_d = u,d
        if best_u is None: best_u = rng.choice([x for x in G.nodes() if x not in chosen])
        chosen.append(best_u)
        distances.append(nx.single_source_shortest_path_length(G,best_u))
    return chosen

def published_seed_indices(G, k=6, **kwargs):
    """Align historical seed labels to the canonical R4 matrix order."""
    idx = build_network_index(G)['node_to_idx']
    return np.array([idx[u] for u in pick_seeds_negfrc_maxmin(G,k,**kwargs)],dtype=np.int64)
