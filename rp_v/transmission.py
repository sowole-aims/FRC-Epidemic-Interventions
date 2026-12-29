"""Consolidated STEP 4 mapping, normalisation and sparse construction."""
import math
import numpy as np
from scipy import sparse
from scipy.special import logsumexp
from .networks import build_network_index
from .curvature import edge_feature_frc
from .features import standardize_edge_feature, compute_structural_features
from .empirical import compute_empirical_features

COLUMNS = {'FRC':'FRC', 'Degree':'Log_Degree_Product', 'EdgeBetweenness':'Edge_Betweenness', 'Eigenvector':'Endpoint_Eigenvector', 'WeightedFRC':'FRC'}
POLICIES = {'published':('FRC',), 'synthetic':('Uniform','FRC','Degree','EdgeBetweenness','Eigenvector'), 'empirical':('ContactWeighted','WeightedFRC')}
DEFAULT_NORMALISATION = {'published':'none','synthetic':'mean_edge_modifier','empirical':'contact_weighted_mean'}

def _scalar(value, name):
    value = float(value)
    if not math.isfinite(value) or value < 0:
        raise ValueError(f'{name} must be finite and nonnegative')
    return value

def _positive(values):
    a = np.asarray(values, dtype=float)
    if a.ndim != 1 or not np.all(np.isfinite(a)) or np.any(a <= 0):
        raise ValueError('Expected a finite positive vector')
    return a

def standardise(values):
    x = np.asarray(values, dtype=float)
    if x.ndim != 1 or not np.isfinite(x).all():
        raise ValueError('Expected finite one-dimensional feature')
    if not x.size or np.all(x == x[0]):
        return np.zeros_like(x)
    with np.errstate(over='raise', invalid='raise', divide='raise'):
        sd = x.std(ddof=0)
        if sd == 0 or not np.isfinite(sd):
            raise FloatingPointError('Invalid feature variance')
        return (x-x.mean())/sd

def exponential_modifier(z, alpha=1., published=False):
    alpha = _scalar(alpha, 'alpha')
    z = np.asarray(z, dtype=float)
    if z.ndim != 1 or not np.isfinite(z).all():
        raise ValueError('Invalid standardised feature')
    with np.errstate(over='raise', invalid='raise'):
        x = alpha*z
        q = np.array([math.exp(float(v)) for v in x]) if published else np.exp(x)
    return _positive(q)

def normalise_modifiers(q, weights, policy):
    q, w = _positive(q), _positive(weights)
    if q.shape != w.shape: raise ValueError('Weight shape mismatch')
    if policy not in ('none','mean_edge_modifier','contact_weighted_mean'):
        raise ValueError('Unknown normalisation')
    if policy == 'none' or not q.size: factor = 1.
    elif np.all(q == q[0]): factor = float(q[0])
    elif policy == 'mean_edge_modifier' or np.all(w == w[0]):
        scale = float(q.max()); factor = scale * (math.fsum(q/scale)/len(q))
    else:
        factor = math.exp(float(logsumexp(np.log(w)+np.log(q))-logsumexp(np.log(w))))
    if not math.isfinite(factor) or factor <= 0: raise FloatingPointError('Invalid normalisation factor')
    with np.errstate(over='raise', invalid='raise', divide='raise'):
        return _positive(q/factor), factor

def prepare_transmission(graph, mechanism='FRC', *, protocol='synthetic', alpha=1., normalisation=None, features=None):
    if protocol not in POLICIES or mechanism not in POLICIES[protocol]:
        raise ValueError('Unsupported protocol/mechanism')
    if graph.is_directed() or graph.is_multigraph() or any(u==v for u,v in graph.edges()):
        raise ValueError('Expected simple undirected loop-free graph')
    alpha = _scalar(alpha,'alpha')
    policy = DEFAULT_NORMALISATION[protocol] if normalisation is None else normalisation
    if protocol == 'published' and policy != 'none': raise ValueError('Published protocol requires no normalisation')
    if protocol == 'synthetic' and policy not in ('none','mean_edge_modifier'): raise ValueError('Invalid synthetic normalisation')
    if protocol == 'empirical' and policy not in ('none','contact_weighted_mean'): raise ValueError('Invalid empirical normalisation')
    idx = build_network_index(graph); edges = idx['edges']; m = len(edges)
    w = _positive([graph[u][v]['w_dur_norm'] for u,v in edges]) if protocol=='empirical' else np.ones(m)
    if mechanism in ('Uniform','ContactWeighted') or not m: z = np.zeros(m)
    elif protocol == 'published':
        raw = edge_feature_frc(graph); zd = standardize_edge_feature(raw)
        z = np.array([zd[e] for e in edges])
    else:
        if features is None:
            features = compute_empirical_features(graph) if protocol=='empirical' else compute_structural_features(graph, 'synthetic')
        table = features['edges']
        if list(zip(table.Source,table.Target)) != list(edges) or list(features['nodes'].Node) != list(idx['nodes']):
            raise ValueError('Feature alignment mismatch')
        z = standardise(table[COLUMNS[mechanism]].to_numpy())
    q = exponential_modifier(z,alpha,protocol=='published')
    qn, factor = normalise_modifiers(q,w,policy)
    with np.errstate(over='raise',invalid='raise'):
        intensity = _positive(w*qn)
    return dict(idx, protocol=protocol, mechanism=mechanism, alpha=alpha, normalisation=policy, standardised_feature=z, original_modifier=q, normalised_modifier=qn, contact_weights=w, dimensionless_intensity=intensity, normalisation_factor=factor, renormalise_after_intervention=False)

def build_transmission_matrix(prepared, beta0=0.3, matrix_format='csr'):
    beta0 = _scalar(beta0,'beta0')
    if matrix_format not in ('csr','dense'): raise ValueError('Invalid matrix format')
    n = prepared['n_nodes']; ei = np.asarray(prepared['edge_index']); q = _positive(prepared['dimensionless_intensity'])
    if ei.shape != (len(q),2) or not np.issubdtype(ei.dtype,np.integer) or np.any(ei<0) or np.any(ei>=n) or np.any(ei[:,0]>=ei[:,1]) or len(set(map(tuple,ei)))!=len(q):
        raise ValueError('Invalid canonical edge indices')
    with np.errstate(over='raise',invalid='raise'):
        rates = beta0*q
    if beta0>0: _positive(rates)
    u,v=ei.T
    B=sparse.csr_matrix((np.r_[rates,rates],(np.r_[u,v],np.r_[v,u])),shape=(n,n))
    B.eliminate_zeros()
    return B if matrix_format=='csr' else B.toarray()

def get_transmission_matrix(graph, mechanism='FRC', *, beta0=.3, matrix_format='csr', return_metadata=False, **kwargs):
    p=prepare_transmission(graph,mechanism,**kwargs)
    B=build_transmission_matrix(p,beta0,matrix_format)
    return (B,p) if return_metadata else B
