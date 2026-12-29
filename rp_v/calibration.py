"""Spectral diagnostics and original lower-threshold calibration."""
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import eigsh
from .transmission import _scalar

def _matrix(B):
    B=sparse.csr_matrix(B,dtype=float)
    if B.shape[0]!=B.shape[1] or not np.isfinite(B.data).all() or np.any(B.data<0) or np.any(B.diagonal()!=0) or (B-B.T).nnz:
        raise ValueError('Expected symmetric nonnegative zero-diagonal matrix')
    return B

def spectral_radius(B):
    B=_matrix(B); n=B.shape[0]
    if not B.nnz or not n: return 0.
    scale=float(B.data.max())
    if scale==0: return 0.
    A=B/scale
    rho=float(np.linalg.eigvalsh(A.toarray())[-1]) if n<=3 else float(eigsh(A,k=1,which='LA',return_eigenvectors=False,v0=np.ones(n),tol=1e-12)[0])
    return rho*scale

def calibrate_beta0(Q,beta0=.3,gamma=.1):
    beta0=_scalar(beta0,'beta0'); gamma=_scalar(gamma,'gamma'); rho=spectral_radius(Q)
    return max(beta0,1.1*gamma/max(1e-12,rho)) if rho>0 else beta0

def transmission_diagnostics(B,gamma=.1,dt=.1,s0=1.):
    B=_matrix(B); gamma=_scalar(gamma,'gamma'); dt=_scalar(dt,'dt'); s0=_scalar(s0,'s0')
    if s0>1 or gamma==0 or dt==0: raise ValueError('Require gamma, dt > 0 and s0 <= 1')
    rho=spectral_radius(B); row=float(np.asarray(B.sum(axis=1)).max(initial=0))
    return dict(spectral_radius=rho, spectral_reproduction_indicator=s0*rho/gamma, linear_growth_rate=s0*rho-gamma, maximum_row_sum=row, euler_eta=dt*row, euler_sufficient_condition=dt*row<=1 and dt*gamma<=1, sufficient_dt_bound=min(1/gamma,1/row if row else float('inf')))
