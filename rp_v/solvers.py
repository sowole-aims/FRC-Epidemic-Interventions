"""Separate historical Euler and adaptive deterministic SIR protocols."""
import numpy as np
from scipy import sparse
from scipy.integrate import solve_ivp


def _inputs(B, initial, tvec, gamma):
    B = sparse.csr_matrix(B, dtype=float, copy=True)
    B.sum_duplicates(); B.eliminate_zeros()
    n = B.shape[0]
    if n == 0 or B.shape != (n,n) or not np.isfinite(B.data).all() or (B.data < 0).any():
        raise ValueError('Expected nonempty square nonnegative finite transmission matrix')
    y = np.stack([np.asarray(initial[k], dtype=float) for k in ('S','I','R')])
    if y.shape != (3,n) or not np.isfinite(y).all() or (y<0).any() or (y>1).any() or not np.allclose(y.sum(axis=0),1,rtol=0,atol=1e-12):
        raise ValueError('Invalid initial SIR state')
    t = np.asarray(tvec,dtype=float)
    if t.ndim != 1 or len(t)<2 or not np.isfinite(t).all() or not (np.diff(t)>0).all():
        raise ValueError('Expected strictly increasing finite time grid')
    gamma = float(gamma)
    if not np.isfinite(gamma) or gamma<0: raise ValueError('Invalid recovery rate')
    return B,y,t,gamma


def _result(t, states, method, gamma, threshold, store_nodes, nfev):
    pop = states.mean(axis=2)
    immunity = float(pop[0,2])
    result = dict(t=t.copy(), S=pop[:,0], I=pop[:,1], R=pop[:,2], Z=pop[:,1]+pop[:,2]-immunity,
                  initial_immunity=immunity, method=method, gamma=gamma, nfev=nfev,
                  mass_error=float(np.max(np.abs(states.sum(axis=1)-1))), minimum_state=float(states.min()),
                  terminal_active=float(pop[-1,1]), horizon_complete=bool(pop[-1,1]<=threshold), extinction_threshold=threshold)
    if store_nodes: result['node_states']=states
    return result


def solve_published_euler(B, initial, tvec, gamma=.1, *, store_nodes=False):
    """Historical clipping and EPS renormalisation; dense matvec for fidelity."""
    B,y,t,gamma=_inputs(B,initial,tvec,gamma)
    dt=t[1]-t[0]
    if not np.allclose(np.diff(t),dt,rtol=1e-10,atol=1e-12): raise ValueError('Historical solver requires uniform grid')
    B=B.toarray(); states=np.empty((len(t),3,B.shape[0])); states[0]=y
    for k in range(len(t)-1):
        S,I,R=states[k]; incidence=S*(B@I)
        next_y=np.clip(states[k]+dt*np.stack([-incidence,incidence-gamma*I,gamma*I]),0,1)
        states[k+1]=next_y/(next_y.sum(axis=0)+1e-12)
    return _result(t,states,'published_euler',gamma,1e-6,store_nodes,len(t)-1)


def solve_deterministic(B, initial, tvec, gamma=.1, *, method='RK45', rtol=1e-8, atol=1e-11, store_nodes=False, extinction_threshold=1e-6, mass_tolerance=1e-8, negativity_tolerance=1e-9, max_step=np.inf):
    """Adaptive sparse SIR; fail on invalid solution, never clip or renormalise.

    Fixed reporting horizon; horizon_complete is a terminal prevalence diagnostic.
    Radau/BDF use a sparse analytic Jacobian for stiff cases.
    """
    B,y,t,gamma=_inputs(B,initial,tvec,gamma); n=B.shape[0]
    if method not in ('RK45','DOP853','Radau','BDF'): raise ValueError('Unsupported method')
    for v in (rtol,atol,mass_tolerance,negativity_tolerance,extinction_threshold):
        if not np.isfinite(v) or v<=0: raise ValueError('Tolerances must be positive and finite')
    if np.isnan(max_step) or max_step<=0: raise ValueError('Invalid max_step')
    def rhs(_,x):
        S,I,R=x.reshape(3,n); incidence=S*(B@I)
        return np.concatenate((-incidence,incidence-gamma*I,gamma*I))
    def jac(_,x):
        S,I,R=x.reshape(3,n); D=sparse.diags(B@I); A=sparse.diags(S)@B; Q=gamma*sparse.eye(n,format='csr'); O=sparse.csr_matrix((n,n))
        return sparse.bmat([[-D,-A,O],[D,A-Q,O],[O,Q,O]],format='csc')
    kw={'jac':jac} if method in ('Radau','BDF') else {}
    sol=solve_ivp(rhs,(t[0],t[-1]),y.ravel(),t_eval=t,method=method,rtol=rtol,atol=atol,max_step=max_step,**kw)
    if not sol.success or len(sol.t)!=len(t): raise RuntimeError('SIR integration failed: '+sol.message)
    states=sol.y.T.reshape(len(t),3,n)
    if not np.isfinite(states).all(): raise RuntimeError('Nonfinite SIR solution')
    result=_result(t,states,method,gamma,extinction_threshold,store_nodes,sol.nfev)
    if result['mass_error']>mass_tolerance or result['minimum_state'] < -negativity_tolerance or states.max()>1+negativity_tolerance:
        raise RuntimeError('SIR solution violates conservation or bounds; tighten tolerances or change method')
    return result


def solve_stochastic(B, initial, tvec, gamma=.1, *, transmission_rng, recovery_rng, store_nodes=False):
    """Synchronous discrete-time hazard SIR; fresh paired streams per scenario.

    Draw one uniform per canonical node per stream per active step, regardless
    of eligibility. Newly infected nodes cannot recover until the next step.
    Exact extinction is absorbing; remaining reporting points are filled.
    """
    from .initialisation import STATE_S, STATE_I, STATE_R
    x = np.asarray(initial['states'])
    if x.ndim != 1 or not np.isin(x, [STATE_S, STATE_I, STATE_R]).all():
        raise ValueError('Invalid discrete SIR states')
    B, _, t, gamma = _inputs(B, dict(S=x==STATE_S,I=x==STATE_I,R=x==STATE_R), tvec, gamma)
    if not isinstance(transmission_rng,np.random.Generator) or not isinstance(recovery_rng,np.random.Generator) or transmission_rng is recovery_rng:
        raise ValueError('Two distinct numpy Generator streams required')
    x=x.astype(np.int8,copy=True); n=len(x)
    counts=np.empty((len(t),3),dtype=np.int64)
    nodes=np.empty((len(t),n),dtype=np.int8) if store_nodes else None
    initial_r=int(np.count_nonzero(x==STATE_R)); extinction_time=None
    for k in range(len(t)):
        counts[k]=np.bincount(x,minlength=3)
        if store_nodes: nodes[k]=x
        if counts[k,1]==0:
            extinction_time=float(t[k]); counts[k:]=counts[k]
            if store_nodes: nodes[k:]=x
            break
        if k==len(t)-1: break
        dt=t[k+1]-t[k]; infected=x==STATE_I
        with np.errstate(over='ignore'):
            p=-np.expm1(-dt*(B@infected.astype(float)))
            q=-np.expm1(-dt*gamma)
        new=(x==STATE_S)&(transmission_rng.random(n)<p)
        recovered=infected&(recovery_rng.random(n)<q)
        x[new]=STATE_I; x[recovered]=STATE_R
    pop=counts/n
    result=dict(t=t.copy(),S=pop[:,0],I=pop[:,1],R=pop[:,2],Z=(counts[:,1]+counts[:,2]-initial_r)/n,
                counts=counts,initial_immunity=initial_r/n,method='synchronous_hazard',gamma=gamma,
                terminal_active=float(pop[-1,1]),horizon_complete=extinction_time is not None,
                extinction_time=extinction_time, mass_error=0.0)
    if store_nodes: result['node_states']=nodes
    return result
