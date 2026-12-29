"""Final integration: historical reproduction and validated atomic checkpoints."""
import hashlib
import json
import os
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
from .config import PUBLISHED_CONFIG
from .networks import load_network
from .transmission import get_transmission_matrix
from .calibration import calibrate_beta0
from .initialisation import published_seed_indices
from .interventions import build_published_initial_state, published_vaccination_ranking
from .solvers import solve_published_euler, solve_deterministic
from .storage import implementation_signature


def run_published(family, budgets=None, *, adaptive=False):
    """One unique historical seed set; nominal repetitions are not independent."""
    c=PUBLISHED_CONFIG; G=load_network(family,protocol='published'); n=len(G)
    Q=get_transmission_matrix(G,'FRC',protocol='published',beta0=1.)
    beta=calibrate_beta0(Q,c['beta0'],c['gamma']); B=Q*beta
    seeds=published_seed_indices(G,c['n_initial_infected'])
    t=np.linspace(0,c['t_max'],c['n_time_points']); rows=[]
    budgets=list(c['vaccination_budgets'] if budgets is None else budgets)
    if len(set(budgets))!=len(budgets): raise ValueError('Duplicate budgets')
    solver=solve_deterministic if adaptive else solve_published_euler
    initial=build_published_initial_state(G,seeds,budget=0)
    base=solver(B,initial,t,c['gamma'])
    for strategy in c['vaccination_strategies']:
        ranking=published_vaccination_ranking(G,strategy)
        for budget in budgets:
            state=build_published_initial_state(G,seeds,strategy,budget,ranking=ranking)
            result=base if budget==0 else solver(B,state,t,c['gamma'])
            r=float(result['R'][-1]); z=float(result['Z'][-1]); delta=float(base['Z'][-1]-z)
            rows.append(dict(family=family,strategy=strategy,budget=budget,beta0=beta,solver=result['method'],seed_indices=','.join(map(str,seeds)),unique_seed_sets=1,nominal_reps=c['n_reps'],terminal_recovered_fraction=r,cumulative_fraction=z,historical_clipped_reduction=max(0.,float(base['R'][-1]-r)),corrected_signed_reduction=delta,cases_averted=n*delta,horizon_complete=result['horizon_complete'],terminal_active=result['terminal_active'],baseline_complete=base['horizon_complete']))
    return pd.DataFrame(rows)


def validate_matched(frame, scenarios, *, replicates, require_complete=True, replicate_start=0):
    """Validate one prepared batch (one network, solver and pairing group)."""
    if not isinstance(replicates,int) or replicates<1: raise ValueError('Invalid replicate count')
    expected={('baseline','None',0.),*map(tuple,scenarios)}
    if len(frame)!=replicates*len(expected): raise ValueError('Wrong row count')
    for col in ('family','realisation_id','pairing_group_id','solver'):
        if frame[col].nunique(dropna=False)!=1: raise ValueError('Mixed batch: '+col)
    if set(frame.replicate_id)!=set(range(replicate_start,replicate_start+replicates)): raise ValueError('Wrong replicate identifiers')
    for _,g in frame.groupby('replicate_id'):
        keys=list(zip(g.kind,g.strategy,g.coverage))
        if len(keys)!=len(set(keys)) or set(keys)!=expected: raise ValueError('Missing or duplicate scenarios')
        if g.horizon.nunique()!=1: raise ValueError('Unmatched horizons')
        if not np.isfinite(g[['cumulative_cases','cumulative_fraction','cases_averted','terminal_active','horizon']].to_numpy(float)).all(): raise ValueError('Nonfinite outcomes')
        if not g.cumulative_fraction.between(-1e-8,1+1e-8).all(): raise ValueError('Invalid fraction')
        baseline=g.loc[g.kind=='baseline','cumulative_cases'].iloc[0]
        if not np.allclose(g.cases_averted,baseline-g.cumulative_cases,atol=1e-7): raise ValueError('Incorrect paired effects')
        if require_complete and not g.horizon_complete.eq(True).all(): raise ValueError('Incomplete epidemic')
    return True


def checkpoint_batch(root, experiment, batch_id, configuration, compute, validate):
    """Atomic JSON envelope; caller supplies all scientific inputs in configuration.

    Resume only on identical configuration and implementation. Single writer per batch.
    """
    if experiment not in {f'E{i}' for i in range(1,9)}: raise ValueError('Unknown experiment')
    if not isinstance(batch_id,str) or not batch_id or not all(c.isalnum() or c in '-_' for c in batch_id): raise ValueError('Invalid batch identifier')
    metadata=dict(experiment=experiment,batch_id=batch_id,configuration=configuration,implementation=implementation_signature())
    canonical=lambda x: json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False)
    key=hashlib.sha256(canonical(metadata).encode()).hexdigest()
    path=Path(root)/experiment/(batch_id+'-'+key+'.json'); path.parent.mkdir(parents=True,exist_ok=True)
    def check(df):
        if validate(df) is False: raise ValueError('Batch validation failed')
    if path.exists():
        envelope=json.loads(path.read_text()); payload=envelope['results']
        if envelope['key']!=key or hashlib.sha256(payload.encode()).hexdigest()!=envelope['sha256']: raise ValueError('Checkpoint integrity failure')
        from io import StringIO
        df=pd.read_json(StringIO(payload),orient='table'); check(df); return df,True,path
    df=compute(); check(df); payload=df.to_json(orient='table',index=False,double_precision=15)
    envelope=dict(key=key,metadata=metadata,results=payload,sha256=hashlib.sha256(payload.encode()).hexdigest())
    fd,tmp=tempfile.mkstemp(dir=path.parent)
    try:
        with os.fdopen(fd,'w') as f: f.write(canonical(envelope)); f.flush(); os.fsync(f.fileno())
        os.replace(tmp,path)
    finally:
        if os.path.exists(tmp): os.unlink(tmp)
    return df,False,path
