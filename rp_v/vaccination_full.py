"""E2 batch validation and independently reconstructed target identities."""
import hashlib
import numpy as np
from .initialisation import generate_common_exposure_set
from .interventions import get_intervention_ranking
from .readiness import validate_matched

def fingerprint(indices):
    return hashlib.sha256(np.asarray(sorted(indices),dtype='<i8').tobytes()).hexdigest()

def audit_batch(df, scenarios, ranks, family, start, count, group, n=1000, tolerance=1e-6, attach=False):
    validate_matched(df,scenarios,replicates=count,replicate_start=start)
    if not (df.family.eq(family)&df.realisation_id.eq(0)&df.pairing_group_id.eq(group)&df.solver.eq('deterministic')).all(): raise ValueError('Wrong batch identity')
    if not (df.window_complete.eq(True)&df.window_change.between(0,tolerance)&df.terminal_active.between(-1e-9,1e-6)).all(): raise ValueError('Convergence failure')
    exposures=[]; targets_hash=[]
    for row in df.itertuples():
        r=int(row.replicate_id); exposure=set(generate_common_exposure_set(family,n,0,r,group,n_targets=6))
        budget=round(row.coverage*n)
        ranking=[] if not budget else get_intervention_ranking(ranks,row.strategy,kind='node',size=n,family=family,replicate_id=r,pairing_group_id=group)
        targets=set(ranking[:budget]); blocked=len(exposure&targets)
        if row.budget!=budget or len(targets)!=budget or row.blocked_exposures!=blocked or row.initial_infected!=6-blocked: raise ValueError('Exposure or budget mismatch')
        if not np.isclose(row.cumulative_cases,n*row.cumulative_fraction,rtol=0,atol=1e-7) or not row.initial_infected-1e-6<=row.cumulative_cases<=n-budget+1e-6: raise ValueError('Invalid cumulative cases')
        exposures.append(fingerprint(exposure)); targets_hash.append(fingerprint(targets))
    for name,values in [('exposure_hash',exposures),('target_hash',targets_hash)]:
        if attach: df[name]=values
        elif df[name].tolist()!=values: raise ValueError('Identity fingerprint mismatch')
    return True
