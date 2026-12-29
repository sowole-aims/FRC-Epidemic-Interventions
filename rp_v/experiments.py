"""Matched runner on a prepared network, matrix and canonical rankings."""
import numpy as np
import pandas as pd
from .initialisation import generate_common_exposure_set, make_step4_rng, build_deterministic_initial_state, build_stochastic_initial_state
from .interventions import apply_edge_removal, get_intervention_ranking, select_targets, calculate_vaccination_budget, calculate_edge_removal_budget
from .solvers import solve_deterministic, solve_stochastic
from .metrics import epidemic_metrics, intervention_effect


def run_matched(graph, B, rankings, *, family, tvec, scenarios, replicates=1, realisation_id=0, pairing_group_id=0, protocol='synthetic', solver='deterministic', gamma=.1, weight_attribute=None, n_targets=6, max_extensions=0, solver_options=None, replicate_start=0, convergence_window=None, convergence_tolerance=1e-6):
    """Scenarios are (kind, strategy, coverage); baseline generated once per replicate.

    Extend all scenarios together by replaying from initial states on a common grid.
    No final-size inference is implied for incomplete trajectories.
    """
    if solver not in ('deterministic','stochastic') or replicates<1 or max_extensions<0: raise ValueError('Invalid runner configuration')
    n=len(graph); m=graph.number_of_edges(); t=np.asarray(tvec,float)
    if t.ndim!=1 or len(t)<2 or not np.isfinite(t).all() or np.any(np.diff(t)<=0): raise ValueError('Invalid grid')
    if max_extensions and not np.allclose(np.diff(t),t[1]-t[0]): raise ValueError('Extension requires uniform grid')
    scenarios=list(scenarios); rows=[]; options=dict(solver_options or {})
    if len(set(scenarios))!=len(scenarios): raise ValueError('Duplicate scenarios')
    if not isinstance(replicate_start,int) or replicate_start<0: raise ValueError("Invalid replicate start")
    if convergence_window is not None and (solver!="deterministic" or not 0<convergence_window<=t[-1]-t[0] or not np.isfinite(convergence_tolerance) or convergence_tolerance<=0): raise ValueError("Invalid convergence configuration")
    for r in range(replicate_start,replicate_start+replicates):
        exposure=generate_common_exposure_set(family,n,realisation_id,r,pairing_group_id,protocol=protocol,n_targets=n_targets)
        prepared=[('baseline','None',0.,0,B,[],0.)]
        for kind,strategy,coverage in scenarios:
            if kind not in ('vaccination','edge_removal'): raise ValueError('Unknown intervention')
            node=kind=='vaccination'; size=n if node else m
            budget=(calculate_vaccination_budget if node else calculate_edge_removal_budget)(size,coverage)
            ranking=get_intervention_ranking(rankings,strategy,kind='node' if node else 'edge',size=size,family=family,realisation_id=realisation_id,replicate_id=r,pairing_group_id=pairing_group_id)
            targets=select_targets(ranking,budget,size=size)
            matrix,meta=(B,{}) if node else apply_edge_removal(B,graph,targets,weight_attribute=weight_attribute)
            prepared.append((kind,strategy,coverage,budget,matrix,targets if node else [],meta.get('removed_contact_fraction',0.)))
        grid=t.copy()
        for extension in range(max_extensions+1):
            batch=[]
            for kind,strategy,coverage,budget,matrix,vaccinated,removed_weight in prepared:
                if solver=='stochastic':
                    initial=build_stochastic_initial_state(n,exposure,vaccinated)
                    result=solve_stochastic(matrix,initial,grid,gamma,transmission_rng=make_step4_rng(pairing_group_id,family,realisation_id,r,'stochastic_transmission'),recovery_rng=make_step4_rng(pairing_group_id,family,realisation_id,r,'stochastic_recovery'),**options)
                else:
                    initial=build_deterministic_initial_state(n,exposure,vaccinated)
                    result=solve_deterministic(matrix,initial,grid,gamma,**options)
                change = float(abs(result['Z'][-1]-np.interp(grid[-1]-convergence_window,grid,result['Z']))) if convergence_window is not None else np.nan
                batch.append(dict(window_change=change, window_complete=bool(change<=convergence_tolerance) if convergence_window is not None else True, family=family,realisation_id=realisation_id,replicate_id=r,pairing_group_id=pairing_group_id,solver=solver,kind=kind,strategy=strategy,coverage=coverage,budget=budget,removed_contact_fraction=removed_weight,initial_infected=initial['metadata']['n_initial_infected'],blocked_exposures=initial['metadata']['n_blocked_exposures'],**epidemic_metrics(result,n)))
            if all(x['horizon_complete'] and x['window_complete'] for x in batch) or extension==max_extensions: break
            grid=np.r_[grid,grid[-1]+(t[1]-t[0])*np.arange(1,len(t))]
        for row in batch:
            row.update(intervention_effect(batch[0],row,n,row['budget'])); rows.append(row)
    return pd.DataFrame(rows)
