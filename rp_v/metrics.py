"""Population-level epidemic outcomes; incomplete horizons remain explicit."""
import numpy as np
from scipy.integrate import trapezoid


def epidemic_metrics(result, n):
    t,I,Z=(np.asarray(result[k],float) for k in ('t','I','Z'))
    if n<=0 or t.ndim!=1 or len(t)<2 or I.shape!=t.shape or Z.shape!=t.shape or not np.isfinite([t,I,Z]).all() or np.any(np.diff(t)<=0):
        raise ValueError('Invalid trajectory')
    if np.any(I < -1e-8) or np.any(I>1+1e-8) or np.any(Z < -1e-8) or np.any(Z>1+1e-8): raise ValueError('Invalid prevalence or cumulative fraction')
    k=int(np.argmax(I)); complete=bool(result['horizon_complete'])
    end=result.get('extinction_time')
    if complete and end is None:
        threshold=result['extinction_threshold']; active=np.flatnonzero(I>threshold)
        end=t[active[-1]+1] if len(active) else t[0]
    return dict(peak_infected=float(I[k]),time_to_peak=float(t[k]-t[0]),cumulative_fraction=float(Z[-1]),cumulative_cases=float(n*Z[-1]),duration=float(end-t[0]) if complete else np.nan,infectious_burden=float(trapezoid(I,t)),horizon_complete=complete,terminal_active=float(I[-1]),horizon=float(t[-1]-t[0]))


def intervention_effect(baseline, intervention, n, budget):
    if n<=0 or budget<0: raise ValueError('Invalid population or budget')
    if baseline['horizon']!=intervention['horizon']: raise ValueError('Unmatched horizons')
    a,b=baseline['cumulative_fraction'],intervention['cumulative_fraction']; d=n*(a-b)
    return dict(cases_averted=d,relative_reduction=100*(a-b)/a if a>0 else np.nan,efficiency=d/budget if budget else np.nan,both_complete=baseline['horizon_complete'] and intervention['horizon_complete'])


def marginal_benefit(previous_cases_averted, cases_averted, previous_budget, budget):
    if budget<=previous_budget: raise ValueError('Budgets must increase')
    return (cases_averted-previous_cases_averted)/(budget-previous_budget)
