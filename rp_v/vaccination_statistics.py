"""Conditional paired inference for E2; no simulation dependencies."""
import itertools
import numpy as np
import pandas as pd
from scipy import stats
FAMILIES=('ER','WS','BA','PLC')
BUDGETS=(10,20,30,40,50,75,100,150,200)
STRATEGIES=('FRC','EdgeBetweenness','Degree','Random')
PAIRS=(('FRC','Random'),('FRC','Degree'),('FRC','EdgeBetweenness'),('Degree','Random'),('EdgeBetweenness','Random'),('Degree','EdgeBetweenness'))

def holm(p):
    p=np.asarray(p,float); order=np.argsort(p); out=np.empty_like(p)
    out[order]=np.minimum(1,np.maximum.accumulate(p[order]*(len(p)-np.arange(len(p)))))
    return out

def validate(df):
    expected={('baseline','None',0)}|{('vaccination',s,b) for s in STRATEGIES for b in BUDGETS}
    if len(df)!=14800 or set(df.family)!=set(FAMILIES): raise ValueError('Unexpected experiment size')
    if not (df.realisation_id.eq(0)&df.pairing_group_id.eq(20)&df.solver.eq('deterministic')).all(): raise ValueError('Wrong protocol')
    if not (df.horizon_complete.eq(True)&df.window_complete.eq(True)&df.terminal_active.between(-1e-9,1e-6)&df.window_change.between(0,1e-6)).all(): raise ValueError('Incomplete convergence')
    if not np.isfinite(df[['cases_averted','cumulative_cases','cumulative_fraction','horizon']]).all().all(): raise ValueError('Nonfinite outcomes')
    if not np.allclose(df.cumulative_cases,1000*df.cumulative_fraction,atol=1e-7,rtol=0): raise ValueError('Case units mismatch')
    for f,g in df.groupby('family'):
        if set(g.replicate_id)!=set(range(100)) or g.exposure_hash.nunique()!=100: raise ValueError('Replicate identity mismatch')
        for r,h in g.groupby('replicate_id'):
            if len(h)!=37 or set(zip(h.kind,h.strategy,h.budget))!=expected or h.exposure_hash.nunique()!=1 or h.horizon.nunique()!=1: raise ValueError('Invalid matched block')
            base=h.loc[h.kind=='baseline','cumulative_cases'].iloc[0]
            if not np.allclose(h.cases_averted,base-h.cumulative_cases,rtol=0,atol=1e-7): raise ValueError('Effect identity mismatch')
    return True

def contrast(d, rng, resamples=10000, tie=1e-5, practical=10.):
    d=np.asarray(d,float); n=len(d); mean=d.mean(); sd=d.std(ddof=1)
    if n<2 or not np.isfinite(d).all(): raise ValueError('Invalid pairs')
    if sd==0: t_p=1. if mean==0 else 0.; half=0.; dz=np.nan
    else: t_p=2*stats.t.sf(abs(mean/(sd/np.sqrt(n))),n-1); half=stats.t.ppf(.975,n-1)*sd/np.sqrt(n); dz=mean/sd
    w=np.where(abs(d)<=tie,0,d)
    wp=1. if not np.any(w) else stats.wilcoxon(w,zero_method='wilcox',alternative='two-sided').pvalue
    boot=d[rng.integers(0,n,size=(resamples,n))].mean(axis=1)
    lo,hi=np.quantile(boot,[.025,.975]); q05,median,q95=np.quantile(d,[.05,.5,.95])
    return dict(n=n,mean_difference=mean,sd_difference=sd,ci_low=mean-half,ci_high=mean+half,bootstrap_low=lo,bootstrap_high=hi,cohen_dz=dz,p_t=t_p,p_wilcoxon=wp,win_fraction=np.mean(d>tie),tie_fraction=np.mean(abs(d)<=tie),loss_fraction=np.mean(d<-tie),q05=q05,median=median,q95=q95,practical_win_fraction=np.mean(d>=practical),practical_loss_fraction=np.mean(d<=-practical))

def analyse(df,resamples=10000):
    validate(df); rng=np.random.default_rng(42); rows=[]; raw=[]
    for f,b in itertools.product(FAMILIES,BUDGETS):
        wide=df[(df.family==f)&(df.budget==b)].pivot(index='replicate_id',columns='strategy',values='cases_averted').sort_index()
        for a,c in PAIRS:
            d=wide[a]-wide[c]; rows.append(dict(family=f,budget=b,strategy_a=a,strategy_b=c,**contrast(d,rng,resamples)))
            raw.extend(dict(family=f,budget=b,strategy_a=a,strategy_b=c,replicate_id=r,difference=v) for r,v in d.items())
    out=pd.DataFrame(rows); out['p_t_holm']=holm(out.p_t); out['p_wilcoxon_holm']=holm(out.p_wilcoxon)
    out['significant']=out.p_t_holm<.05
    out['practical_class']=np.select([out.ci_low>10,out.ci_high<-10,(out.ci_low>=-10)&(out.ci_high<=10)],['A advantage','B advantage','within margin'],default='uncertain')
    return out,pd.DataFrame(raw)
