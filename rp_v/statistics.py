"""Paired inference on independent units (aggregate within network if needed)."""
import numpy as np
from scipy import stats


def paired_summary(baseline, intervention, *, confidence=.95, groups=None):
    a,b=np.asarray(baseline,float),np.asarray(intervention,float)
    if a.ndim!=1 or a.shape!=b.shape or not len(a) or not np.isfinite([a,b]).all() or not 0<confidence<1: raise ValueError('Invalid paired observations')
    d=a-b
    if groups is not None:
        g=np.asarray(groups)
        if g.shape!=d.shape: raise ValueError('Invalid groups')
        d=np.array([d[g==k].mean() for k in np.unique(g)])
    n=len(d); mean=float(d.mean()); sd=float(d.std(ddof=1)) if n>1 else np.nan
    half=stats.t.ppf((1+confidence)/2,n-1)*sd/np.sqrt(n) if n>1 else np.nan
    p=float(stats.ttest_1samp(d,0).pvalue) if n>1 and sd>0 else np.nan
    w=float(stats.wilcoxon(d).pvalue) if n>1 and np.any(d!=0) else (1. if n>1 else np.nan)
    return dict(n=n,mean_difference=mean,sd=sd,ci_low=mean-half,ci_high=mean+half,paired_t_p=p,wilcoxon_p=w,cohen_dz=mean/sd if sd>0 else np.nan)


def holm_adjust(pvalues):
    p=np.asarray(pvalues,float)
    if p.ndim!=1 or not np.isfinite(p).all() or np.any((p<0)|(p>1)): raise ValueError('Invalid p-values')
    order=np.argsort(p); out=np.empty_like(p); out[order]=np.minimum(1,np.maximum.accumulate(p[order]*np.arange(len(p),0,-1)))
    return out
