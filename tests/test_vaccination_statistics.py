import numpy as np
from rp_v.vaccination_statistics import contrast,holm

def test_holm():
    assert np.allclose(holm([.03,.01,.04]),[.06,.03,.06])
def test_zero():
    x=contrast(np.zeros(100),np.random.default_rng(42),100)
    assert x['p_t']==x['p_wilcoxon']==x['tie_fraction']==1
    assert np.isnan(x['cohen_dz'])
def test_direction():
    d=np.arange(1,101); x=contrast(d,np.random.default_rng(42),1000)
    assert x['mean_difference']==50.5 and x['win_fraction']==1 and x['ci_low']<50.5<x['ci_high']
