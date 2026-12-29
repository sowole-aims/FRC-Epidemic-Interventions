import numpy as np
from rp_v.statistics import paired_summary, holm_adjust

def test_paired():
    s=paired_summary([4,6,8,10],[3,4,5,6]); assert s['mean_difference']==2.5 and s['n']==4 and s['ci_low']<2.5<s['ci_high']

def test_groups():
    s=paired_summary([2,4,8],[1,1,2],groups=[0,0,1]); assert s['n']==2 and s['mean_difference']==4

def test_holm():
    assert np.allclose(holm_adjust([.04,.01,.03]),[.06,.03,.06])
