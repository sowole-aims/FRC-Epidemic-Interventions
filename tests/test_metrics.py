import numpy as np
import pytest
from rp_v.metrics import epidemic_metrics, intervention_effect, marginal_benefit

def test_metrics():
    r=dict(t=[0,1,2],I=[.1,.2,0],Z=[.1,.3,.3],horizon_complete=True,extinction_time=2)
    m=epidemic_metrics(r,10); assert m['peak_infected']==.2 and m['duration']==2 and m['cumulative_cases']==3
    assert m['infectious_burden']==pytest.approx(.25)
    assert intervention_effect(m,dict(m,cumulative_fraction=.4),10,2)['cases_averted']==pytest.approx(-1)
    assert marginal_benefit(1,3,2,4)==1

def test_incomplete():
    m=epidemic_metrics(dict(t=[0,1],I=[.1,.2],Z=[.1,.2],horizon_complete=False),10)
    assert np.isnan(m['duration'])
