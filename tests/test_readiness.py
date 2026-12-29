import pandas as pd
import pytest
from rp_v.readiness import run_published, validate_matched, checkpoint_batch
from rp_v.config import coverage_to_budget, EPIDEMIC_CONFIG


def fixture():
    return pd.DataFrame([dict(family='BA',realisation_id=0,pairing_group_id=0,solver='stochastic',replicate_id=0,kind=k,strategy=s,coverage=c,horizon=300.,cumulative_cases=z,cumulative_fraction=z/100,cases_averted=10-z,terminal_active=0.,horizon_complete=True) for k,s,c,z in [('baseline','None',0.,10),('vaccination','FRC',.1,5)]])


def validate(df): return validate_matched(df,[('vaccination','FRC',.1)],replicates=1)


def test_config_reconciled():
    assert coverage_to_budget(.1,327)==32
    assert EPIDEMIC_CONFIG['solver']=='deterministic'


def test_published_smoke():
    df=run_published('BA',[0,100]); assert len(df)==4
    assert df.unique_seed_sets.eq(1).all()
    assert df.loc[df.budget==0,'cases_averted'].eq(0).all()
    assert df.historical_clipped_reduction.ge(0).all()


@pytest.mark.parametrize('fault',['duplicate','incomplete','effect','horizon'])
def test_invalid(fault):
    df=fixture()
    if fault=='duplicate': df.iloc[1]=df.iloc[0]
    elif fault=='incomplete': df.loc[1,'horizon_complete']=False
    elif fault=='effect': df.loc[1,'cases_averted']=99
    else: df.loc[1,'horizon']=600
    with pytest.raises(ValueError): validate(df)


def test_checkpoint(tmp_path):
    a,hit,p=checkpoint_batch(tmp_path,'E2','BA0',{'beta':.3},fixture,validate); assert not hit
    b,hit,q=checkpoint_batch(tmp_path,'E2','BA0',{'beta':.3},lambda:pytest.fail('Recomputed'),validate); assert hit and p==q
    pd.testing.assert_frame_equal(a,b)
    _,hit,q=checkpoint_batch(tmp_path,'E2','BA0',{'beta':.4},fixture,validate); assert not hit and p!=q
