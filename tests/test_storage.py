import numpy as np
import networkx as nx
import pandas as pd
import pytest
from scipy import sparse
from rp_v.storage import PersistentCache, graph_cache_identity, file_digest

@pytest.mark.parametrize('category,value', [('networks',nx.path_graph(4)),('features',pd.DataFrame({'x':[1.,2.]})),('transmission',sparse.eye(4,format='csr')),('seeds',np.array([1,3])),('rankings',{'FRC':np.array([2,1,0])})])
def test_roundtrip(tmp_path,category,value):
    c=PersistentCache(tmp_path)
    _,hit=c.get_or_compute(category,{'a':1},lambda:value)
    assert not hit
    got,hit=PersistentCache(tmp_path).get_or_compute(category,{'a':1},lambda:pytest.fail('recomputed'))
    assert hit and type(got)==type(value)
    if category=='networks': assert nx.utils.graphs_equal(got,value)
    elif category=='features': pd.testing.assert_frame_equal(got,value)
    elif category=='transmission': assert (got!=value).nnz==0
    elif category=='seeds': np.testing.assert_array_equal(got,value)
    else: np.testing.assert_array_equal(got['FRC'],value['FRC'])

def test_keys(tmp_path):
    c=PersistentCache(tmp_path)
    assert c.key('features',{'a':1,'b':2})==c.key('features',{'b':2,'a':1})
    assert c.key('features',{'a':1})!=c.key('features',{'a':2})
    assert c.key('features',{})!=c.key('seeds',{})
    with pytest.raises(ValueError): c.key('../bad',{})

def test_corruption(tmp_path):
    c=PersistentCache(tmp_path); c.get_or_compute('seeds',{},lambda:1)
    c.path('seeds',{}).write_bytes(b'broken')
    assert c.get_or_compute('seeds',{},lambda:2)==(2,False)
    assert c.get_or_compute('seeds',{},lambda:3)==(2,True)

def test_validation(tmp_path):
    c=PersistentCache(tmp_path); c.get_or_compute('seeds',{},lambda:1)
    assert c.get_or_compute('seeds',{},lambda:2,lambda x:x==2)==(2,False)
    with pytest.raises(ValueError): c.get_or_compute('seeds',{'new':1},lambda:1,lambda x:False)
    assert not c.path('seeds',{'new':1}).exists()

def test_graph_identity():
    g=nx.path_graph(4); a=graph_cache_identity(g); g[0][1]['w_dur_norm']=.2
    assert graph_cache_identity(g)!=a
    a=graph_cache_identity(g); g.add_node(9); assert graph_cache_identity(g)!=a

def test_file_digest(tmp_path):
    p=tmp_path/'raw'; p.write_bytes(b'a'); a=file_digest(p); p.write_bytes(b'b'); assert file_digest(p)!=a
