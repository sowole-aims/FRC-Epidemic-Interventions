import networkx as nx
import numpy as np
from scipy.sparse import csr_matrix
from rp_v.experiments import run_matched
from rp_v.readiness import validate_matched
from rp_v.vaccination_full import audit_batch

def test_offset_and_window():
    G=nx.path_graph(10); B=csr_matrix((10,10)); ranks={'node_rankings':{'FRC':np.arange(10)}}
    scenarios=[('vaccination','FRC',.2)]
    df=run_matched(G,B,ranks,family='ER',tvec=np.linspace(0,300,301),scenarios=scenarios,replicates=2,replicate_start=10,pairing_group_id=20,convergence_window=50)
    assert set(df.replicate_id)=={10,11}
    assert audit_batch(df,scenarios,ranks,'ER',10,2,20,n=10,attach=True)
    assert audit_batch(df,scenarios,ranks,'ER',10,2,20,n=10)
    assert df.window_complete.all()
