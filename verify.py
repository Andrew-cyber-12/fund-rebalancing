from pathlib import Path
import hashlib
import pandas as pd
import numpy as np
from src.experiment import OUT,ROOT,TEST,BURN,KEEP
from src.inference import analyze
from tempfile import TemporaryDirectory

def verify():
    digest=hashlib.sha256((ROOT/'data/gspc.csv').read_bytes().replace(b'\r\n',b'\n')).hexdigest()
    assert digest=='e6a62bd03040b2a7b04f567cf29e24e074aa16dd0070a86d41d92e8208d05c37'
    df=pd.read_csv(OUT/'runs.csv')
    garch=pd.read_csv(OUT/'garch.csv')
    assert len(df)==3040 and len(garch)==320
    for ds in [df,garch]:
        assert ds.max_imbalance.max()<1.e-12
        assert np.isfinite(ds.select_dtypes('number').to_numpy()).all()
        assert (ds.groupby(['group','a','c']).seed.nunique()==len(TEST)).all()
    assert df.query("group=='sensitivity' and a==0").pivot(index='seed',columns='c',values='crash').nunique(axis=1).eq(1).all()
    with TemporaryDirectory() as tmp:
        tests,sensitivity=analyze(df,tmp)
        for t,fn in [(tests,'tests'),(sensitivity,'sensitivity')]:
            pd.testing.assert_frame_equal(t,pd.read_csv(OUT/(fn+'.csv')),check_exact=False,atol=1.e-11,rtol=1.e-10)
    np.testing.assert_allclose(tests.effect,[.096875,109/160,-.00805274561837],atol=1.e-10)
    assert tests.reject.tolist()==[True,True,False]
    path=pd.read_csv(OUT/'trace_10000_100.csv')
    assert path.kept.sum()==KEEP and len(path)==BURN+KEEP
    with np.load(OUT/'books_10000_100.npz') as books:
        np.testing.assert_allclose(books['orders'].sum(1),path['return'],atol=1.e-11)
        np.testing.assert_allclose(books['positions'].sum(1)+books['details'][:,2],0,atol=1.e-11)
        np.testing.assert_allclose(books['cash'].sum(1)+books['details'][:,3]-16000,
                                   books['details'][:,4].cumsum(),atol=1.e-9)
    print('Verified data, 3,360 runs, all paired tests, sensitivity, and ledger reconciliation.')

if __name__=='__main__':
    verify()

# Zhilin Andrew co-wrote this code with ChatGPT, which suggested ideas
# and hypotheses and implemented some of the functions.
