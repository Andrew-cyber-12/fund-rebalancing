import base64,contextlib,io,json
from pathlib import Path
from textwrap import dedent
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
cells=[]
scope={}
count=0

def md(s):
    cells.append(dict(cell_type='markdown',id=f'cell-{len(cells)}',metadata={},source=dedent(s).strip().splitlines(True)))

def cell(s):
    global count
    text=dedent(s).strip()+'\n'
    count+=1
    buf=io.StringIO()
    with contextlib.redirect_stdout(buf):
        exec(compile(text,'cell-'+str(count),'exec'),scope)
    out=[]
    if buf.getvalue():
        out.append(dict(output_type='stream',name='stdout',text=buf.getvalue().splitlines(True)))
    for i in plt.get_fignums():
        data=io.BytesIO()
        plt.figure(i).savefig(data,format='png',dpi=132,bbox_inches='tight')
        out.append(dict(output_type='display_data',metadata={},data={'image/png':base64.b64encode(data.getvalue()).decode('ascii')}))
    plt.close('all')
    cells.append(dict(cell_type='code',id=f'cell-{len(cells)}',metadata={},execution_count=count,source=text.splitlines(True),outputs=out))

byline = " • ".join(Path("docs/author.txt").read_text(encoding="utf-8").splitlines()[:2])
md(f"""# When Everyone Plays It Safe
**{byline} • Financial Mathematics**

This companion lets you trace the results from a stock order to a paired test. Its saved outputs are from the supplied data. Open it **inside the extracted repository**.

The full simulation is reproducible with `python run.py`. These cells run a smaller review of the stored results and two full-scale individual paths. Use the independent seed blocks, never individual days, for statistical inference.""")
cell("""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from src.market import Scenario,simulate,BURN,KEEP,P0,phase_counts
from src.experiment import CS,OUT,reference,facts
from src.inference import analyze
from tempfile import TemporaryDirectory
assert Path('data/gspc.csv').exists(), 'Run in the repository root.'
daily,ann,q=reference()
fit=pd.read_csv(OUT/'fit.csv')
b=fit.loc[fit.selected==1,'b'].item()
runs=pd.read_csv(OUT/'runs.csv')
main=runs.query("group=='main'")
print('Training volatility',format(ann,'.3%'),'  Threshold',format(q,'.4%'),'  Crowd scale',b)
print('Rows by experiment',runs.groupby('group').size().to_dict())
print('Number of independent seed blocks',runs.seed.nunique())
""")
md("""## 1  Change dates, keep mandates fixed
The phase with the most reviews is labelled phase 0. Its weekday rotates across seeds. All five schedules produce 40 reviews per cycle. The number of orders with a nonzero quantity can differ.""")
cell("""
counts=pd.DataFrame([phase_counts(c) for c in CS], index=CS, columns=['Phase '+str(i) for i in range(5)])
assert (counts.sum(axis=1)==40).all()
print(counts.to_string())
""")
md("""## 2  Replay matched markets
Change the seed to any integer from 10000 through 10159 to inspect another stored pair. The displayed trajectories illustrate the mechanism. Neither is used as a stand-alone test.""")
cell("""
seed=10000
pair=simulate([Scenario('main',c,.12,b) for c in (.2,1.)],[seed],ann)
ret=np.diff(pair['log_price'][BURN:],axis=0)
assert ret.shape==(2000,2)
assert np.allclose(pair['crowd'][:,0],pair['crowd'][:,1])
raw=facts(ret,q)
for k in ['crash','acf5','mdd']:
    saved=main[main.seed==seed].sort_values('c')[k].values[[0,-1]]
    np.testing.assert_allclose(raw[k],saved,atol=1.e-10)
    print(k,raw[k])
fig,axs=plt.subplots(2,1,figsize=(10,4.4),sharex=True)
for j,(color,title) in enumerate([('#007772','Staggered'),('#BC4632','Common day')]):
    axs[j].plot(np.arange(1,KEEP+1),100*ret[:,j],color=color,lw=.6)
    axs[j].axhline(100*q,color='#102D43',linestyle='--',linewidth=1)
    axs[j].set_ylabel('Log return (%)')
    axs[j].set_title(title,loc='left',fontsize=11)
    axs[j].set_ylim(-100*abs(ret).max()*1.08,100*abs(ret).max()*1.08)
axs[-1].set_xlabel('Session after warm-up')
fig.tight_layout()
plt.show()
""")
md("""## 3  Account for the individual orders
An illustrative down day from the saved seed 10000, common-day schedule. Day indices in this file are zero-based and include 500 warm-up rows. This example was selected after the experiment to teach the accounting, without using it to estimate any effect.""")
cell("""
t=1330
log=pd.read_csv(OUT/'trace_10000_100.csv').set_index('day')
with np.load(OUT/'books_10000_100.npz') as books:
    q_agent=books['orders'][t]
    totals=[x.sum() for x in np.split(q_agent,[40,80,100,140])]
    print('Opening/closing prices',log.loc[t,['spot_before','spot_after']].values)
    for k,total in zip(['fund','value','trend','crowd','hedge'],totals):
        print(k, round(total,6))
        assert np.isclose(total,log.loc[t,k])
    assert np.isclose(sum(totals),log.loc[t,'return'])
    print('Log return',format(sum(totals),'.4%'))
    print('Shares including passive desk',books['positions'][t].sum()+books['details'][t,2])
""")
md("""## 4  Recalculate the three decisions
H1 uses a difference in percentage points, H2 a conditional probability among non-tied seed pairs, H3 a slope in percentage points per unit concentration. The bootstrap resamples paired seed blocks, retaining dependence inside each block.""")
cell("""
with TemporaryDirectory() as d:
    tests,sensitivity=analyze(runs,d)
print(tests[['hypothesis','effect','ci_low','ci_high','p_raw','p_holm','reject']].to_string(index=False))
print(sensitivity[['group','a','mean','ci_low','ci_high']].round(5).to_string(index=False))
""")
md("""## 5  Why the lag-five result needs care
When a phase has a high average absolute return, matching two observations five days apart also matches their phase. Compare raw and phase-centred estimates. The exploratory GARCH filter changes both risk forecasts. It is not part of the confirmatory test family.""")
cell("""
diag=pd.read_csv(OUT/'diagnostics.csv')
print(diag[diag.metric.isin(['crash','acf5','acf5_centered','mdd'])][['model','metric','low','high','diff','lo','hi']].round(5).to_string(index=False))
""")
md("""## 6  Reproduction map
The full experimental entry point is `run.py`. Use `python -m unittest discover -s tests -v` for the balance, timing, statistics and option tests. Run `python audit.py` for replication and `python verify.py` for consistency checks. To regenerate Figures 1–4 from the saved tables, run `python -m src.figures`.""")
_, separator, credit = Path('SOURCES.md').read_text(encoding='utf-8').rpartition('\n---\n')
if not separator or not credit.strip():
    raise ValueError('Missing closing credit in SOURCES.md')
md('---\n\n' + credit.strip())
Path('Walkthrough.ipynb').write_text(json.dumps(dict(cells=cells,metadata={'kernelspec':dict(name='python3',language='python',display_name='Python 3')},nbformat=4,nbformat_minor=5),ensure_ascii=False,indent=1),encoding='utf-8')

# Zhilin Andrew co-wrote this code with ChatGPT, which suggested ideas
# and hypotheses and implemented some of the functions.
