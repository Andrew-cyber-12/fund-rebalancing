import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter
from .experiment import OUT,ROOT,CS

NAVY='#132D44'
TEAL='#007772'
RED='#C34731'
GREY='#59717D'
LIGHT='#DCE7E8'
plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
                     'axes.edgecolor':LIGHT,'axes.axisbelow':True,'font.size':9,
                     'text.color':NAVY,'axes.labelcolor':NAVY,'xtick.color':GREY,
                     'ytick.color':GREY,'xtick.major.size':0,'ytick.major.size':0,
                     'axes.titlelocation':'left','axes.titlepad':11,'axes.titlesize':10.2,
                     'axes.titleweight':'bold','pdf.fonttype':42,'axes.labelpad':6})
def canvas():
    fig,ax=plt.subplots(1,2,figsize=(8.6,3.04))
    fig.subplots_adjust(left=.07,right=.979,wspace=.31,bottom=.22,top=.81)
    for a in ax:
        a.grid(axis='y',color=LIGHT,linewidth=.7)
    return fig,*ax

def save(fig,i):
    fig.savefig(ROOT/f'paper/fig{i}.pdf',metadata={'CreationDate':None,'Creator':'src/figures.py'})
    plt.close(fig)

def figures():
    train,test,_=pd.read_csv(OUT/'reference.csv').to_dict('records')
    fit=pd.read_csv(OUT/'fit.csv')
    s=pd.read_csv(OUT/'sensitivity.csv').iloc[:6]
    runs=pd.read_csv(OUT/'runs.csv')
    main=runs[runs.group=='main']
    means=main.groupby('c').mean(numeric_only=True)
    fig,l,r=canvas()
    l.set_title('A    Fitting annual volatility (%)')
    l.plot(fit.b,fit.vol,color=NAVY,lw=2)
    l.axhline(train['vol'],ls='--',color=GREY)
    best=fit.query('selected == 1').iloc[0]
    l.scatter([best.b],[best.vol],s=48,edgecolor='white',color=RED,zorder=3)
    l.annotate(f'b = {best.b:.2f}',(best.b,best.vol),xytext=(-9,24),textcoords='offset points',ha='center',color=RED)
    l.text(.01,train['vol']+.9,'Training target',color=GREY,fontsize=8)
    l.set(xlabel='Crowd order scale b',xlim=(0,.6),ylim=(12,38))
    r.set_title('B    Absolute-return correlations')
    for off,row,col,name in [(-.14,test,GREY,'Data, 2012–16'),(.14,means.loc[.2],TEAL,'Staggered')]:
        r.bar(np.arange(3)+off,[row['acf'+str(k)] for k in (1,5,20)],.255,label=name,color=col)
    r.set_xticks(np.arange(3),['1','5','20'])
    r.set(xlabel='Lag in trading days',ylim=(0,.205))
    r.legend(loc='upper left',ncol=2,frameon=False,fontsize=8,handlelength=1.1)
    save(fig,1)
    fig,l,r=canvas()
    l.set_title('A    Extreme days per 1,000 sessions')
    l.plot(np.array(CS)*100,means.crash*10,'o-',color=TEAL,lw=2)
    l.set_xticks(np.array(CS)*100)
    for c in (.2,1.):
        m=means.loc[c,'crash']*10
        l.annotate(f'{m:.2f}',(c*100,m),xytext=(0,8),ha='center',textcoords='offset points',color=TEAL)
    l.set(xlim=(13,107),ylim=(4.0,5.64),xlabel='Largest review cohort (%)')
    r.set_title('B    Change within each seed pair')
    p=main.pivot(index='seed',columns='c',values='crash')
    d=np.rint((p[1.]-p[.2])*20).astype(int)
    vals,counts=np.unique(d,return_counts=True)
    r.bar(vals,counts,color=[RED if k>0 else GREY if k==0 else TEAL for k in vals],width=.82)
    r.set(xlabel='Extra extreme days in 2,000 sessions',ylabel='Seed pairs')
    r.set_xticks(np.arange(vals.min(),vals.max()+1,2))
    save(fig,2)
    fig,l,r=canvas()
    l.set_title('A    Lag-5 absolute-return correlation')
    for metric,color,name in [('acf5',RED,'Raw'),('acf5_centered',TEAL,'Phase-centred')]:
        l.plot(np.array(CS)*100,means[metric],'o-',color=color,label=name,lw=2)
    l.legend(loc='upper left',frameon=False,fontsize=8)
    l.set(ylim=(.102,.117),xlabel='Largest review cohort (%)')
    l.yaxis.set_major_formatter(FormatStrFormatter('%.3f'))
    l.set_xticks(np.array(CS)*100)
    r.set_title('B    Drawdown slopes across seeds')
    d=main.pivot(index='seed',columns='c',values='mdd')
    slopes=(d[1]-d[.2])+(d[.8]-d[.4])*.5
    r.hist(slopes,bins=24,color=NAVY,edgecolor='white',linewidth=.65)
    r.axvline(0,color=RED,ls='--',lw=1.5)
    r.set(xlabel='Percentage points per unit of c',ylabel='Seeds')
    save(fig,3)
    fig,l,r=canvas()
    l.set_title('A    Additional extreme days (pp)')
    l.errorbar(s.a,s['mean'],yerr=[s['mean']-s.ci_low,s.ci_high-s['mean']],fmt='o-',color=TEAL,capsize=4,lw=1.7)
    l.axhline(0,color=GREY,ls='--',lw=1)
    l.set(xticks=s.a,ylim=(-.045,.475),xlabel='Fund impact scale a')
    l.scatter([.12],[s.loc[3,'mean']],color=RED,zorder=3,s=34)
    l.annotate('Baseline',(.12,s.loc[3,'mean']),xytext=(-30,19),textcoords='offset points',ha='center',color=RED)
    r.set_title('B    Extreme-day rate by phase (%)')
    for off,c,color,name in [(-.15,.2,TEAL,'Staggered'),(.15,1.,RED,'Common')]:
        row=means.loc[c]
        v=[5*row.review_crash,1.25*(row.crash-row.review_crash)]
        bars=r.bar(np.arange(2)+off,v,.28,color=color,label=name)
        r.bar_label(bars,fmt='%.3f',padding=3,fontsize=8)
    r.set_xticks([0,1],['Peak day','Other four days'])
    r.set_ylim(0,1.39)
    r.legend(loc='upper right',frameon=False,fontsize=8)
    r.set_xlabel('Position in the five-day cycle')
    save(fig,4)

if __name__=='__main__':
    figures()

# Zhilin Andrew co-wrote this code with ChatGPT, which suggested ideas
# and hypotheses and implemented some of the functions.
