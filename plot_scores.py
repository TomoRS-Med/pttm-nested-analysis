import argparse, itertools
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from run_analysis import load, FIXED

def scores(y,x,extra):
    y=np.array(y,dtype=bool)
    x=np.asarray(x,dtype=float)[:,FIXED]
    x=np.vstack([x,np.asarray(extra,dtype=float)[list(FIXED)]])
    results=[[] for _ in x]
    hits=both=0
    for i,j in itertools.product(np.flatnonzero(y),np.flatnonzero(~y)):
        tr=np.array([k for k in range(len(y)) if k not in (i,j)])
        q=x[tr]; n=np.isfinite(q).sum(axis=0)
        mu=np.nansum(q,axis=0)/np.maximum(n,1)
        sd=np.sqrt(np.nansum((q-mu)**2,axis=0)/np.maximum(n,1))
        sd[(n<3)|(sd<1e-10)]=np.nan
        a=np.nan_to_num((x-mu)/sd)
        v=LogisticRegression(C=.25,solver='lbfgs',tol=1e-12).fit(a[tr],y[tr]).decision_function(a)
        zz=np.sort(v[tr])
        ts=np.r_[zz[0]-1e-8,((zz[:-1]+zz[1:])/2)[np.diff(zz)>1e-10],zz[-1]+1e-8]
        g=v[tr,None]>=ts; yt=y[tr]
        rank=g[yt].mean(0)+(~g[~yt]).mean(0)
        t=min(ts[rank>=rank.max()-1e-10],key=abs)
        s=v-t
        for k in (i,j,len(y)): results[k].append(s[k])
        a0,b0=s[i]>=0,s[j]<0
        hits+=int(a0)+int(b0); both+=int(a0 and b0)
    return results,hits,both

def main():
    p=argparse.ArgumentParser(description='Render the PTTM slide-9-style fixed-six score plot')
    p.add_argument('cohort',type=Path)
    p.add_argument('--index',type=Path)
    p.add_argument('--output',type=Path,default=Path('figure.png'))
    a=p.parse_args()
    rows,y,x,external=load(a.cohort,a.index)
    vals,hits,both=scores(y,x,external)
    mu=np.array([np.mean(v) for v in vals])
    sd=np.array([np.std(v,ddof=1) for v in vals])
    # Same figure conventions as the talk: death first, signed held-out margins,
    # survival open, death filled, index a separate open diamond, mean ± sample SD.
    order=sorted(range(13),key=lambda i:(-y[i],-mu[i],i))
    marks=[(i,k) for i,k in enumerate(order)]
    if a.index: marks.append((13.55,13))
    fig,ax=plt.subplots(figsize=(10,7.7))
    fig.subplots_adjust(left=.28,right=.96,bottom=.21,top=.83)
    ax.axvline(0,color='black',ls='--',lw=1)
    ax.spines[['top','left','right']].set_visible(False)
    ax.set_yticks([pos for pos,k in marks],[str(rows[k].get('case_label') or f'Report {k+1:02d}') if k<13 else 'Index case' for pos,k in marks])
    ax.invert_yaxis()
    for pos,k in marks:
        ax.errorbar(mu[k],pos,xerr=sd[k],fmt='D' if k==13 else 'o',
                    mfc='black' if k<13 and y[k] else 'white',mec='black',
                    color='black',capsize=3,lw=1.2)
    ax.set_xlabel('Survival side  ←  Score minus split-specific threshold (unitless)  →  Death side')
    fig.suptitle('Outcomes and the discrimination boundary',weight='bold',y=.95)
    ax.set_title(f'Exploratory fixed six variables: {hits}/84 classifications; both correct in {both}/42 splits')
    legend=[Line2D([],[],ls='',marker='o',mfc='black',mec='black',label='Death label'),
            Line2D([],[],ls='',marker='o',mfc='white',mec='black',label='Survival label'),
            Line2D([],[],ls='--',color='black',label='Threshold')]
    if a.index: legend.insert(2,Line2D([],[],ls='',marker='D',mfc='white',mec='black',label='Index (never trained on)'))
    fig.legend(handles=legend,loc='lower center',bbox_to_anchor=(.54,.095),ncol=len(legend),frameon=False)
    fig.text(.54,.06,'Points = mean; bars = ±1 sample SD across splits, not confidence intervals.',ha='center')
    fig.savefig(a.output,dpi=180)
    print(f'Fixed figure cross-check: {hits}/84, both {both}/42.')
    if a.index: print(f'Index survival-side: {sum(v<0 for v in vals[13])}/42.')

if __name__=='__main__':
    main()
