"""Why the first-round quantum alerts miss risky events. Cross-validation on training events only (seeds 0 to 4)."""
import numpy as np
from .improve import *
from .metrics import best_threshold
D=dataset(); y=D['r']>=-6; L=D['latest']; RU=L>=-6
xs=run(dict(model='quantum'),D,range(5))
rows=[];fl={h:np.zeros((5,len(y)),bool) for h in ('one fold','pooled')}
for x in xs:
    yr=y[x['rest']]; yh=y[x['held']]
    for j in range(4):
        v=x['part']==j; t=best_threshold(yr[v],x['oof'][v]); a=x['out'][j]>=t
        own=x['oof'][v]>=t
        rows.append((yr[v].sum(), (own&yr[v]).sum()/yr[v].sum(), a.mean(), (a&yh).sum()/yh.sum()))
    for h in fl: fl[h][x['seed'],x['held']]=decide(x,D,h)[1]
R=np.array(rows); print('positives per threshold fold',R[:,0].mean(),'recall on own fold %.3f  on held-out %.3f'%(R[:,1].mean(),R[:,3].mean()),'alert share quantiles',np.quantile(R[:,2],[0,.1,.5,.9,1]).round(4))
for h,a in fl.items(): print(h,'recall where rule catches %.3f (47)  where rule misses %.3f (19)'%(a[:,y&RU].mean(),a[:,y&~RU].mean()),'false alarms',(a&~y).sum(1).mean())
# ranking: position of each risky event, in percent of events
rk=[]
for s in range(5):
    p=np.zeros(len(y)); 
    for x in xs:
        if x['seed']==s: q=x['out'].mean(0); p[x['held']]=(q[:,None]<q[None]).sum(1)/len(q)
    rk.append(p)
rk=np.mean(rk,0); i=np.flatnonzero(y)[np.argsort(rk[y])]
miss=1-fl['pooled'][:,i].mean(0); m1=1-fl['one fold'][:,i].mean(0)
print('latest | final | top % rank | missed one-fold | missed pooled')
for k,a,b in zip(i,m1,miss):
    if a>=.4 or b>=.4: print(f"{L[k]:7.2f} {D['r'][k]:6.2f} {100*rk[k]:6.2f} {a:.1f} {b:.1f}")
