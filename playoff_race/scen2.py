import json, numpy as np, pandas as pd
from math import erf, sqrt
exec(open('scen.py').read().split("print(\"WIN OUT")[0])
# model win probs
tm={t:[] for t in range(1,13)}
sc=[]
for w,h,hp,a,ap,_ in played: tm[h].append(hp); tm[a].append(ap); sc+=[hp,ap]
L=np.mean(sc); SD=np.sqrt(np.mean([np.var(v,ddof=1) for v in tm.values()])); K=6
N=np.full(13,10.0); mu=(PF+K*L)/(N+K)
def wp(a,b): z=(mu[a]-mu[b])/(SD*sqrt(2)); return .5*(1+erf(z/sqrt(2)))
p_home=np.array([wp(h,a) for w,h,a in G])
wgt=np.prod(np.where(outs==1,p_home,1-p_home),axis=1)
projPF=PF+3*mu
# in-flag with projected-points tiebreak
key=Wf*1e5+projPF
rank=(-key[:,1:]).argsort(1).argsort(1)  # rank 0..11
inn=(rank<4)  # shape (N,12) team t -> col t-1
def P(mask,t): 
    w=wgt[mask]; return (w*inn[mask][:,t-1]).sum()/w.sum()
res={}
for t in [2,11,4,6,10,1,12,9,5]:
    oi=[j for j,(w,h,a) in enumerate(G) if t in (h,a)]
    wins=np.stack([ (outs[:,j]==1) if t==G[j][1] else (outs[:,j]==0) for j in oi],1); k=wins.sum(1)
    r={'k%d'%kk:P(k==kk,t) for kk in (3,2,1,0)}
    r['sure3']=np.mean(status[t][k==3]==2); r['sure2']=np.mean(status[t][k==2]==2)
    # rooting: other games, under all outcomes and under win-out
    lev=[]
    for j,(w,h,a) in enumerate(G):
        if j in oi: continue
        mh=outs[:,j]==1; ma=~mh
        d_all=P(mh,t)-P(ma,t)
        wo=(k==3); d_wo=P(wo&mh,t)-P(wo&ma,t)
        lev.append((j,w,h,a,d_all,d_wo))
    r['lev']=lev; r['p_in']=P(np.ones(len(outs),bool),t)
    res[t]=r
for t,r in res.items():
    print(f"\n{nm[t]}  P(in)={r['p_in']:.0%} | win out {r['k3']:.0%} (sure {r['sure3']:.0%}) | 2W {r['k2']:.0%} (sure {r['sure2']:.0%}) | 1W {r['k1']:.0%} | 0W {r['k0']:.0%}")
    top=sorted(r['lev'],key=lambda x:-abs(x[4]))[:4]
    for j,w,h,a,da,dw in top:
        fav=h if da>0 else a; unf=a if da>0 else h
        print(f"   Wk{w}: root {nm[fav]} over {nm[unf]}  (+{abs(da)*100:.0f} pts overall; {abs(dw)*100:.0f} if they win out)")
import pickle; pickle.dump({t:{k:v for k,v in r.items()} for t,r in res.items()},open('scen.pkl','wb'))
