import json, numpy as np, pickle
from math import erf, sqrt
exec(open('scen.py').read().split("# exact enumeration")[0])
tm={t:[] for t in range(1,13)}; sc=[]
for w,h,hp,a,ap,_ in played: tm[h].append(hp); tm[a].append(ap); sc+=[hp,ap]
L=np.mean(sc); SD=np.sqrt(np.mean([np.var(v,ddof=1) for v in tm.values()])); K=6
mu=(PF+K*L)/(10+K)
n=400000; rng=np.random.default_rng(5)
Ws=np.tile(W,(n,1)); P=np.tile(PF,(n,1)); hw=np.zeros((n,18),bool)
for j,(w,h,a) in enumerate(G):
    sh=rng.normal(mu[h],SD,n); sa=rng.normal(mu[a],SD,n)
    hw[:,j]=sh>sa; Ws[:,h]+=hw[:,j]; Ws[:,a]+=~hw[:,j]; P[:,h]+=sh; P[:,a]+=sa
rank=(-(Ws[:,1:]*1e5+P[:,1:])).argsort(1).argsort(1); inn=rank<4
print('P(in):',{nm[t]:round(inn[:,t-1].mean(),3) for t in range(1,13)})
out={}
for t in [2,11,4,6,10,1,12,9,5,3,8]:
    oi=[j for j,(w,h,a) in enumerate(G) if t in (h,a)]
    k=sum(hw[:,j] if t==G[j][1] else ~hw[:,j] for j in oi).astype(int)
    r={f'k{kk}':float(inn[k==kk,t-1].mean()) for kk in (3,2,1,0)}
    r['p']=float(inn[:,t-1].mean())
    # sure-in under win-out from sim wins only: others >=8
    lev=[]
    for j,(w,h,a) in enumerate(G):
        if j in oi: continue
        mh=hw[:,j]; d=inn[mh,t-1].mean()-inn[~mh,t-1].mean()
        wo=k==3; dwo=inn[wo&mh,t-1].mean()-inn[wo&~mh,t-1].mean() if (wo&mh).sum()>200 and (wo&~mh).sum()>200 else float('nan')
        lev.append((j,w,h,a,float(d),float(dwo)))
    r['lev']=lev; out[t]=r
pickle.dump(out,open('scen3.pkl','wb'))
for t,r in out.items():
    print(nm[t],{k:round(v,3) for k,v in r.items() if k!='lev'})
    for j,w,h,a,d,dwo in sorted(r['lev'],key=lambda x:-abs(x[4]))[:3]:
        fav,unf=(h,a) if d>0 else (a,h); print('    Wk',w,nm[fav],'over',nm[unf],round(abs(d)*100,1),'pts; win-out',round(abs(dwo)*100,1))
