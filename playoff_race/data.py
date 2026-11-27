import json, itertools, pickle, numpy as np
exec(open('scen.py').read().split("# exact enumeration")[0])   # nm, G, W, PF, played, fut, sch
tm={t:[] for t in range(1,13)}; sc=[]
for w,h,hp,a,ap,_ in played: tm[h].append(hp); tm[a].append(ap); sc+=[hp,ap]
L=np.mean(sc); SD=float(np.sqrt(np.mean([np.var(v,ddof=1) for v in tm.values()]))); K=6
mu=(PF+K*L)/(10+K)
rng=np.random.default_rng(21)
def simulate(n,W0,PF0,N0,games,mu,rng):
    Ws=np.tile(W0,(n,1)).astype(float); P=np.tile(PF0,(n,1)); hw=np.zeros((n,len(games)),bool)
    for j,(w,h,a) in enumerate(games):
        sh=rng.normal(mu[h],SD,n); sa=rng.normal(mu[a],SD,n)
        hw[:,j]=sh>sa; Ws[:,h]+=hw[:,j]; Ws[:,a]+=~hw[:,j]; P[:,h]+=sh; P[:,a]+=sa
    return Ws,P,hw
n=400000
Ws,P,hw=simulate(n,W,PF,10,G,mu,rng)
key=Ws[:,1:]*1e5+P[:,1:]
order=(-key).argsort(1); rank=order.argsort(1)   # rank[:,t-1]
inn=rank<4
D={}
D['p_in']={t:float(inn[:,t-1].mean()) for t in range(1,13)}
D['seed']={t:[float((rank[:,t-1]==s).mean()) for s in range(4)] for t in range(1,13)}
# semifinal pairs
top=order[:,:4]+1
pairs={}
for a_,b_ in ((0,3),(1,2)):
    x=np.minimum(top[:,a_],top[:,b_]); y=np.maximum(top[:,a_],top[:,b_])
    code=x*100+y; u,c=np.unique(code,return_counts=True)
    for uu,cc in zip(u,c): pairs[(int(uu//100),int(uu%100),'1v4' if a_==0 else '2v3')]=cc/n
D['pairs']=pairs
# title odds: 2-week matchups
def two(a,b):
    sa=rng.normal(2*mu[a],SD*np.sqrt(2)); sb=rng.normal(2*mu[b],SD*np.sqrt(2)); return np.where(sa>sb,a,b)
w1=two(top[:,0],top[:,3]); w2=two(top[:,1],top[:,2]); champ=two(w1,w2)
D['title']={t:float((champ==t).mean()) for t in range(1,13)}
D['final']={t:float(((w1==t)|(w2==t)).mean()) for t in range(1,13)}
# week 11 rooting
g11=[j for j,(w,h,a) in enumerate(G) if w==11]
root={}
for j in g11:
    w,h,a=G[j]; m=hw[:,j]
    root[j]=dict(h=h,a=a,ph=float(m.mean()),eff={t:float(inn[m,t-1].mean()-inn[~m,t-1].mean()) for t in range(1,13)},
                 pin_h={t:float(inn[m,t-1].mean()) for t in range(1,13)},pin_a={t:float(inn[~m,t-1].mean()) for t in range(1,13)})
D['root']=root
# odds history weeks 1..10
hist={}
for wk in range(1,11):
    W0=np.zeros(13);PF0=np.zeros(13);sc2=[]
    for w,h,hp,a,ap,_ in sch_all if False else []: pass
    hist[wk]=None
sch=json.load(open('sched.json'))['2026']
for wk in range(1,11):
    W0=np.zeros(13);PF0=np.zeros(13);sc2=[]
    for w,h,hp,a,ap,_ in sch:
        if w<=wk: W0[h]+=hp>ap;W0[a]+=ap>hp;PF0[h]+=hp;PF0[a]+=ap;sc2+=[hp,ap]
    L2=np.mean(sc2); mu2=(PF0+K*L2)/(wk+K)
    gm=[(w,h,a) for w,h,_,a,_,_ in sch if wk<w<=13]
    Wk,Pk,_=simulate(20000,W0,PF0,wk,gm,mu2,rng)
    rk=(-(Wk[:,1:]*1e5+Pk[:,1:])).argsort(1).argsort(1)
    hist[wk]={t:float((rk[:,t-1]<4).mean()) for t in range(1,13)}
D['hist']=hist
# prize ledger and luck (weeks 1-10)
wkscore={w:{} for w in range(1,11)}
for w,h,hp,a,ap,_ in sch:
    if w<=10: wkscore[w][h]=hp; wkscore[w][a]=ap
prize={t:[] for t in range(1,13)}
for w in range(1,11):
    o=sorted(wkscore[w],key=lambda t:-wkscore[w][t])
    for i,t in enumerate(o): prize[t].append({0:10,1:5,10:-5,11:-10}.get(i,0))
D['prize']=prize; D['wkscore']=wkscore
ap={t:0 for t in range(1,13)}
for w in range(1,11):
    s=wkscore[w]
    for t in s: ap[t]+=sum(s[t]>s[o] for o in s if o!=t)/11
D['expw']=ap; D['W']={t:int(W[t]) for t in range(1,13)}; D['PF']={t:float(PF[t]) for t in range(1,13)}
# exact clinch/alive ladder
outs=np.array(list(itertools.product([0,1],repeat=18)),dtype=np.int8)
Wf=np.tile(W,(len(outs),1)).astype(np.int16)
for j,(w,h,a) in enumerate(G): Wf[:,h]+=outs[:,j]; Wf[:,a]+=1-outs[:,j]
lad={}
for t in range(1,13):
    ge=(Wf[:,1:]>=Wf[:,[t]]).sum(1)-1; gt=(Wf[:,1:]>Wf[:,[t]]).sum(1)
    st=np.where(ge<=3,2,np.where(gt>=4,0,1))
    oi=[j for j,(w,h,a) in enumerate(G) if t in (h,a)]
    k=sum((outs[:,j]==1) if t==G[j][1] else (outs[:,j]==0) for j in oi)
    clinch=None; alive=None
    for kk in range(0,4):
        s_=st[k==kk]
        if clinch is None and (s_==2).all(): clinch=kk
        if alive is None and (s_>=1).any(): alive=kk
    lad[t]=dict(clinch=clinch,alive=alive,best=int(W[t])+3,
                sure=[float((st[k==kk]==2).mean()) for kk in range(4)])
D['ladder']=lad
D['mu']={t:float(mu[t]) for t in range(1,13)}; D['SD']=SD; D['L']=float(L)
pickle.dump(D,open('D.pkl','wb'))
print('title',{nm[t]:round(v,3) for t,v in sorted(D['title'].items(),key=lambda x:-x[1])})
print('p_in',{nm[t]:round(v,3) for t,v in D['p_in'].items()})
print('ladder',{nm[t]:(v['clinch'],v['alive']) for t,v in lad.items()})
print('prize net',{nm[t]:sum(v) for t,v in prize.items()})
print('luck',{nm[t]:round(D['W'][t]-ap[t],1) for t in ap})
print('hist wk9->10',{nm[t]:(round(hist[9][t],2),round(hist[10][t],2)) for t in range(1,13)})
