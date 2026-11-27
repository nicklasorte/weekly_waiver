import json, itertools, pickle, numpy as np
nm={1:"Chancellor's Chumps",2:"Fearsome Creatures",3:"Anton's Haircut",4:"nondescript humans",5:"Grim Keeper",6:"Mahomes Cookin",7:"Always Call Tails",8:"Rather be skiing",9:"Pro Bowlers",10:"Unpaid Interns",11:"Hounds of Higgins",12:"Zorpwave"}
PW=11
sch=json.load(open('sched.json'))['2026']
played=[m for m in sch if m[0]<=PW]; fut=[m for m in sch if m[0]>PW]
def state(upto):
    W=np.zeros(13);PF=np.zeros(13);sc=[];tm={t:[] for t in range(1,13)}
    for w,h,hp,a,ap,_ in sch:
        if w<=upto: W[h]+=hp>ap;W[a]+=ap>hp;PF[h]+=hp;PF[a]+=ap;sc+=[hp,ap];tm[h].append(hp);tm[a].append(ap)
    L=np.mean(sc); SD=float(np.sqrt(np.mean([np.var(v,ddof=1) for v in tm.values()]))); K=6
    return W,PF,L,SD,(PF+K*L)/(upto+K)
W,PF,L,SD,mu=state(PW)
G=[(w,h,a) for w,h,_,a,_,_ in fut]; n=len(G)
rng=np.random.default_rng(31)
LIVE={int(k):v for k,v in json.load(open('live12.json')).items()}
def simulate(N,W0,PF0,games,mu):
    Ws=np.tile(W0,(N,1)).astype(float); P=np.tile(PF0,(N,1)); hw=np.zeros((N,len(games)),bool)
    for j,(w,h,a) in enumerate(games):
        if w==12:
            def fin(t):
                cur,rem,pj=LIVE[t]; f=rem/pj; m=rem*(0.5+0.5*mu[t]/pj)
                return cur+rng.normal(m,SD*np.sqrt(f),N)
            sh=fin(h); sa=fin(a)
        else:
            sh=rng.normal(mu[h],SD,N); sa=rng.normal(mu[a],SD,N)
        hw[:,j]=sh>sa; Ws[:,h]+=hw[:,j]; Ws[:,a]+=~hw[:,j]; P[:,h]+=sh; P[:,a]+=sa
    return Ws,P,hw
N=400000
Ws,P,hw=simulate(N,W,PF,G,mu)
order=(-(Ws[:,1:]*1e5+P[:,1:])).argsort(1); rank=order.argsort(1); inn=rank<4
U=dict(W={t:int(W[t]) for t in range(1,13)},PF={t:float(PF[t]) for t in range(1,13)},mu={t:float(mu[t]) for t in range(1,13)},SD=SD,L=float(L),G=G)
U['p_in']={t:float(inn[:,t-1].mean()) for t in range(1,13)}
U['seed']={t:[float((rank[:,t-1]==s).mean()) for s in range(4)] for t in range(1,13)}
# title odds
def two(a,b):
    sa=rng.normal(2*mu[a],SD*np.sqrt(2)); sb=rng.normal(2*mu[b],SD*np.sqrt(2)); return np.where(sa>sb,a,b)
top=order[:,:4]+1
w1=two(top[:,0],top[:,3]); w2=two(top[:,1],top[:,2]); champ=two(w1,w2)
U['title']={t:float((champ==t).mean()) for t in range(1,13)}
# exact enumeration
outs=np.array(list(itertools.product([0,1],repeat=n)),dtype=np.int8)
Wf=np.tile(W,(len(outs),1)).astype(np.int16)
for j,(w,h,a) in enumerate(G): Wf[:,h]+=outs[:,j]; Wf[:,a]+=1-outs[:,j]
def own(t): return [j for j,(w,h,a) in enumerate(G) if t in (h,a)]
def ownwin_sim(t): return sum(hw[:,j] if t==G[j][1] else ~hw[:,j] for j in own(t)).astype(int)
def ownwin_ex(t): return sum((outs[:,j]==1) if t==G[j][1] else (outs[:,j]==0) for j in own(t))
lad={}; sc3={}
for t in range(1,13):
    ge=(Wf[:,1:]>=Wf[:,[t]]).sum(1)-1; gt=(Wf[:,1:]>Wf[:,[t]]).sum(1)
    st=np.where(ge<=3,2,np.where(gt>=4,0,1)); k=ownwin_ex(t)
    lad[t]=dict(sure=[float((st[k==kk]==2).mean()) for kk in range(3)],alive=[float((st[k==kk]>=1).mean()) for kk in range(3)])
    ks=ownwin_sim(t); r={f'k{kk}':float(inn[ks==kk,t-1].mean()) for kk in (2,1,0)}; r['p']=U['p_in'][t]
    lev=[]
    for j,(w,h,a) in enumerate(G):
        if j in own(t): continue
        mh=hw[:,j]; d=inn[mh,t-1].mean()-inn[~mh,t-1].mean(); wo=ks==2
        dwo=inn[wo&mh,t-1].mean()-inn[wo&~mh,t-1].mean() if (wo&mh).sum()>200 and (wo&~mh).sum()>200 else float('nan')
        lev.append((j,w,h,a,float(d),float(dwo)))
    r['lev']=lev; sc3[t]=r
U['lad']=lad; U['sc']=sc3
# rooting for week 12 games
root={}
for j,(w,h,a) in enumerate(G):
    if w!=12: continue
    m=hw[:,j]; root[j]=dict(h=h,a=a,ph=float(m.mean()),eff={t:float(inn[m,t-1].mean()-inn[~m,t-1].mean()) for t in range(1,13)})
U['root']=root
# odds history 1..11
hist={}
for wk in []:
    W0,P0,L2,SD2,mu2=state(wk)
    gm=[(w,h,a) for w,h,_,a,_,_ in sch if wk<w<=13]
    Wk,Pk,_=simulate(20000,W0,P0,gm,mu2)
    rk=(-(Wk[:,1:]*1e5+Pk[:,1:])).argsort(1).argsort(1)
    hist[wk]={t:float((rk[:,t-1]<4).mean()) for t in range(1,13)}
U['hist']=hist
pickle.dump(U,open('U12.pkl','wb'))
print('W',{nm[t]:int(W[t]) for t in nm}); print('p_in',{nm[t]:round(v,3) for t,v in sorted(U['p_in'].items(),key=lambda x:-x[1])})
print('title',{nm[t]:round(v,3) for t,v in sorted(U['title'].items(),key=lambda x:-x[1]) if v>.005})
for t in sorted(nm,key=lambda t:-U['p_in'][t]):
    print(nm[t],'sure',[round(x,2) for x in lad[t]['sure']],'alive',[round(x,2) for x in lad[t]['alive']],'k',round(sc3[t]['k2'],3),round(sc3[t]['k1'],3),round(sc3[t]['k0'],3))
print('G',G)
