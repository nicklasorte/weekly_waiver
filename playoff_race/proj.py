import pickle, numpy as np
exec(open('scen.py').read().split("# exact enumeration")[0])
D=pickle.load(open('D.pkl','rb')); SD=D['SD']; mu=np.zeros(13)
for t in range(1,13): mu[t]=D['mu'][t]
rng=np.random.default_rng(5)
def sim(n,W0,PF0,games):
    Ws=np.tile(W0,(n,1)).astype(float); P=np.tile(PF0,(n,1))
    for w,h,a in games:
        sh=rng.normal(mu[h],SD,n); sa=rng.normal(mu[a],SD,n)
        Ws[:,h]+=sh>sa; Ws[:,a]+=sh<=sa; P[:,h]+=sh; P[:,a]+=sa
    return Ws,P
def top4(Ws,P):
    return ((-(Ws[:,1:]*1e5+P[:,1:])).argsort(1).argsort(1))<4
M=1200; NI=500
out={11:np.zeros((M,13)),12:np.zeros((M,13)),13:np.zeros((M,13))}
for m in range(M):
    W1,P1=W.astype(float).copy(),PF.astype(float).copy()
    for wk in (11,12,13):
        g=[x for x in G if x[0]==wk]
        Ws,P=sim(1,W1,P1,g); W1,P1=Ws[0],P[0]
        if wk==13: out[13][m,1:]=top4(Ws,P)[0]
        else:
            rest=[x for x in G if x[0]>wk]
            Wi,Pi=sim(NI,W1,P1,rest); out[wk][m,1:]=top4(Wi,Pi).mean(0)
pickle.dump(out,open('proj.pkl','wb'))
for t in range(1,13):
    print(t,[ (round(out[w][:,t].mean(),2),round(np.percentile(out[w][:,t],10),2),round(np.percentile(out[w][:,t],90),2)) for w in (11,12,13)], round(D['p_in'][t],2))
