import json, numpy as np, pandas as pd, collections
d=json.load(open('sched.json'))
REG={'2023':14,'2024':14,'2025':14,'2026':13}
LAST={'2023':14,'2024':14,'2025':14,'2026':10}
rng=np.random.default_rng(7)
allsc=[x for s in d for r in d[s] if r[0]<=LAST[s] for x in (r[2],r[4])]
SD=np.std(allsc); L=np.mean(allsc); K=6
out=[];recs=[]
for s,m in d.items():
    for wk in range(1,LAST[s]+1):
        W=np.zeros(13);PF=np.zeros(13);N=np.zeros(13)
        for w,h,hp,a,ap,_ in m:
            if w>wk: continue
            W[h]+=hp>ap;W[a]+=ap>hp;PF[h]+=hp;PF[a]+=ap;N[h]+=1;N[a]+=1
        order=sorted(range(1,13),key=lambda t:(-W[t],-PF[t]))
        for i,t in enumerate(order): recs.append((s,wk,t,int(W[t]),int(N[t]-W[t]),round(PF[t],2),i+1))
        mu=(PF+K*L)/(N+K)
        fut=[r for r in m if wk<r[0]<=REG[s]]
        n=4000
        Ws=np.tile(W,(n,1));P=np.tile(PF,(n,1))
        for w,h,_,a,_,_ in fut:
            sh=rng.normal(mu[h],SD,n); sa=rng.normal(mu[a],SD,n)
            Ws[:,h]+=sh>sa; Ws[:,a]+=sa>sh; P[:,h]+=sh; P[:,a]+=sa
        key=Ws[:,1:]*1e5+P[:,1:]
        rank=(-key).argsort(1).argsort(1)
        prob=(rank<4).mean(0)
        for t in range(1,13): out.append((s,wk,t,prob[t-1]))
pr=pd.DataFrame(out,columns=['season','week','team','p_playoff'])
pr['unc']=pr.p_playoff*(1-pr.p_playoff)
pr.to_csv('playoff_prob.csv',index=False)
pd.DataFrame(recs,columns=['season','week','team_id','wins','losses','pf','seed']).to_csv('ncfom_weekly_records_2023_2026.csv',index=False)
g=pr.groupby(['season','week']).agg(live=('p_playoff',lambda x:((x>.1)&(x<.9)).sum()),unc=('unc','sum'),maxp=('p_playoff','max')).reset_index()
g['rem']=g.apply(lambda r:REG[r.season]-r.week,axis=1)
pd.set_option('display.width',150)
print(g[g.rem.isin([4,3,2])].to_string())
print(pr[(pr.season=='2026')&(pr.week==10)].sort_values('p_playoff',ascending=False).round(3).to_string())
g.to_csv('race_summary.csv',index=False)
