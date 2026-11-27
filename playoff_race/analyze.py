import json, collections, pandas as pd
d=json.load(open('sched.json'))
REG={'2023':14,'2024':14,'2025':14,'2026':13}
LAST={'2023':14,'2024':14,'2025':14,'2026':10}
rows=[]
for s,m in d.items():
    for wk in range(1,LAST[s]+1):
        W=collections.Counter({t:0 for t in range(1,13)}); PF=collections.Counter()
        for w,h,hp,a,ap,_ in m:
            if w>wk: continue
            W[h]+=hp>ap; W[a]+=ap>hp; PF[h]+=hp; PF[a]+=ap
        order=sorted(W,key=lambda t:(-W[t],-PF[t]))
        rem=REG[s]-wk
        w4=W[order[3]]; w5=W[order[4]]
        maxw={t:W[t]+rem for t in W}
        elim=[];clin=[]
        for t in W:
            # eliminated: at least 4 other teams have current wins > t's max wins
            if sum(W[o]>maxw[t] for o in W if o!=t)>=4: elim.append(t)
            # clinched: at most 3 others can reach >= t's current wins (conservative, ties count)
            if sum(maxw[o]>=W[t] for o in W if o!=t)<=3: clin.append(t)
        alive=[t for t in W if t not in elim]
        open_spots=4-len(clin)
        contenders=len(alive)-len(clin)
        rows.append(dict(season=s,week=wk,rem=rem,w1=W[order[0]],w4=w4,w5=w5,w8=W[order[7]],gap_1_4=W[order[0]]-w4,
            within1=sum(1 for t in W if t!=order[3] and abs(W[t]-w4)<=1),
            within2=sum(1 for t in W if t!=order[3] and abs(W[t]-w4)<=2),
            clinched=len(clin),eliminated=len(elim),open_spots=open_spots,contenders=contenders,
            standings=[(t,W[t]) for t in order]))
df=pd.DataFrame(rows)
df.to_pickle('pr.pkl')
pd.set_option('display.width',200)
print(df[df.week.isin([8,9,10,11,12])][['season','week','rem','w1','w4','w5','within1','within2','clinched','eliminated','open_spots','contenders']].to_string())
print(df[(df.season=='2026')&(df.week==10)].standings.iloc[0])
