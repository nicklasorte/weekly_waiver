import json, itertools, numpy as np, pandas as pd
from math import erf, sqrt
nm={1:"Chumps",2:"Fearsome",3:"Anton's",4:"nondescript",5:"Grim Keeper",6:"Mahomes",7:"Always Call Tails",8:"Skiing",9:"Pro Bowlers",10:"Interns",11:"Hounds",12:"Zorpwave"}
sch=json.load(open('sched.json'))['2026']
played=[m for m in sch if m[0]<=10]; fut=[m for m in sch if m[0]>10]
W=np.zeros(13,int);PF=np.zeros(13)
for w,h,hp,a,ap,_ in played: W[h]+=hp>ap;W[a]+=ap>hp;PF[h]+=hp;PF[a]+=ap
G=[(w,h,a) for w,h,_,a,_,_ in fut]  # 18 games
print(len(G))
# exact enumeration
n=len(G); outs=np.array(list(itertools.product([0,1],repeat=n)),dtype=np.int8)  # 1=home wins
Wf=np.tile(W,(len(outs),1)).astype(np.int16)
for j,(w,h,a) in enumerate(G):
    Wf[:,h]+=outs[:,j]; Wf[:,a]+=1-outs[:,j]
# status: sure-in if others with >= wins <=3 ; sure-out if others with > wins >=4 ; else tiebreak
status={}
for t in range(1,13):
    ge=(Wf[:,1:]>=Wf[:,[t]]).sum(1)-1; gt=(Wf[:,1:]>Wf[:,[t]]).sum(1)
    st=np.where(ge<=3,2,np.where(gt>=4,0,1))
    status[t]=st
# own-games pattern
def own_idx(t): return [j for j,(w,h,a) in enumerate(G) if t in (h,a)]
def own_win(t,j):
    w,h,a=G[j]; return outs[:,j]==1 if t==h else outs[:,j]==0
print("WIN OUT / own-record guarantees (exact, no model):")
for t in [2,11,4,6,10,1,7,12,9]:
    ow=np.stack([own_win(t,j) for j in own_idx(t)],1); k=ow.sum(1)
    line=[]
    for kk in (3,2,1,0):
        m=k==kk; st=status[t][m]
        line.append(f"{kk}W: in {np.mean(st==2):.0%} / tiebreak {np.mean(st==1):.0%} / out {np.mean(st==0):.0%}")
    print(nm[t],'|',' | '.join(line))
np.save('outs.npy',outs)
