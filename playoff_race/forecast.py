import sys, glob, json
sd=glob.glob('/root/.claude/skills/synced/*/dataviz-resources/scripts')[0]; sys.path.insert(0,sd)
import numpy as np, pandas as pd
from math import erf, sqrt
from matplotlib.patches import Rectangle
from onepager import OnePager
sch=json.load(open('sched.json'))['2026']
nm={1:"Chancellor's Chumps",2:"Fearsome Creatures",3:"Anton's Haircut",4:"nondescript humans",5:"Grim Keeper",6:"Mahomes Cookin",7:"Always Call Tails",8:"Rather be skiing",9:"Pro Bowlers",10:"Unpaid Interns",11:"Hounds of Higgins",12:"Zorpwave"}
sh={1:"Chumps",2:"Fearsome",3:"Anton's",4:"nondescript",5:"Grim Keeper",6:"Mahomes",7:"Always Call Tails",8:"Skiing",9:"Pro Bowlers",10:"Interns",11:"Hounds",12:"Zorpwave"}
played=[m for m in sch if m[0]<=10]; fut=[m for m in sch if m[0]>10]
W=np.zeros(13);PF=np.zeros(13);N=np.zeros(13);sc=[]
for w,h,hp,a,ap,_ in played:
    W[h]+=hp>ap;W[a]+=ap>hp;PF[h]+=hp;PF[a]+=ap;N[h]+=1;N[a]+=1;sc+=[hp,ap]
L=np.mean(sc); SD=np.std(np.concatenate([[x for x in sc]]))*0.0+27.0  # weekly noise
# pooled within-team SD
tm={t:[] for t in range(1,13)}
for w,h,hp,a,ap,_ in played: tm[h].append(hp); tm[a].append(ap)
SD=np.sqrt(np.mean([np.var(v,ddof=1) for v in tm.values()])); K=6
mu=(PF+K*L)/(N+K)
print('L',round(L,1),'SD',round(SD,1))
def wp(a,b): z=(mu[a]-mu[b])/(SD*sqrt(2)); return .5*(1+erf(z/sqrt(2)))
n=20000; rng=np.random.default_rng(11)
Ws=np.tile(W,(n,1)); P=np.tile(PF,(n,1))
for w,h,_,a,_,_ in fut:
    sh_=rng.normal(mu[h],SD,n); sa=rng.normal(mu[a],SD,n)
    Ws[:,h]+=sh_>sa; Ws[:,a]+=sa>sh_; P[:,h]+=sh_; P[:,a]+=sa
rank=(-(Ws[:,1:]*1e5+P[:,1:])).argsort(1).argsort(1)
pp=(rank<4).mean(0); seed1=(rank==0).mean(0)
rows=[]
for t in range(1,13):
    ow=[]
    for w in (11,12,13):
        for ww,h,_,a,_,_ in fut:
            if ww==w and t in (h,a): o=a if t==h else h; ow.append((o,wp(t,o)))
    f=Ws[:,t]
    rows.append(dict(t=t,w=int(W[t]),l=int(N[t]-W[t]),pf=PF[t],p=pp[t-1],s1=seed1[t-1],ew=f.mean(),lo=np.percentile(f,10),hi=np.percentile(f,90),opp=ow))
df=pd.DataFrame(rows).sort_values(['p','ew'],ascending=False).reset_index(drop=True)
print(df[['t','w','l','p','s1','ew','lo','hi']].round(3).to_string())
df.to_pickle('fc.pkl')
live=df[(df.p>.1)&(df.p<.9)]
print('live',list(live.t),'sum p',df.p.sum())
# ---- page
live_n=len(live)
top=df.iloc[0]
page=OnePager(headline=f"Weeks 11 to 13: {live_n} teams are fighting for 3 open playoff spots",
 subhead="Forecast for every team: modeled playoff odds, likely final wins, and the chance of winning each remaining game. Blue bars mark teams with a real shot (10% to 90%)",
 source="Model: each team's points per game this season, pulled toward the league average, with weekly ups and downs; 20,000 simulations of Weeks 11 to 13. Ignores injuries, byes, trades and waiver moves. Top 4 make the playoffs, ties broken by points.",
 theme="modern",layout="hero",margin_right=0.5,
 alt="Forecast board for all 12 teams ranked by playoff odds, with a bar for playoff chance, a range of final wins, and win chances for the Week 11, 12 and 13 games.")
ax=page.panel(0,title=None,grid=None); ax.axis('off')
T=page.theme; cm=T.cmap()
ax.set_xlim(0,106); ax.set_ylim(12.2,-1.4)
hdr=dict(fontsize=T.label_pt,color=T.muted,va='center')
ax.text(0,-.8,'Team (record)',ha='left',**hdr)
ax.text(30,-.8,'Playoff odds',ha='left',**hdr)
ax.text(56,-.8,'Final wins (range)',ha='left',**hdr)
for k,w in enumerate((11,12,13)): ax.text(83.7+k*6.6,-.8,f'Wk {w}',ha='center',**hdr)
ax.text(87.5,-1.25,'Chance to win the game',ha='center',fontsize=T.label_pt,color=T.muted,va='center') if False else None
for i,r in df.iterrows():
    y=i
    if i%2==0: ax.add_patch(Rectangle((-1,y-.5),108,1,color='#F4F6F9',lw=0,zorder=0))
    ax.text(0,y,f"{nm[r.t]}",ha='left',va='center',fontsize=T.label_pt,color=T.text,fontweight='bold' if 0.1<r.p<.9 else 'normal')
    ax.text(27.5,y,f"{r.w}-{r.l}",ha='right',va='center',fontsize=T.label_pt,color=T.muted)
    liveb=0.1<r.p<0.9
    ax.add_patch(Rectangle((30,y-.22),20,.44,color='#E3E7EE',lw=0,zorder=1))
    ax.add_patch(Rectangle((30,y-.22),20*r.p,.44,color=T.accent if liveb else T.context,lw=0,zorder=2))
    lab='clinched' if r.p>=.999 else ('<1%' if r.p<.005 else f"{r.p*100:.0f}%")
    ax.text(51,y,lab,ha='left',va='center',fontsize=T.label_pt,color=T.text,fontweight='bold' if liveb else 'normal')
    # final wins range on axis 56..76 for wins 3..13
    def X(v): return 57+(v-3)/10*16
    ax.plot([X(r.lo),X(r.hi)],[y,y],color=T.accent if liveb else T.context,lw=4,solid_capstyle='round',zorder=2)
    ax.plot([X(r.ew)],[y],'o',color='white',mec=T.text,mew=1.2,ms=5,zorder=3)
    ax.text(74.5,y,f"{r.ew:.1f}",ha='left',va='center',fontsize=T.label_pt,color=T.text)
    for k,(o,p) in enumerate(r.opp):
        x0=81+k*6.6
        ax.add_patch(Rectangle((x0,y-.42),5.4,.84,color=cm(.05+.55*p),lw=0,zorder=1))
        ax.text(x0+2.7,y,f"{p*100:.0f}%",ha='center',va='center',fontsize=T.label_pt,color=T.text)
for v in (3,5,7,9,11,13): ax.text(57+(v-3)/10*16,11.85,str(v),ha='center',va='center',fontsize=T.tick_pt,color=T.muted)
ax.text(57,12.35,'Dot is the expected total; line spans the 10th to 90th percentile.',ha='left',va='center',fontsize=T.tick_pt,color=T.muted) if False else None
page.save(__import__('os').path.join(__import__('os').environ.get('WW_PR_OUT', __import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)), 'out')), 'fig7_forecast_board'))
