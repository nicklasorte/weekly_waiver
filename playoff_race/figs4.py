import sys, glob, pickle, json, numpy as np
sd=glob.glob('/root/.claude/skills/synced/*/dataviz-resources/scripts')[0]; sys.path.insert(0,sd)
from matplotlib.patches import Rectangle
from onepager import OnePager
U=pickle.load(open('U.pkl','rb')); import os; OUT=os.environ.get('WW_PR_OUT', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'out')) + '/'
nm={1:"Chancellor's Chumps",2:"Fearsome Creatures",3:"Anton's Haircut",4:"nondescript humans",5:"Grim Keeper",6:"Mahomes Cookin",7:"Always Call Tails",8:"Rather be skiing",9:"Pro Bowlers",10:"Unpaid Interns",11:"Hounds of Higgins",12:"Zorpwave"}
sh={1:"Chumps",2:"Fearsome",3:"Anton's",4:"nondescript",5:"Grim Keeper",6:"Mahomes",7:"Call Tails",8:"Skiing",9:"Pro Bowlers",10:"Interns",11:"Hounds",12:"Zorpwave"}
W=U['W']; G=U['G']; P=U['p_in']; SC=U['sc']; LAD=U['lad']
rec=lambda t: f"{W[t]}-{11-W[t]}"
def opp(t,wk):
    for w,h,a in G:
        if w==wk and t in (h,a): return sh[a if t==h else h]
SRC="Source: ESPN league 1693524206 through Week 11. Model: points per game this season pulled toward the league average; 400,000 simulations of Weeks 12 and 13; tiebreak by total points. Ignores injuries, byes and waiver moves."

# ---------- fig19 cards: win out and you're in
cards=[11,2,10,4]
page=OnePager(headline="Win out and you're in: Hounds and Fearsome are locked, Interns and nondescript are 95% or better",
 subhead="Win both remaining games and the playoff spot is guaranteed, or nearly so. Always Call Tails has already clinched",
 source=SRC+" Locked means no combination of other results can keep the team out, checked across all 4,096 possible results of Weeks 12 and 13. Fearsome plays nondescript in Week 12 and Hounds in Week 13, so Hounds and Fearsome cannot both win out.",
 theme="modern",layout="hero",margin_right=0.4,
 alt="Four cards for Hounds of Higgins, Fearsome Creatures, Unpaid Interns and nondescript humans. Hounds and Fearsome are locked into the top 4 by winning both remaining games. Interns and nondescript make it in about 95 percent of simulations if they win both.")
ax=page.panel(0,title=None,grid=None); ax.axis('off'); T=page.theme
ax.set_xlim(0,100); ax.set_ylim(66,0)
w=23.2; gap=2.4
for i,t in enumerate(cards):
    x=i*(w+gap); locked=LAD[t]['sure'][2]>=.999
    ax.add_patch(Rectangle((x,4),w,48,color='#F4F6F9',lw=0)); ax.add_patch(Rectangle((x,4),w,3,color=T.accent,lw=0))
    ax.text(x+1.8,11.5,nm[t],ha='left',va='center',fontsize=T.label_pt+1,color=T.text,fontweight='bold')
    ax.text(x+1.8,16.5,f"Now {rec(t)}  |  {P[t]*100:.0f}% to make it",ha='left',va='center',fontsize=T.tick_pt+.5,color=T.muted)
    ax.add_patch(Rectangle((x+1.8,20.5),w-3.6,9.5,color=T.accent if locked else '#C9D6F7',lw=0))
    ax.text(x+w/2,25.3,'WIN OUT = LOCKED' if locked else f"WIN OUT = {SC[t]['k2']*100:.0f}% IN",ha='center',va='center',fontsize=T.label_pt,color='white' if locked else T.text,fontweight='bold')
    ax.text(x+1.8,34,'Must win',ha='left',va='center',fontsize=T.tick_pt+.5,color=T.muted)
    for k,wk in enumerate((12,13)):
        ax.text(x+1.8,39.5+k*5.5,f"Wk {wk}  vs {opp(t,wk)}",ha='left',va='center',fontsize=T.tick_pt+.5,color=T.text)
    ax.text(x+1.8,49.2,f"Win 1 of 2: {SC[t]['k1']*100:.0f}% in" if SC[t]['k1']<.995 else "Win 1 of 2: >99% in",ha='left',va='center',fontsize=T.tick_pt+.5,color=T.muted)
ax.add_patch(Rectangle((0,56),100,8.5,color='#F4F6F9',lw=0))
ax.text(1.8,58.8,f"Still alive but need help: Mahomes {SC[6]['k2']*100:.0f}% if it wins out, Zorpwave {SC[12]['k2']*100:.0f}%, Chumps {SC[1]['k2']*100:.0f}%.",ha='left',va='center',fontsize=T.tick_pt+.5,color=T.text)
ax.text(1.8,62.2,"Pro Bowlers, Grim Keeper, Skiing and Anton's are under 1%.",ha='left',va='center',fontsize=T.tick_pt+.5,color=T.muted)
page.save(OUT+'fig19_win_out_and_in')

# ---------- fig18 table
order=[t for t in sorted(nm,key=lambda t:-P[t]) if t!=7 and P[t]>=.01]
winout_mode={t for t in order if P[t]<.1}
def root(t):
    idx=5 if t in winout_mode else 4
    lev=[x for x in SC[t]['lev'] if not np.isnan(x[idx])]
    s=[]
    for x in sorted(lev,key=lambda x:-abs(x[idx]))[:2]:
        j,wk,h,a=x[:4]; d=x[idx]; fav,unf=(h,a) if d>0 else (a,h); s.append(f"Wk {wk}: {sh[fav]} beats {sh[unf]}")
    return s
sl=sum(P[t] for t in order)-0  # spots among non-Tails
page=OnePager(headline="Hounds and Fearsome are nearly in; five teams are fighting for about one more spot",
 subhead="Chance to make the top 4 by wins in each team's last two games, and the results to root for. Always Call Tails has clinched",
 source=SRC+" Locked means no result combination can keep the team out. Root-for results: rows above Zorpwave measured across all outcomes; Zorpwave and Chumps when they win out. Pro Bowlers, Grim Keeper, Skiing and Anton's are under 1%.",
 theme="modern",layout="hero",margin_right=0.4,
 alt="Table of seven playoff contenders showing playoff odds if they win both, one, or none of their last two games, with results to root for. Hounds and Fearsome are locked in by winning out.")
ax=page.panel(0,title=None,grid=None); ax.axis('off'); T=page.theme; cm=T.cmap()
nr=len(order); ax.set_xlim(0,108); ax.set_ylim(nr+.6,-1.1)
hdr=dict(fontsize=T.label_pt,color=T.muted,va='center',ha='center')
ax.text(0,-.6,'Team (record)',fontsize=T.label_pt,color=T.muted,va='center',ha='left')
cols=[('Win both',40),('Win 1 of 2',52),('Win none',64)]
for lab,x in cols: ax.text(x,-.6,lab,**hdr)
ax.text(70,-.6,'Root for (top two swing results)',fontsize=T.label_pt,color=T.muted,va='center',ha='left')
for i,t in enumerate(order):
    r=SC[t]
    if i%2==0: ax.add_patch(Rectangle((-1,i-.5),110,1,color='#F4F6F9',lw=0,zorder=0))
    ax.text(0,i,nm[t],ha='left',va='center',fontsize=T.label_pt,color=T.text,fontweight='bold')
    ax.text(25.5,i,rec(t),ha='right',va='center',fontsize=T.label_pt,color=T.muted)
    ax.text(27,i,f"{P[t]*100:.0f}% now" if P[t]>=.005 else '<1% now',ha='left',va='center',fontsize=T.tick_pt,color=T.muted)
    for (lab,x),k,kk in zip(cols,('k2','k1','k0'),(2,1,0)):
        v=r[k]
        if kk==2 and LAD[t]['sure'][2]>=.999:
            ax.add_patch(Rectangle((x-5.2,i-.4),10.4,.8,color=T.accent,lw=0,zorder=1)); ax.text(x,i,'LOCKED',ha='center',va='center',fontsize=T.label_pt,color='white',fontweight='bold'); continue
        ax.add_patch(Rectangle((x-5.2,i-.4),10.4,.8,color=cm(.04+.5*v),lw=0,zorder=1))
        txt='<1%' if v<.005 else ('>99%' if v>.995 else f"{v*100:.0f}%")
        ax.text(x,i,txt,ha='center',va='center',fontsize=T.label_pt,color=T.text,fontweight='bold' if kk==2 else 'normal')
    s=root(t)
    ax.text(70,i-.17,s[0],ha='left',va='center',fontsize=T.tick_pt,color=T.text); ax.text(70,i+.2,s[1],ha='left',va='center',fontsize=T.tick_pt,color=T.text)
page.save(OUT+'fig18_paths_to_playoffs_wk12')
print('rows',[sh[t] for t in order]); print({sh[t]:[round(SC[t][k],3) for k in('k2','k1','k0')] for t in order}); print({sh[t]:root(t) for t in order})
