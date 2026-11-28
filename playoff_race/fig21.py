import sys, glob, pickle, json, numpy as np
sd=glob.glob('/root/.claude/skills/synced/*/dataviz-resources/scripts')[0]; sys.path.insert(0,sd)
from matplotlib.patches import Rectangle
from onepager import OnePager
U=pickle.load(open('U12.pkl','rb')); import os; OUT=os.environ.get('WW_PR_OUT', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'out')) + '/'
nm={1:"Chancellor's Chumps",2:"Fearsome Creatures",3:"Anton's Haircut",4:"nondescript humans",5:"Grim Keeper",6:"Mahomes Cookin",7:"Always Call Tails",8:"Rather be skiing",9:"Pro Bowlers",10:"Unpaid Interns",11:"Hounds of Higgins",12:"Zorpwave"}
sh={1:"Chumps",2:"Fearsome",3:"Anton's",4:"nondescript",5:"Grim Keeper",6:"Mahomes",7:"Call Tails",8:"Skiing",9:"Pro Bowlers",10:"Interns",11:"Hounds",12:"Zorpwave"}
W=U['W']; G=U['G']; P=U['p_in']; SC=U['sc']; LAD=U['lad']
rec=lambda t: f"{W[t]}-{11-W[t]}"
def opp(t,wk):
    for w,h,a in G:
        if w==wk and t in (h,a): return sh[a if t==h else h]
import json
LIVE={int(k):v for k,v in json.load(open('live12.json')).items()}
R=U['root']; wp={}
for j,r in R.items(): wp[r['h']]=r['ph']; wp[r['a']]=1-r['ph']
SRC="Source: ESPN league 1693524206, live Week 12 scores (Friday Nov 27, 5:56 pm ET) and ESPN projections for players yet to play. Model: points per game this season pulled toward the league average; 400,000 simulations; tiebreak by total points. Ignores injuries and waiver moves."
cards=[11,2,10,4]
page=OnePager(headline="Still win and you're in: Fearsome and Hounds are locked with two wins, Interns and nondescript are in about 99% of the time",
 subhead="Updated with live Week 12 scores. Always Call Tails has clinched the top 4",
 source=SRC+" Locked means no combination of other results can keep the team out, checked across all 4,096 possible results of Weeks 12 and 13. Fearsome plays Hounds in Week 13, so they cannot both win out.",
 theme="modern",layout="hero",margin_right=0.4,
 alt="Four cards for Hounds of Higgins, Fearsome Creatures, Unpaid Interns and nondescript humans with live Week 12 scores, chance to win this week, and playoff odds if they win both remaining games.")
ax=page.panel(0,title=None,grid=None); ax.axis('off'); T=page.theme
ax.set_xlim(0,100); ax.set_ylim(72,0)
w=23.2; gap=2.4
for i,t in enumerate(cards):
    x=i*(w+gap); locked=LAD[t]['sure'][2]>=.999
    o=[g for g in G if g[0]==12 and t in g[1:]][0]; ot=o[2] if o[1]==t else o[1]
    ax.add_patch(Rectangle((x,4),w,54,color='#F4F6F9',lw=0)); ax.add_patch(Rectangle((x,4),w,3,color=T.accent,lw=0))
    ax.text(x+1.8,11.5,nm[t],ha='left',va='center',fontsize=T.label_pt+1,color=T.text,fontweight='bold')
    ax.text(x+1.8,16.5,f"Now {rec(t)}  |  {P[t]*100:.0f}% to make it",ha='left',va='center',fontsize=T.tick_pt+.5,color=T.muted)
    ax.add_patch(Rectangle((x+1.8,20.5),w-3.6,9.5,color=T.accent if locked else '#C9D6F7',lw=0))
    ax.text(x+w/2,25.3,'WIN OUT = LOCKED' if locked else f"WIN OUT = {SC[t]['k2']*100:.0f}% IN",ha='center',va='center',fontsize=T.label_pt,color='white' if locked else T.text,fontweight='bold')
    ax.text(x+1.8,34,f"Live Wk 12 vs {sh[ot]}",ha='left',va='center',fontsize=T.tick_pt+.5,color=T.muted)
    ax.text(x+1.8,40,f"{LIVE[t][0]:.0f} to {LIVE[ot][0]:.0f}",ha='left',va='center',fontsize=T.label_pt+3,color=T.text,fontweight='bold')
    ax.text(x+1.8,46,f"{wp[t]*100:.0f}% to win this week",ha='left',va='center',fontsize=T.tick_pt+.5,color=T.text)
    ax.text(x+1.8,51.5,f"Win Wk 12 only: {SC[t]['k1']*100:.0f}% in" if SC[t]['k1']<.995 else "Win 1 of 2: >99% in",ha='left',va='center',fontsize=T.tick_pt+.5,color=T.muted)
    ax.text(x+1.8,55.3,f"Lose both: {SC[t]['k0']*100:.0f}% in" if SC[t]['k0']>=.005 else "Lose both: out",ha='left',va='center',fontsize=T.tick_pt+.5,color=T.muted)
ax.add_patch(Rectangle((0,61),100,9,color='#F4F6F9',lw=0))
ax.text(1.8,64,f"Still alive but need help: Mahomes {SC[6]['k2']*100:.0f}% if it wins out, Zorpwave {SC[12]['k2']*100:.0f}%, Chumps {SC[1]['k2']*100:.0f}%.",ha='left',va='center',fontsize=T.tick_pt+.5,color=T.text)
ax.text(1.8,67.6,"Pro Bowlers, Grim Keeper, Skiing and Anton's are under 1%.",ha='left',va='center',fontsize=T.tick_pt+.5,color=T.muted)
page.save(OUT+'fig21_win_out_and_in_live_wk12')
print({sh[t]:(round(P[t],3),round(wp[t],2),LAD[t]['sure']) for t in cards})
