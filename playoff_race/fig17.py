import sys, glob, pickle
sd=glob.glob('/root/.claude/skills/synced/*/dataviz-resources/scripts')[0]; sys.path.insert(0,sd)
from onepager import OnePager
D=pickle.load(open('D.pkl','rb')); H=D['hist']; PJ=pickle.load(open('proj.pkl','rb')); import numpy as np
nm={1:"Chancellor's Chumps",2:"Fearsome Creatures",3:"Anton's Haircut",4:"nondescript humans",5:"Grim Keeper",6:"Mahomes Cookin",7:"Always Call Tails",8:"Rather be skiing",9:"Pro Bowlers",10:"Unpaid Interns",11:"Hounds of Higgins",12:"Zorpwave"}
cur={t:H[10][t] for t in nm}
live=[t for t in nm if 0.05<cur[t]<0.95]
p=OnePager(headline=f"Playoff odds swung all season, and {len(live)} teams still hold a real shot at the last three spots",
 subhead="Modeled chance of making the top 4. Solid lines: Weeks 1 to 10. Dashed lines: expected odds. Outlined bands: the middle 80% of outcomes through Week 12",
 source="Source: ESPN league 1693524206 through Week 10. Each week's odds use only games played through that week plus the schedule still to come. Projection: 1,200 simulated finishes of Weeks 11 to 13, team strength held at Week 10. Modeled odds, not ESPN's.",
 theme="modern",layout="hero",margin_right=1.5,
 alt="Line chart with projection of weekly playoff odds for all 12 teams, Weeks 1 to 10. Always Call Tails rises to a clinch; Fearsome, Hounds, nondescript, Mahomes, Interns and Chumps remain between 19 and 72 percent, with projected bands widening to 0 or 100 percent by Week 13; four teams sit near zero.")
ax=p.panel(0,title=None,grid=None); T=p.theme
cols={2:'#C2410C',11:'#047857',4:'#B0357D',6:'#8A6A00',10:'#0E7490',1:'#6D4AA8'}
wk=list(range(1,11))
for t in nm:
    y=[H[w][t]*100 for w in wk]
    if t==7: c,lw,z=T.accent,3.4,5
    elif t in cols: c,lw,z=cols[t],2.2,4
    else: c,lw,z='#8A93A3',1.4,2
    ax.plot(wk,y,color=c,lw=lw,zorder=z,solid_capstyle='round')
    ax.plot([10],[y[-1]],'o',color=c,ms=5,zorder=z); ax.plot([10,13],[y[-1]]*2,color=c,lw=0,zorder=z) if False else None

for t in live:
    c=cols[t]; xs=[10,11,12]
    lo=[cur[t]*100]+[np.percentile(PJ[w][:,t],10)*100 for w in (11,12)]
    hi=[cur[t]*100]+[np.percentile(PJ[w][:,t],90)*100 for w in (11,12)]
    ax.fill_between(xs,lo,hi,color=c,alpha=.06,lw=0,zorder=1)
    ax.plot(xs,lo,color=c,lw=1,alpha=.75,zorder=2); ax.plot(xs,hi,color=c,lw=1,alpha=.75,zorder=2)
    ax.plot([10,13],[cur[t]*100]*2,color=c,lw=2,ls=(0,(4,3)),zorder=3)
ax.text(12.5,-1,'',fontsize=1)
ax.text(10.15,103.5,'Projected\nWeek 13: in or out',ha='left',va='bottom',fontsize=T.label_pt,color=T.muted,linespacing=1.15)
for t in nm:
    if t not in live and t!=7: ax.plot([10,13],[cur[t]*100]*2,color='#8A93A3',lw=1.4,ls=(0,(4,3)),zorder=2)
ax.plot([10,13],[100,100],color=T.accent,lw=3.4,ls=(0,(4,3)),zorder=5)
ax.axvline(10,color='#8A93A3',lw=1,zorder=0)
ax.text(9.9,103,'Played',ha='right',va='bottom',fontsize=T.label_pt,color=T.muted)
ax.text(13.4,104,'Odds after Week 10',ha='left',va='bottom',fontsize=T.label_pt,color=T.muted)
ax.text(10.1,103,'Projected' if False else '',ha='left',va='bottom',fontsize=T.label_pt,color=T.muted)
ax.axhline(50,color='#E3E7EE',lw=1,zorder=0)
ax.set_xlim(1,16.6); ax.set_ylim(-3,112)
ax.set_xticks(range(1,14)); ax.set_xlabel('Week',color=T.muted,fontsize=T.label_pt)
ax.set_yticks([0,25,50,75,100]); ax.set_yticklabels([f"{v}%" for v in [0,25,50,75,100]])
ax.spines[['top','right']].set_visible(False)
# direct labels with spreading
items=sorted(nm,key=lambda t:-cur[t]); pos={}; gap=4.8; prev=None
for t in reversed(items):
    y=cur[t]*100; y=max(y,3.5)
    if prev is not None and y<prev+gap: y=prev+gap
    pos[t]=y; prev=y
for t in items:
    c=T.accent if t==7 else cols.get(t,'#6B7384')
    lab=f"{nm[t]}  {'clinched' if cur[t]>=.999 else ('<1%' if cur[t]<.005 else f'{cur[t]*100:.0f}%')}"
    ax.plot([13.08,13.35],[cur[t]*100,pos[t]],color=c,lw=.8,zorder=1)
    ax.text(13.4,pos[t],lab,va='center',ha='left',fontsize=T.label_pt,color=T.text,fontweight='bold' if (t in cols or t==7) else 'normal')
p.save(__import__('os').path.join(__import__('os').environ.get('WW_PR_OUT', __import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)), 'out')), 'fig17_playoff_odds_by_week'))
