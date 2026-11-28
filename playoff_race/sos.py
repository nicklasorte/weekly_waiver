import sys, glob, json, numpy as np
sd=glob.glob('/root/.claude/skills/synced/*/dataviz-resources/scripts')[0]; sys.path.insert(0,sd)
from matplotlib.patches import Rectangle
from onepager import OnePager
sch=json.load(open('sched.json'))['2026']
nm={1:"Chancellor's Chumps",2:"Fearsome Creatures",3:"Anton's Haircut",4:"nondescript humans",5:"Grim Keeper",6:"Mahomes Cookin",7:"Always Call Tails",8:"Rather be skiing",9:"Pro Bowlers",10:"Unpaid Interns",11:"Hounds of Higgins",12:"Zorpwave"}
sh={1:"Chumps",2:"Fearsome",3:"Anton's",4:"nondescript",5:"Grim Keeper",6:"Mahomes",7:"Call Tails",8:"Skiing",9:"Pro Bowlers",10:"Interns",11:"Hounds",12:"Zorpwave"}
WK=range(1,12); sc={t:{} for t in nm}; opp={t:{} for t in nm}
for w,h,hp,a,ap,_ in sch:
    if w<=11: sc[h][w]=hp; sc[a][w]=ap; opp[h][w]=a; opp[a][w]=h
ppg={t:np.mean(list(sc[t].values())) for t in nm}
W={t:sum(sc[t][w]>sc[opp[t][w]][w] for w in WK) for t in nm}
pa={t:np.mean([sc[opp[t][w]][w] for w in WK]) for t in nm}                     # what opponents scored vs them
q={t:np.mean([np.mean([sc[o][x] for x in WK if x!=w]) for w in WK for o in [opp[t][w]]]) for t in nm}  # opponents' avg in other weeks
ap={t:sum(sum(sc[t][w]>sc[o][w] for o in nm if o!=t)/11 for w in WK) for t in nm}  # all-play expected wins
lg=np.mean(list(ppg.values()))
others=[t for t in nm if t!=7]
ordr=sorted(nm,key=lambda t:-pa[t])
hard=max(others,key=lambda t:pa[t]); soft=min(others,key=lambda t:pa[t])
dw={t:W[t]-ap[t] for t in nm}
p=OnePager(headline=f"{sh[hard]} have faced {pa[hard]:.0f} points a week, the toughest schedule; Always Call Tails faced {pa[7]:.0f}, the softest",
 subhead="Points opponents scored against each team per game (dark dot) and those opponents' average in their other games (open circle), Weeks 1 to 11. Sorted hardest to softest. Fearsome has the softest schedule of the other 11 teams",
 source=f"Source: ESPN league 1693524206, Weeks 1 to 11. League average {lg:.0f} points per game. Expected wins: record if a team had played all 11 others every week. Schedule luck = actual wins minus expected wins.",
 theme="modern",layout="hero",margin_right=0.4,
 alt="Dot chart of 12 teams sorted by points allowed per game, comparing points opponents scored against them with those opponents' usual average, plus record, expected wins and schedule luck.")
ax=p.panel(0,title=None,grid=None); ax.axis('off'); T=p.theme; G='#8A93A3'
ax.set_xlim(0,108); ax.set_ylim(12.4,-1.9)
lo,hi=95,130; X=lambda v:30+(v-lo)/(hi-lo)*40
ax.text(0,-.8,'Team',fontsize=T.label_pt,color=T.muted,va='center')
ax.text(50,-1.55,'Points per game',ha='center',fontsize=T.label_pt,color=T.muted,va='center')
for v in (100,110,120,130):
    ax.plot([X(v)]*2,[-.5,11.5],color='#EEF0F3',lw=1,zorder=0); ax.text(X(v),-.55,str(v),ha='center',fontsize=T.tick_pt,color=T.muted,va='bottom')
ax.plot([X(lg)]*2,[-.5,11.5],color=G,lw=1,ls=(0,(3,2)),zorder=1)
ax.text(X(lg),11.85,f"League avg {lg:.0f}",ha='center',va='center',fontsize=T.tick_pt,color=T.muted)
for lab,x in (('Record',80),('Expected',90),('Luck',101)): ax.text(x,-.8,lab,ha='center',fontsize=T.label_pt,color=T.muted,va='center')
for i,t in enumerate(ordr):
    tails=t==7; c=G if tails else T.accent
    if i%2==0: ax.add_patch(Rectangle((-1,i-.5),110,1,color='#F4F6F9',lw=0,zorder=0))
    ax.text(0,i,nm[t],va='center',fontsize=T.label_pt,color=T.muted if tails else T.text,fontweight='normal' if tails else 'bold')
    ax.plot([X(q[t]),X(pa[t])],[i,i],color=c,lw=1.6,alpha=.6,zorder=2)
    ax.plot([X(q[t])],[i],'o',ms=8,mfc='white',mec=c,mew=1.6,zorder=3)
    ax.plot([X(pa[t])],[i],'o',ms=8,color=c,zorder=4)
    ax.text(X(pa[t])+(1.3 if pa[t]>=q[t] else -1.3),i,f"{pa[t]:.0f}",ha='left' if pa[t]>=q[t] else 'right',va='center',fontsize=T.tick_pt+.5,color=T.text,fontweight='bold')
    ax.text(80,i,f"{W[t]}-{11-W[t]}",ha='center',va='center',fontsize=T.label_pt,color=T.text)
    ax.text(90,i,f"{ap[t]:.1f}",ha='center',va='center',fontsize=T.label_pt,color=T.muted)
    d=dw[t]; ax.text(101,i,f"{d:+.1f}".replace('-','−'),ha='center',va='center',fontsize=T.label_pt,color=T.accent if (d>=1 and not tails) else ('#4B5262' if d<=-1 else T.muted),fontweight='bold' if abs(d)>=1 else 'normal')
p.save(__import__('os').path.join(__import__('os').environ.get('WW_PR_OUT', __import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)), 'out')), 't6_strength_of_schedule'))
for t in ordr: print(sh[t],round(pa[t],1),round(q[t],1),W[t],round(ap[t],1),round(dw[t],1))
