import sys, glob, json, re
sd=glob.glob('/root/.claude/skills/synced/*/dataviz-resources/scripts')[0]; sys.path.insert(0,sd)
import numpy as np, pandas as pd
from onepager import OnePager
import os; OUT=os.environ.get('WW_PR_OUT', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'out')) + '/'
rec=pd.read_csv('ncfom_weekly_records_2023_2026.csv'); rec['season']=rec.season.astype(str)
pr=pd.read_csv('playoff_prob.csv'); pr['season']=pr.season.astype(str)
g=pd.read_csv('race_summary.csv'); g['season']=g.season.astype(str)
sch=json.load(open('sched.json'))
names={'2026':{1:"Chumps",2:"Fearsome Creatures",3:"Anton's Haircut",4:"nondescript humans",5:"Grim Keeper",6:"Mahomes Cookin",7:"Always Call Tails",8:"Rather be skiing",9:"Pro Bowlers",10:"Unpaid Interns",11:"Hounds of Higgins",12:"Zorpwave"}}
SEAS=['2023','2024','2025','2026']; REG={'2023':14,'2024':14,'2025':14,'2026':13}; LAST={'2023':14,'2024':14,'2025':14,'2026':10}
# last-team-in: final 4th seed (2026: 4th seed after Wk 10)
bub={s:int(rec[(rec.season==s)&(rec.week==LAST[s])&(rec.seed==4)].team_id.iloc[0]) for s in SEAS}
print('bubble',bub)
alt_base="Four small charts, one per season, 2023 to 2026. "
def four(page,fn,ylab=None):
    for i,s in enumerate(SEAS):
        ax=page.panel(i,title=s+(' (through Week 10)' if s=='2026' else ''),grid='y'); fn(ax,s)
        ax.set_xlim(0.5,14.5); ax.set_xticks([1,4,7,10,13])
# ---- 2 bump
def bump(ax,s):
    d=rec[rec.season==s]; ax.set_ylim(12.6,0.4); ax.set_yticks([1,4,8,12])
    ax.axhline(4.5,color='#8a93a3',lw=1,ls=(0,(4,3)),zorder=1)
    for t,q in d.groupby('team_id'):
        if t==bub[s]: continue
        ax.plot(q.week,q.seed,color=page.theme.context,lw=1.1,alpha=.8,zorder=2)
    q=d[d.team_id==bub[s]]; ax.plot(q.week,q.seed,color=page.theme.accent,lw=2.6,zorder=3)
    ax.text(14.4,4.7,'cutoff',fontsize=page.theme.tick_pt,color=page.theme.muted,va='top',ha='right')
sw={s:int(rec[(rec.season==s)].groupby(['week','team_id']).seed.first().unstack().diff().abs().sum().sum()) for s in SEAS}
print('seed moves',sw)
page=OnePager(headline="Through Week 10, 2026 has had the most seed changes and cutoff crossings since 2023",
  subhead="Seed by week for all 12 teams. Blue is the team at the 4th seed at the end of the period. 2026 had 18 moves across the cutoff in 10 weeks, vs. 8 to 16 in earlier seasons",
  source="Source: ESPN league 1693524206 matchups. Seeds by wins, then points. 2026 through Week 10.",
  theme="modern",layout="grid2x2",alt=alt_base+"Seed by week for all 12 teams with the final 4th-seed team highlighted. 2026 lines cross more than earlier seasons.")
four(page,bump); page.save(OUT+'fig2_bump_seeds')
# ---- 3 odds ribbons
def odds(ax,s):
    d=pr[pr.season==s]; ax.set_ylim(-.03,1.03); ax.set_yticks([0,.5,1]); ax.set_yticklabels(['0%','50%','100%'])
    for t,q in d.groupby('team'):
        if t==bub[s]: continue
        ax.plot(q.week,q.p_playoff,color=page.theme.context,lw=1.1,alpha=.8)
    q=d[d.team==bub[s]]; ax.plot(q.week,q.p_playoff,color=page.theme.accent,lw=2.6,zorder=3)
page=OnePager(headline="In 2026, six teams still sit between 10% and 90% with three games left",
  subhead="Modeled chance of a top-4 finish by week, all 12 teams. Blue is the team at the 4th seed at the end of the period",
  source="Source: ESPN league 1693524206 matchups; Monte Carlo of remaining schedule, 4,000 runs per week. Modeled odds, not ESPN's.",
  theme="modern",layout="grid2x2",alt=alt_base+"Modeled playoff odds by week. In 2023 to 2025 the lines split toward 0% and 100% by Week 11. In 2026 more lines stay in the middle.")
four(page,odds); page.save(OUT+'fig3_odds_ribbons')
# ---- 4 cutoff gap
def gap(ax,s):
    d=rec[rec.season==s]
    w4=d[d.seed==4].set_index('week').wins
    ax.set_ylim(-8.5,6.5); ax.set_yticks([-8,-4,0,4]); ax.axhline(0,color='#8a93a3',lw=1)
    d=d.assign(gap=d.wins-d.week.map(w4))
    o=d[d.team_id!=bub[s]]; ax.scatter(o.week,o.gap,s=14,color=page.theme.context,zorder=2)
    b=d[d.team_id==bub[s]]; ax.plot(b.week,b.gap,color=page.theme.accent,lw=2.2,marker='o',ms=4,zorder=3)
page=OnePager(headline="With 3 games left, 9 of 12 teams are within two wins of the 4th seed",
  subhead="Wins ahead of (+) or behind (−) the 4th seed, by week. Each dot is a team. Same count at 3 games left in 2025; 8 in 2024 and 6 in 2023",
  source="Source: ESPN league 1693524206 matchups. 2026 through Week 10.",
  theme="modern",layout="grid2x2",alt=alt_base+"Each team's wins relative to the 4th seed by week. The cluster near zero is wider and lasts longer in 2026.")
four(page,gap); page.save(OUT+'fig4_cutoff_gap')
short={2:'Fearsome',4:'nondescript',11:'Hounds',3:"Anton's",8:'Skiing',7:'Nick (7)',6:'Mahomes',9:'Pro Bowlers',10:'Interns',12:'Zorpwave',5:'Grim Keeper',1:'Chumps'}
short[7]='Always Call Tails'
# ---- 5 schedule heat grid (2026 contenders)
r=rec[(rec.season=='2026')&(rec.week==10)].set_index('team_id'); ppg=(r.pf/10)
live=[2,11,4,6,10,1]
fut=[m for m in sch['2026'] if m[0]>10]
opp={t:{} for t in live}
for w,h,_,a,_,_ in fut:
    if h in opp: opp[h][w]=a
    if a in opp: opp[a][w]=h
avg={t:np.mean([ppg[o] for o in opp[t].values()]) for t in live}
order=sorted(live,key=lambda t:avg[t])
print({names['2026'][t]:round(avg[t],1) for t in order})
page=OnePager(headline=f"{names['2026'][order[0]]} has the softest finish; {names['2026'][order[-1]]} the hardest",
  subhead="Remaining opponents for the six live teams, shaded by the opponent's points per game through Week 10. Darker is harder",
  source="Source: ESPN league 1693524206 matchups. Points per game for Weeks 1 to 10; the schedule for Weeks 11 to 13.",
  theme="modern",layout="hero",margin_right=0.9,
  alt="Grid of the three remaining opponents for each of six live teams, shaded by opponent scoring. Teams are sorted from easiest to hardest remaining schedule.")
ax=page.panel(0,title="Remaining opponents, Weeks 11 to 13",grid=None); cm=page.theme.cmap()
lo,hi=ppg.min(),ppg.max()
ax.set_xlim(-2.9,4.5); ax.set_ylim(len(order)-.5,-.9); ax.axis('off')
for j,w in enumerate([11,12,13]): ax.text(j+.5,-.7,f'Week {w}',ha='center',va='center',fontsize=page.theme.label_pt,color=page.theme.muted)
ax.text(4.35,-.7,'Avg opp. PPG',ha='right',va='center',fontsize=page.theme.label_pt,color=page.theme.muted)
for i,t in enumerate(order):
    rr=r.loc[t]; ax.text(-.05,i,f"{names['2026'][t]}  ({rr.wins}-{rr.losses})",ha='right',va='center',fontsize=page.theme.label_pt,color=page.theme.text)
    for j,w in enumerate([11,12,13]):
        o=opp[t][w]; v=(ppg[o]-lo)/(hi-lo); col=cm(.05+.45*v)
        ax.add_patch(__import__('matplotlib.patches',fromlist=['x']).Rectangle((j+.02,i-.45),.96,.9,color=col,lw=0))
        tc=page.theme.text
        ax.text(j+.5,i-.08,short.get(o,names['2026'][o]),ha='center',va='center',fontsize=page.theme.tick_pt,color=tc)
        ax.text(j+.5,i+.22,f"{ppg[o]:.0f} ppg",ha='center',va='center',fontsize=page.theme.tick_pt,color=tc)
    ax.text(4.35,i,f"{avg[t]:.1f}",ha='right',va='center',fontsize=page.theme.label_pt,color=page.theme.accent if i in (0,len(order)-1) else page.theme.text,fontweight='bold')
page.save(OUT+'fig5_schedule_heat')
# ---- 6 tiebreak scatter
page=OnePager(headline="Points scored will decide the 4th seed among the three 6-4 teams",
  subhead="Wins and total points through Week 10. Ties in wins are broken by points. Blue is the team now holding the 4th seed",
  source="Source: ESPN league 1693524206 matchups, Weeks 1 to 10.",
  theme="modern",layout="hero",margin_right=0.5,
  alt="Scatter of wins against total points for all 12 teams through Week 10. The three 6-4 teams are separated by points, and the 4th seed is highlighted.")
ax=page.panel(0,title="Wins vs. total points, 2026 through Week 10",grid='y')
for t,rr in r.iterrows():
    hl=t==bub['2026']
    ax.scatter(rr.pf,rr.wins+(.0),s=70 if hl else 40,color=page.theme.accent if hl else page.theme.context,zorder=3)
ax.set_ylim(2.4,9.8); ax.set_yticks(range(3,10)); ax.set_xlabel('Total points, Weeks 1 to 10',fontsize=page.theme.tick_pt); ax.set_ylabel('Wins',fontsize=page.theme.tick_pt)
ax.axhline(5.5,color='#8a93a3',lw=1,ls=(0,(4,3)))
pts=sorted(r.pf); ax.set_xlim(min(pts)-260,max(pts)+240)
# direct labels: leftmost team in a row labels left; others go right with leader lines
for wv,grp in r.groupby('wins'):
    grp=grp.sort_values('pf')
    for k,(t,rr) in enumerate(grp.iterrows()):
        lab=f"{names['2026'][t]} {rr.pf:,.0f}"
        if len(grp)==1:
            ax.text(rr.pf+18,rr.wins,lab,fontsize=page.theme.tick_pt,color=page.theme.text,va='center'); continue
        if k==0:
            ax.text(rr.pf-18,rr.wins,lab,fontsize=page.theme.tick_pt,color=page.theme.text,va='center',ha='right'); continue
        dy=.3 if k%2==1 else -.3
        ax.plot([rr.pf,rr.pf+25],[rr.wins,rr.wins+dy],color=page.theme.muted,lw=.8,zorder=1)
        ax.text(rr.pf+30,rr.wins+dy,lab,fontsize=page.theme.tick_pt,color=page.theme.text,va='center')
print(r.sort_values(['wins','pf'],ascending=False)[['wins','pf']].assign(n=lambda d:[names['2026'][i] for i in d.index]))
page.save(OUT+'fig6_tiebreak_scatter')
