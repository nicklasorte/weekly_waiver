import sys, glob, json, pickle, numpy as np
sd=glob.glob('/root/.claude/skills/synced/*/dataviz-resources/scripts')[0]; sys.path.insert(0,sd)
from matplotlib.patches import Rectangle
from onepager import OnePager
sch=json.load(open('sched.json'))['2026']; U=pickle.load(open('U.pkl','rb'))
sh={1:"Chumps",2:"Fearsome",3:"Anton's",4:"nondescript",5:"Grim Keeper",6:"Mahomes",7:"Call Tails",8:"Skiing",9:"Pro Bowlers",10:"Interns",11:"Hounds",12:"Zorpwave"}
sc={t:{} for t in sh}; opp={t:{} for t in sh}
for w,h,hp,a,ap,_ in sch:
    opp[h][w]=a; opp[a][w]=h
    if w<=11: sc[h][w]=hp; sc[a][w]=ap
M=6; WK=range(1,12)
oavg={w:np.mean([sc[opp[M][w]][x] for x in WK if x!=w]) for w in WK}
allp={w:sum(sc[M][w]>sc[t][w] for t in sh if t!=M) for w in WK}
l3={t:np.mean([sc[t][w] for w in (9,10,11)]) for t in sh}; rk=sorted(sh,key=lambda t:-l3[t]).index(M)+1
ap3=sum(allp[w] for w in (9,10,11)); W3=sum(sc[M][w]>sc[opp[M][w]][w] for w in (9,10,11))
p=OnePager(headline=f"Mahomes is the hottest scorer in the league, {l3[M]:.0f} a week over three weeks, and still went {W3}-{3-W3}",
 subhead=f"Mahomes Cookin's score (blue) and its opponent's (gray) each week; tick marks show what that opponent usually scores. Over Weeks 9 to 11, Mahomes outscored {ap3} of 33 possible opponents",
 source="Source: ESPN league 1693524206, Weeks 1 to 11. Opponent's usual score = its average in its other 10 games. 'Would have beaten' counts teams Mahomes outscored that week. Playoff odds from 400,000 simulations of Weeks 12 and 13.",
 theme="modern",layout="hero-right2",margin_right=0.4,
 alt=f"Paired bar chart of Mahomes Cookin's weekly scores against opponents, Weeks 1 to 11, with side panels on teams outscored in Weeks 9 to 11 and the path to the playoffs.")
T=p.theme; A=T.accent; G='#B8BFCC'
ax=p.panel(0,title="Week by week: Mahomes (blue) vs. opponent (gray)",grid='y')
ax.axvspan(8.5,11.5,color='#EEF3FD',zorder=0,lw=0)
ax.text(8.6,262,'Hottest 3 weeks in the league',ha='left',va='top',fontsize=T.label_pt,color=A,fontweight='bold')
for w in WK:
    o=opp[M][w]; win=sc[M][w]>sc[o][w]
    ax.bar(w-.2,sc[M][w],.38,color=A,zorder=2); ax.bar(w+.2,sc[o][w],.38,color=G,zorder=2)
    ax.plot([w+.02,w+.38],[oavg[w]]*2,color='#2B3140',lw=2,zorder=3)
ax.text(10-.2,sc[M][10]+4,f"{sc[M][10]:.0f}",ha='center',va='bottom',fontsize=T.label_pt,color=A,fontweight='bold')
ax.annotate(f"Hounds: {sc[11][11]:.0f},\n{sc[11][11]-oavg[11]:.0f} over usual",xy=(11.2,sc[11][11]+2),xytext=(11.5,185),ha='right',fontsize=T.tick_pt,color=T.text,arrowprops=dict(arrowstyle='-',color='#8A93A3',lw=.8))
ax.annotate(f"nondescript: {sc[4][9]:.0f},\n{sc[4][9]-oavg[9]:.0f} over usual",xy=(9.2,sc[4][9]+2),xytext=(8.3,175),ha='center',fontsize=T.tick_pt,color=T.text,arrowprops=dict(arrowstyle='-',color='#8A93A3',lw=.8))
ax.set_xlim(.4,11.6); ax.set_ylim(0,270); ax.set_xticks(list(WK)); ax.set_xticklabels([f"Wk {w}\n{'W' if sc[M][w]>sc[opp[M][w]][w] else 'L'}" for w in WK])
ax.tick_params(axis='x',pad=4)
ax.spines[['top','right']].set_visible(False)
# right 1
a1=p.panel(1,title="Teams Mahomes outscored, of 11",grid=None); a1.axis('off'); a1.set_xlim(0,100); a1.set_ylim(3.3,-.6)
for i,w in enumerate((9,10,11)):
    v=allp[w]; win=sc[M][w]>sc[opp[M][w]][w]
    a1.text(0,i,f"Wk {w}",va='center',fontsize=T.label_pt,color=T.text)
    a1.add_patch(Rectangle((16,i-.28),55,.56,color='#EEF0F3',lw=0)); a1.add_patch(Rectangle((16,i-.28),55*v/11,.56,color=A,lw=0))
    a1.text(74,i,f"{v}  {'W' if win else 'L'} vs {sh[opp[M][w]]}",va='center',fontsize=T.label_pt,color=T.text,fontweight='bold')
a1.text(0,3.0,f"Scoring worth about {ap3/33*3:.1f} wins; it got {W3}",fontsize=T.tick_pt+.5,color=T.muted,va='center')
# right 2
S=U['sc'][M]; a2=p.panel(2,title="What's left: two must-win games",grid=None); a2.axis('off'); a2.set_xlim(0,100); a2.set_ylim(4.2,-.5)
a2.text(0,0,f"Playoff odds now",fontsize=T.label_pt,color=T.muted,va='center'); a2.text(100,0,f"{U['p_in'][M]*100:.0f}%",ha='right',fontsize=T.label_pt+3,color=T.text,fontweight='bold',va='center')
a2.add_patch(Rectangle((0,.62),100,1.05,color=A,lw=0))
a2.text(3,1.15,"Win both",fontsize=T.label_pt,color='white',va='center',fontweight='bold'); a2.text(97,1.15,f"{S['k2']*100:.0f}% in",ha='right',fontsize=T.label_pt+1,color='white',va='center',fontweight='bold')
a2.text(3,2.15,"Win one",fontsize=T.label_pt,color=T.text,va='center'); a2.text(97,2.15,f"{S['k1']*100:.0f}% in",ha='right',fontsize=T.label_pt,color=T.text,va='center')
a2.text(0,3.2,f"Wk 12 vs {sh[opp[M][12]]}  |  Wk 13 vs {sh[opp[M][13]]}",fontsize=T.label_pt,color=T.text,va='center')
a2.text(0,3.85,"Also needs Interns or nondescript to slip",fontsize=T.tick_pt+.5,color=T.muted,va='center')
p.save(__import__('os').path.join(__import__('os').environ.get('WW_PR_OUT', __import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)), 'out')), 't7_mahomes_hot_but_losing'))
print(rk, ap3, W3)
