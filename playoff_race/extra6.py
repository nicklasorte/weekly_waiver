import sys, glob, json, numpy as np
sd=glob.glob('/root/.claude/skills/synced/*/dataviz-resources/scripts')[0]; sys.path.insert(0,sd)
from matplotlib.patches import Rectangle
from onepager import OnePager
S=json.load(open('sched.json')); B=json.load(open('bench.json')); import os; OUT=os.environ.get('WW_PR_OUT', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'out')) + '/'
nm={1:"Chancellor's Chumps",2:"Fearsome Creatures",3:"Anton's Haircut",4:"nondescript humans",5:"Grim Keeper",6:"Mahomes Cookin",7:"Always Call Tails",8:"Rather be skiing",9:"Pro Bowlers",10:"Unpaid Interns",11:"Hounds of Higgins",12:"Zorpwave"}
sh={1:"Chumps",2:"Fearsome",3:"Anton's",4:"nondescript",5:"Grim Keeper",6:"Mahomes",7:"Call Tails",8:"Skiing",9:"Pro Bowlers",10:"Interns",11:"Hounds",12:"Zorpwave"}
G='#8A93A3'; DK='#4B5262'; SRC="Source: ESPN league 1693524206, 2026 Weeks 1 to 11. "
rows=[r for r in S['2026'] if r[0]<=11]; sc={}; opp={}
for w,h,hp,a,ap,_ in rows: sc.setdefault(w,{})[h]=hp; sc[w][a]=ap; opp[(h,w)]=(a,ap,hp); opp[(a,w)]=(h,hp,ap)
W={t:sum(opp[(t,w)][2]>opp[(t,w)][1] for w in sc) for t in nm}; rec=lambda t:f"{W[t]}-{11-W[t]}"
apc={t:np.mean([sum(sc[w][t]>sc[w][o] for o in sc[w] if o!=t)/11 for w in sc]) for t in nm}
def mk(head,sub,src,alt,layout="hero"):
    p=OnePager(headline=head,subhead=sub,source=src,theme="modern",layout=layout,margin_right=0.4,alt=alt); return p,p.theme
def stripe(ax,i,w=110):
    if i%2==0: ax.add_patch(Rectangle((-1,i-.5),w,1,color='#F4F6F9',lw=0,zorder=0))
def lab(ax,i,t,T,x=0):
    ax.text(x,i,nm[t],va='center',fontsize=T.label_pt,color=T.muted if t==7 else T.text,fontweight='normal' if t==7 else 'bold')

# ===== c1 close games
cl={t:[[],[]] for t in nm}
for w,h,hp,a,ap,_ in rows:
    if abs(hp-ap)<=10:
        win_h=hp>ap; cl[h][0 if win_h else 1].append((w,abs(hp-ap),a)); cl[a][1 if win_h else 0].append((w,abs(hp-ap),h))
ncl=sum(1 for r in rows if abs(r[2]-r[4])<=10)
ordr=sorted(nm,key=lambda t:(-(len(cl[t][0])-len(cl[t][1])),-len(cl[t][0])))
perf=[t for t in nm if t!=7 and len(cl[t][1])==0 and len(cl[t][0])>=2]; bad=[t for t in nm if t!=7 and len(cl[t][0])==0 and len(cl[t][1])>=2]
p,T=mk(f"{' and '.join(sh[t] for t in perf)} are 2-0 in close games; {' and '.join(sh[t] for t in bad)} are 0-2",
 f"Record in games decided by 10 points or fewer ({ncl} of 66 games so far). Each square is one close game; the number is the margin",
 SRC+"Close game: final margin of 10 points or fewer.",
 "Table of each team's wins and losses in close games, with each game shown as a square labeled with its margin.")
ax=p.panel(0,title=None,grid=None); ax.axis('off'); ax.set_xlim(0,108); ax.set_ylim(12.3,-1.2)
ax.text(0,-.7,'Team (season record)',fontsize=T.label_pt,color=T.muted,va='center')
ax.text(47,-.7,'Close losses',ha='right',fontsize=T.label_pt,color=T.muted,va='center'); ax.text(53,-.7,'Close wins',fontsize=T.label_pt,color=T.muted,va='center')
ax.text(98,-.7,'Close record',ha='center',fontsize=T.label_pt,color=T.muted,va='center')
for i,t in enumerate(ordr):
    stripe(ax,i); lab(ax,i,t,T); ax.text(29,i,rec(t),ha='right',va='center',fontsize=T.tick_pt+.5,color=T.muted)
    for k,(w,m,o) in enumerate(sorted(cl[t][1])):
        x=47-k*7.2; ax.add_patch(Rectangle((x-6.6,i-.38),6.4,.76,color='#C9CED8',lw=0)); ax.text(x-3.4,i,f"{m:.1f}",ha='center',va='center',fontsize=T.tick_pt,color=T.text)
    for k,(w,m,o) in enumerate(sorted(cl[t][0])):
        x=53+k*7.2; c=G if t==7 else T.accent; ax.add_patch(Rectangle((x,i-.38),6.4,.76,color=c,lw=0)); ax.text(x+3.2,i,f"{m:.1f}",ha='center',va='center',fontsize=T.tick_pt,color='white',fontweight='bold')
    ax.plot([50,50],[i-.45,i+.45],color=G,lw=1)
    n=len(cl[t][0])+len(cl[t][1]); ax.text(98,i,f"{len(cl[t][0])}-{len(cl[t][1])}" if n else '—',ha='center',va='center',fontsize=T.label_pt,color=T.text,fontweight='bold')
p.save(OUT+'u1_close_games')

# ===== c2 rivalry grid
O=B['owners']; teams=[7,11,2,4,10,6]; own={7:'LaSorte',11:'Fenton',2:'Vermillion',4:'Cammack',10:'Baker',6:'Matthes'}
R={(a,b):[0,0] for a in teams for b in teams}
for y in ['2023','2024','2025','2026']:
    gl=[r[:5] for r in S[y] if r[2]+r[4]>0]+B['po'].get(y,[])
    inv={v:k for k,v in own.items()}
    for w,h,hp,a,ap in gl:
        oh,oa=O[y][str(h)],O[y][str(a)]
        if oh in inv and oa in inv:
            A,Bb=inv[oh],inv[oa]; R[(A,Bb)][0 if hp>ap else 1]+=1; R[(Bb,A)][0 if ap>hp else 1]+=1
tot={t:[sum(R[(t,o)][0] for o in teams),sum(R[(t,o)][1] for o in teams)] for t in teams}
oth=[t for t in teams if t!=7]
bestt=max([t for t in oth if t!=10],key=lambda t:tot[t][0]/sum(tot[t])); worst=min(oth,key=lambda t:tot[t][0]/sum(tot[t]))
p,T=mk(f"Against this year's contenders since 2023, {sh[worst]} is {tot[worst][0]}-{tot[worst][1]}, the worst; {sh[bestt]} is {tot[bestt][0]}-{tot[bestt][1]}, the best of the long-time managers",
 "Head-to-head record of each row team against each column team, 2023 to 2026, regular season and playoffs. Blue: row team leads; gray: row team trails",
 "Source: ESPN league 1693524206, 2023 to 2026 through Week 11. Matched by manager, so each team's record includes its earlier names. Unpaid Interns' manager joined in 2025.",
 "Six-by-six grid of head-to-head records among the six likeliest playoff teams from 2023 to 2026.")
ax=p.panel(0,title=None,grid=None); ax.axis('off'); ax.set_xlim(0,108); ax.set_ylim(6.4,-1.4)
cx=[32+k*10.5 for k in range(6)]
for x,t in zip(cx,teams): ax.text(x,-.8,sh[t],ha='center',va='center',fontsize=T.label_pt,color=T.muted,fontweight='normal' if t==7 else 'bold')
ax.text(0,-.8,'Row team vs.',fontsize=T.label_pt,color=T.muted,va='center'); ax.text(100,-.8,'vs. all five',ha='center',fontsize=T.label_pt,color=T.muted,va='center')
for i,t in enumerate(teams):
    lab(ax,i,t,T)
    for x,o in zip(cx,teams):
        if o==t: ax.add_patch(Rectangle((x-5,i-.42),10,.84,color='#F4F6F9',lw=0)); continue
        w_,l_=R[(t,o)]; d=w_-l_
        fc=('#9DB5EE' if d==1 else (T.accent if d>=2 else '#E6E9EF')) if d>0 else ('#C9CED8' if d==-1 else (DK if d<=-2 else '#EEF0F3'))
        if 7 in (t,o): fc={T.accent:'#8A93A3','#9DB5EE':'#C3C8D1',DK:'#8A93A3','#C9CED8':'#DADDE3'}.get(fc,fc)
        dark=fc in (T.accent,DK,'#8A93A3')
        ax.add_patch(Rectangle((x-5,i-.42),10,.84,color=fc,lw=0)); ax.text(x,i,f"{w_}-{l_}",ha='center',va='center',fontsize=T.label_pt,color='white' if dark else T.text,fontweight='bold')
    ax.text(100,i,f"{tot[t][0]}-{tot[t][1]}",ha='center',va='center',fontsize=T.label_pt,color=T.text,fontweight='bold')
ax.text(0,6.05,"Always Call Tails' row and column are gray. Darker cells: a lead of 2 or more games.",fontsize=T.tick_pt+.5,color=T.muted,va='center')
p.save(OUT+'u2_rivalry_grid')

# ===== c3 champions profile
def prof(y,t,wk=11):
    rr=[r for r in S[y] if r[0]<=wk]; s={}
    for w,h,hp,a,ap,_ in rr: s.setdefault(w,{})[h]=hp; s[w][a]=ap
    lg=np.mean([v for w in s for v in s[w].values()])
    return np.mean([s[w][t] for w in s])-lg, np.mean([sum(s[w][t]>s[w][o] for o in s[w] if o!=t)/11 for w in s])
items=[]
cn={'2023':'Cheeseburger Demise','2024':"Anton's Haircut",'2025':'nondescript humans'}; tn={'2023':"Anton's Haircut",'2024':"Cotard's Cadavers",'2025':'Mahomes Cookin'}
for y in ['2023','2024','2025']:
    items.append((f"{y} champion: {cn[y]}",)+prof(y,B['champ'][y])+('champ',))
for y in ['2023','2024','2025']:
    items.append((f"{y} #1 seed: {tn[y]}",)+prof(y,B['top1'][y])+('top1',))
for t in [7,2,11,6,4,10]: items.append((f"2026: {nm[t]}",)+prof('2026',t)+(('tails' if t==7 else 'now'),))
cr=[v[2] for v in items if v[3]=='champ']; lo_,hi_=min(cr),max(cr)
fit=[sh[t] for t in [2,11,6,4,10] if lo_-.005<=apc[t]<=hi_+.005]
p,T=mk(f"{' and '.join(fit)} match the profile of past champions; the last three #1 seeds all rated higher, and none won the title",
 "All-play win rate through Week 11 (share of weekly matchups a team would win against every other team). Shaded band: range of the 2023 to 2025 champions",
 "Source: ESPN league 1693524206, 2023 to 2026, Weeks 1 to 11 of each season. Champions and #1 seeds from ESPN final standings. Three seasons is a small sample.",
 "Dot chart of all-play win rate through Week 11 for the last three champions, the last three number-one seeds, and six 2026 contenders.")
ax=p.panel(0,title=None,grid=None); ax.axis('off'); n=len(items)
ax.set_xlim(0,108); ax.set_ylim(n+.6,-1.4); X=lambda v:44+(v-.45)/(.35)*56
for v in (.5,.6,.7,.8): ax.plot([X(v)]*2,[-.5,n+.1],color='#EEF0F3',lw=1,zorder=0); ax.text(X(v),-.8,f"{v:.0%}",ha='center',fontsize=T.tick_pt,color=T.muted,va='center')
ax.add_patch(Rectangle((X(lo_),-.5),X(hi_)-X(lo_),n+.6,color='#E3EAFB',lw=0,zorder=0))
ax.text((X(lo_)+X(hi_))/2,n+.35,'Champions',ha='center',fontsize=T.tick_pt+.5,color=T.accent,fontweight='bold',va='center')
yy=0
for k,(name,ppg,a,kind) in enumerate(items):
    if k in (3,6): yy+=.4
    c={'champ':T.accent,'top1':DK,'tails':G,'now':T.accent}[kind]
    ax.text(0,yy,name,va='center',fontsize=T.label_pt,color=T.muted if kind=='tails' else T.text,fontweight='bold' if kind=='now' else 'normal')
    mk_='o' if kind!='top1' else 'D'
    ax.plot([X(a)],[yy],mk_,ms=9,color=c if kind!='now' else 'white',mec=c,mew=2,zorder=3)
    ax.text(X(a)+2,yy,f"{a:.0%}",va='center',fontsize=T.tick_pt+.5,color=T.text)
    yy+=1
ax.set_ylim(yy+.4,-1.4)
p.save(OUT+'u3_contenders_vs_champions')

# ===== c4 boom or bust
scs={t:[sc[w][t] for w in sc] for t in nm}; sdv={t:np.std(scs[t],ddof=1) for t in nm}
ordr=sorted(nm,key=lambda t:-sdv[t]); boom=max([t for t in nm if t!=7],key=lambda t:sdv[t]); steady=min(nm,key=lambda t:sdv[t])
p,T=mk(f"{sh[boom]} is the most boom-or-bust team, from {min(scs[boom]):.0f} to {max(scs[boom]):.0f}; {sh[steady]} is the steadiest",
 "Each dot is one week's score; the bar marks the season average. Sorted by spread (standard deviation, in points)",
 SRC+"High spread helps an underdog in the two-week playoff matchups and hurts a favorite.",
 "Strip chart of weekly scores for 12 teams, sorted by score spread, Mahomes Cookin widest and nondescript humans narrowest.")
ax=p.panel(0,title=None,grid=None); ax.axis('off'); ax.set_xlim(0,108); ax.set_ylim(12.2,-1.2)
X=lambda v:30+(v-40)/(240-40)*62
for v in (50,100,150,200): ax.plot([X(v)]*2,[-.5,11.5],color='#EEF0F3',lw=1,zorder=0); ax.text(X(v),-.8,str(v),ha='center',fontsize=T.tick_pt,color=T.muted,va='center')
ax.text(100,-.8,'Spread',ha='center',fontsize=T.label_pt,color=T.muted,va='center')
for i,t in enumerate(ordr):
    stripe(ax,i); lab(ax,i,t,T); c=G if t==7 else (T.accent if t in (boom,) else '#6F8FD9')
    v=scs[t]; ax.plot([X(min(v)),X(max(v))],[i,i],color='#C9CED8',lw=1.5,zorder=1)
    ax.scatter([X(s) for s in v],[i]*len(v),s=26,color=c,alpha=.85,zorder=2,edgecolor='white',lw=.5)
    ax.plot([X(np.mean(v))]*2,[i-.32,i+.32],color='#1F2430',lw=2.2,zorder=3)
    ax.text(100,i,f"{sdv[t]:.0f}",ha='center',va='center',fontsize=T.label_pt,color=T.text,fontweight='bold')
p.save(OUT+'u4_boom_or_bust')

# ===== c5 bench points
Rb=B['res']; left={t:np.mean([Rb[str(t)][str(w)][1]-Rb[str(t)][str(w)][0] for w in sc]) for t in nm}
flip={t:[w for w in sc if opp[(t,w)][2]<opp[(t,w)][1]<=Rb[str(t)][str(w)][1]] for t in nm}
ordr=sorted(nm,key=lambda t:-left[t]); top=max([t for t in nm if t!=7],key=lambda t:left[t])
p,T=mk(f"{sh[top]} leave {left[top]:.0f} points a week on the bench; Mahomes' best lineup would have beaten Hounds in Week 11",
 "Average points per week a team's best possible lineup would have added, and the losses that lineup would have turned into wins",
 SRC+"Best lineup chosen in hindsight from players on the roster that week (injured-reserve slots excluded): 1 QB, 2 RB, 3 WR, 1 TE, 1 FLEX, 1 K, 1 D/ST.",
 "Bar chart of average bench points left per week for 12 teams, with the losses a better lineup would have flipped.")
ax=p.panel(0,title=None,grid=None); ax.axis('off'); ax.set_xlim(0,108); ax.set_ylim(12.2,-1.2)
x0=30; scl=40/20
ax.text(x0,-.8,'Points left per week',fontsize=T.label_pt,color=T.muted,va='center'); ax.text(78,-.8,'Losses a better lineup would have won',fontsize=T.label_pt,color=T.muted,va='center')
for i,t in enumerate(ordr):
    stripe(ax,i); lab(ax,i,t,T); c=G if t==7 else T.accent
    ax.add_patch(Rectangle((x0,i-.3),left[t]*scl,.6,color=c,lw=0)); ax.text(x0+left[t]*scl+1,i,f"{left[t]:.1f}",va='center',fontsize=T.label_pt,color=T.text,fontweight='bold')
    f=flip[t]; ax.text(78,i,('Wk ' if len(f)==1 else 'Wks ')+', '.join(str(w) for w in f)+f"  ({len(f)} {'loss' if len(f)==1 else 'losses'})" if f else '—',va='center',fontsize=T.tick_pt+.5,color=T.text if f else T.muted,fontweight='bold' if len(f)>=2 else 'normal')
p.save(OUT+'u5_bench_points')

# ===== c6 transactions
tc={int(k):v for k,v in B['tc'].items()}; r=np.corrcoef([tc[t] for t in nm],[apc[t] for t in nm])[0,1]
busy=sorted([t for t in nm if t!=7],key=lambda t:-tc[t])[:2]
p,T=mk(f"Fearsome and Hounds made the fewest adds (10 each) and rank near the top in all-play; Grim Keeper (22) and Skiing (18) churned more and rank last",
 "Waiver and free-agent adds this season against all-play win rate (share of weekly matchups a team would win against every other team), Weeks 1 to 11",
 SRC+f"Adds from ESPN's acquisition counter. Correlation r = {r:.2f}. Likely cause runs both ways: weak rosters churn. Past champions made 33 to 43 adds over a full season.",
 "Scatter of adds versus all-play win rate for 12 teams; the busiest managers sit near the bottom.")
ax=p.panel(0,title=None,grid=None)
for t in nm:
    ax.scatter(tc[t],apc[t],s=70,color=G if t==7 else T.accent,edgecolor='white',lw=1,zorder=3)
off={9:(0,-.022),6:(0,-.016),11:(0,.010),2:(0,.016),10:(.3,0),3:(.3,0),12:(.3,-.012),7:(.3,.006)}
for t in nm:
    dx,dy=off.get(t,(.3,0)); ax.text(tc[t]+dx+.15,apc[t]+dy,f"{sh[t]} {rec(t)}",va='center',fontsize=T.label_pt,color=T.muted if t==7 else T.text,fontweight='normal' if t==7 else 'bold')
ax.set_xlim(8.5,25.5); ax.set_ylim(.24,.73); ax.axhline(.5,color=G,lw=1,ls=(0,(4,3)))
ax.set_xlabel('Adds this season',color=T.muted,fontsize=T.label_pt); ax.set_ylabel('All-play win rate',color=T.muted,fontsize=T.label_pt)
ax.yaxis.set_major_formatter(lambda v,_:f"{v:.0%}"); ax.spines[['top','right']].set_visible(False)
p.save(OUT+'u6_adds_vs_strength')
print('fit',fit,lo_,hi_,'r',r)
