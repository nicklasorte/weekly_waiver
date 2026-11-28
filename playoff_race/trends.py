import sys, glob, pickle, json, numpy as np
sd=glob.glob('/root/.claude/skills/synced/*/dataviz-resources/scripts')[0]; sys.path.insert(0,sd)
from matplotlib.patches import Rectangle
from onepager import OnePager
U=pickle.load(open('U.pkl','rb')); sch=json.load(open('sched.json'))['2026']; import os; OUT=os.environ.get('WW_PR_OUT', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'out')) + '/'
nm={1:"Chancellor's Chumps",2:"Fearsome Creatures",3:"Anton's Haircut",4:"nondescript humans",5:"Grim Keeper",6:"Mahomes Cookin",7:"Always Call Tails",8:"Rather be skiing",9:"Pro Bowlers",10:"Unpaid Interns",11:"Hounds of Higgins",12:"Zorpwave"}
sh={1:"Chumps",2:"Fearsome",3:"Anton's",4:"nondescript",5:"Grim Keeper",6:"Mahomes",7:"Call Tails",8:"Skiing",9:"Pro Bowlers",10:"Interns",11:"Hounds",12:"Zorpwave"}
WK=list(range(1,12)); sc={t:{} for t in nm}; pa={t:{} for t in nm}; res={t:{} for t in nm}; opp={t:{} for t in nm}
for w,h,hp,a,ap,_ in sch:
    opp[h][w]=a; opp[a][w]=h
    if w<=11: sc[h][w]=hp; sc[a][w]=ap; pa[h][w]=ap; pa[a][w]=hp; res[h][w]=hp>ap; res[a][w]=ap>hp
W={t:sum(res[t].values()) for t in nm}; rec=lambda t:f"{W[t]}-{11-W[t]}"
P=U['p_in']; LG=np.mean([sc[t][w] for t in nm for w in WK])
SRC="Source: ESPN league 1693524206, Weeks 1 to 11. "
GRAY='#8A93A3'
def page(head,sub,src,alt,layout="hero"):
    p=OnePager(headline=head,subhead=sub,source=SRC+src,theme="modern",layout=layout,margin_right=0.4,alt=alt); return p,p.theme
others=[t for t in nm if t!=7]
out={}

# ---- T1 form guide
def streak(t):
    r=[res[t][w] for w in WK]; v=r[-1]; n=0
    for x in reversed(r):
        if x==v: n+=1
        else: break
    return ('W' if v else 'L')+str(n)
last5={t:sum(res[t][w] for w in range(7,12)) for t in nm}
hot=[t for t in others if last5[t]>=4]; cold=[t for t in others if last5[t]<=1]
ordr=sorted(nm,key=lambda t:(-last5[t],-W[t]))
p,T=page(f"{' and '.join(sh[t] for t in hot)} have won four straight; {' and '.join(sh[t] for t in cold)} are 1-4 over the last five weeks",
 "Results for Weeks 7 to 11, current streak, and season record. Sorted by wins in the last five weeks",
 "Win and loss from ESPN final scores.",
 "Form guide table showing each team's wins and losses in Weeks 7 to 11 with streak and record.")
ax=p.panel(0,title=None,grid=None); ax.axis('off'); ax.set_xlim(0,108); ax.set_ylim(12.3,-1.2)
ax.text(0,-.7,'Team',fontsize=T.label_pt,color=T.muted,va='center')
xs=[38+i*8 for i in range(5)]
for x,w in zip(xs,range(7,12)): ax.text(x,-.7,f"Wk {w}",ha='center',va='center',fontsize=T.label_pt,color=T.muted)
for lab,x in (('Last 5',82),('Streak',92),('Record',102)): ax.text(x,-.7,lab,ha='center',va='center',fontsize=T.label_pt,color=T.muted)
for i,t in enumerate(ordr):
    tails=t==7
    if i%2==0: ax.add_patch(Rectangle((-1,i-.5),110,1,color='#F4F6F9',lw=0,zorder=0))
    ax.text(0,i,nm[t],va='center',fontsize=T.label_pt,color=T.muted if tails else T.text,fontweight='normal' if tails else 'bold')
    for x,w in zip(xs,range(7,12)):
        win=res[t][w]; fc=(GRAY if tails else T.accent) if win else '#D9DDE5'
        ax.add_patch(Rectangle((x-3.2,i-.38),6.4,.76,color=fc,lw=0,zorder=1))
        ax.text(x,i,'W' if win else 'L',ha='center',va='center',fontsize=T.label_pt,color='white' if win else T.text,fontweight='bold')
    ax.text(82,i,f"{last5[t]}-{5-last5[t]}",ha='center',va='center',fontsize=T.label_pt,color=T.text,fontweight='bold')
    ax.text(92,i,streak(t),ha='center',va='center',fontsize=T.label_pt,color=T.text)
    ax.text(102,i,rec(t),ha='center',va='center',fontsize=T.label_pt,color=T.muted)
p.save(OUT+'t1_form_guide'); out['t1']=dict(hot=[sh[t] for t in hot],cold=[sh[t] for t in cold],streak={sh[t]:streak(t) for t in nm})

# ---- T2 heat map
cm=T.cmap()
def zt(v): return (v-LG)
best=max(((t,w) for t in others for w in WK),key=lambda x:sc[x[0]][x[1]])
worst=min(((t,w) for t in others for w in WK),key=lambda x:sc[x[0]][x[1]])
ordr=sorted(nm,key=lambda t:-np.mean(list(sc[t].values())))
p,T=page(f"{sh[best[0]]}'s {sc[best[0]][best[1]]:.0f} in Week {best[1]} is the season high; {sh[worst[0]]}'s {sc[worst[0]][worst[1]]:.0f} in Week {worst[1]} is the low",
 f"Points scored each week. Darker blue is further above the league average of {LG:.0f}; gray is below it. Sorted by season average",
 "Always Call Tails shown for reference.",
 "Heat map of weekly scores for 12 teams across Weeks 1 to 11, sorted by season average.")
ax=p.panel(0,title=None,grid=None); ax.axis('off'); ax.set_xlim(0,108); ax.set_ylim(12.3,-1.2)
xs=[30+i*6.6 for i in range(11)]
for x,w in zip(xs,WK): ax.text(x,-.7,str(w),ha='center',va='center',fontsize=T.label_pt,color=T.muted)
ax.text(0,-.7,'Team (avg)',fontsize=T.label_pt,color=T.muted,va='center')
for i,t in enumerate(ordr):
    tails=t==7
    ax.text(0,i,nm[t],va='center',fontsize=T.label_pt,color=T.muted if tails else T.text,fontweight='normal' if tails else 'bold')
    ax.text(25.5,i,f"{np.mean(list(sc[t].values())):.0f}",va='center',ha='right',fontsize=T.tick_pt+.5,color=T.muted)
    for x,w in zip(xs,WK):
        v=sc[t][w]; d=v-LG
        fc=cm(min(.08+.6*d/60,.68)) if d>0 else ('#C9CED8' if d<-25 else '#E6E9EF')
        if tails: fc='#D3D7DE' if d>0 else '#EEF0F3'
        ax.add_patch(Rectangle((x-3.2,i-.42),6.4,.84,color=fc,lw=0))
        dark=(not tails) and d>40
        ax.text(x,i,f"{v:.0f}",ha='center',va='center',fontsize=T.tick_pt,color='white' if dark else T.text,fontweight='bold' if (t,w) in (best,worst) else 'normal')
    if best[0]==t: ax.add_patch(Rectangle((xs[best[1]-1]-3.2,i-.42),6.4,.84,fill=False,ec=T.text,lw=1.6))
    if worst[0]==t: ax.add_patch(Rectangle((xs[worst[1]-1]-3.2,i-.42),6.4,.84,fill=False,ec=T.text,lw=1.6))
p.save(OUT+'t2_scoring_heatmap'); out['t2']=dict(best=(sh[best[0]],best[1],sc[best[0]][best[1]]),worst=(sh[worst[0]],worst[1],sc[worst[0]][worst[1]]),LG=LG)

# ---- T3 momentum small multiples
roll={t:[np.mean([sc[t][x] for x in range(max(1,w-2),w+1)]) for w in WK] for t in nm}
avg={t:np.mean(list(sc[t].values())) for t in nm}
mom={t:roll[t][-1]-avg[t] for t in others}
ordr=sorted(others,key=lambda t:-mom[t]); up=[t for t in ordr if mom[t]>8]; dn=[t for t in ordr if mom[t]<-8]
p,T=page(f"{', '.join(sh[t] for t in up)} are surging into the final two weeks; {len(dn)} teams are scoring well below their norm",
 "Three-week rolling average of points scored (line) against each team's season average (dashed), Weeks 3 to 11. Sorted by current gap",
 "Rolling average uses the current week and the two before it.",
 "Small multiples of 11 teams' three-week rolling scoring averages against season averages.")
ax=p.panel(0,title=None,grid=None); ax.axis('off')
lo=min(min(roll[t][2:]) for t in others)-5; hi=max(max(roll[t][2:]) for t in others)+5
for k,t in enumerate(ordr):
    r,c=divmod(k,4); ia=ax.inset_axes([c*.255,1-(r+1)*.335+.06,.215,.22])
    col=T.accent if mom[t]>0 else '#4B5262'
    ia.plot(WK[2:],roll[t][2:],color=col,lw=2.2); ia.axhline(avg[t],color=GRAY,lw=1,ls=(0,(3,2)))
    ia.plot([11],[roll[t][-1]],'o',color=col,ms=4)
    ia.set_ylim(lo,hi); ia.set_xlim(2.6,11.4); ia.set_xticks([3,7,11]); ia.tick_params(labelsize=T.tick_pt,colors=T.muted,length=0)
    ia.set_yticks([80,120,160]); [s.set_visible(False) for s in ia.spines.values()]; ia.grid(axis='y',color='#EEF0F3',lw=.8)
    ia.set_title(f"{sh[t]}  {mom[t]:+.0f}".replace('-','−'),loc='left',fontsize=T.label_pt,color=T.text,fontweight='bold',pad=3)
ax.text(.765,.06,"Line: 3-week average\nDashed: season average\nNumber: gap now, points",transform=ax.transAxes,fontsize=T.tick_pt+.5,color=T.muted,va='bottom')
p.save(OUT+'t3_momentum'); out['t3']={sh[t]:round(mom[t],1) for t in ordr}

# ---- T4 luck quadrant
PFt={t:sum(sc[t].values()) for t in nm}; PAt={t:sum(pa[t].values()) for t in nm}
mpf=np.mean(list(PFt.values())); mpa=np.mean(list(PAt.values()))
unlucky=max(others,key=lambda t:PAt[t]-PFt[t]*0); lucky=min(others,key=lambda t:PAt[t])
p,T=page(f"{sh[unlucky]} have faced the most points in the league; {sh[lucky]} have had the easiest ride",
 "Total points scored against total points allowed through Week 11. Right is better offense; lower is easier opponents. Labels show record",
 "Dashed lines mark the league average.",
 "Scatter of points for versus points against for 12 teams, with quadrants for good, lucky, unlucky and struggling.")
ax=p.panel(0,title=None,grid=None)
for t in nm:
    c=GRAY if t==7 else T.accent; ax.scatter(PFt[t],PAt[t],s=70,color=c,zorder=3,edgecolor='white',lw=1)
ax.axvline(mpf,color=GRAY,lw=1,ls=(0,(4,3))); ax.axhline(mpa,color=GRAY,lw=1,ls=(0,(4,3)))
ax.invert_yaxis()
xr=(min(PFt.values())-60,max(PFt.values())+60); yr=(max(PAt.values())+45,min(PAt.values())-45)
ax.set_xlim(*xr); ax.set_ylim(*yr)
offs={}
for t in nm:
    dx,dy,ha=8,0,'left'
    offs[t]=(dx,dy,ha)
# manual tweaks from overlap avoidance: sort by y and nudge
pts=sorted(nm,key=lambda t:PAt[t]); placed=[]
for t in pts:
    x,y=PFt[t],PAt[t]; ly=y
    for (px,py) in placed:
        if abs(px-x)<170 and abs(py-ly)<16: ly=py+16
    placed.append((x,ly))
    ax.annotate(f"{sh[t]} {rec(t)}",(x,y),xytext=(x+9,ly),fontsize=T.label_pt,va='center',color=T.muted if t==7 else T.text,fontweight='normal' if t==7 else 'bold',arrowprops=dict(arrowstyle='-',color='#C9CED8',lw=.7) if ly!=y else None)
q=dict(fontsize=T.label_pt,color=T.muted,fontstyle='italic')
ax.text(xr[1]-5,yr[1]+8,'Good and lucky',ha='right',va='top',**q); ax.text(xr[1]-5,yr[0]-8,'Good but unlucky',ha='right',va='bottom',**q)
ax.text(xr[0]+5,yr[1]+8,'Weak but lucky',ha='left',va='top',**q); ax.text(xr[0]+5,yr[0]-8,'Weak and unlucky',ha='left',va='bottom',**q)
ax.set_xlabel('Points scored',color=T.muted,fontsize=T.label_pt); ax.set_ylabel('Points allowed (fewer at top)',color=T.muted,fontsize=T.label_pt)
ax.spines[['top','right']].set_visible(False)
p.save(OUT+'t4_luck_quadrant'); out['t4']={sh[t]:(round(PFt[t]),round(PAt[t])) for t in nm}

# ---- T5 remaining schedule
mu=U['mu']; cont=[t for t in others if P[t]>=.01]
sos={t:np.mean([mu[opp[t][w]] for w in (12,13)]) for t in cont}
ordr=sorted(cont,key=lambda t:-sos[t]); hard=ordr[0]; easy=ordr[-1]
p,T=page(f"{sh[easy]} has the softest finish among contenders; {sh[hard]} has the toughest",
 "Model strength of each contender's Week 12 and 13 opponents, in projected points per game. Bars show the two-game average",
 "Strength: season points per game pulled toward the league average. Contenders: teams with at least 1% playoff odds.",
 "Bar chart of opponent strength in Weeks 12 and 13 for seven contenders, with opponents named.")
ax=p.panel(0,title=None,grid=None); ax.axis('off'); n=len(ordr)
ax.set_xlim(0,108); ax.set_ylim(n-.3,-1.1)
x0=30; mxv=140; scl=48/mxv
ax.text(0,-.65,'Team (playoff odds)',fontsize=T.label_pt,color=T.muted,va='center')
ax.text(x0,-.65,'Average opponent strength',fontsize=T.label_pt,color=T.muted,va='center')
ax.text(84,-.65,'Wk 12',fontsize=T.label_pt,color=T.muted,va='center'); ax.text(97,-.65,'Wk 13',fontsize=T.label_pt,color=T.muted,va='center')
lg=U['L']
for i,t in enumerate(ordr):
    if i%2==0: ax.add_patch(Rectangle((-1,i-.5),110,1,color='#F4F6F9',lw=0,zorder=0))
    ax.text(0,i,f"{nm[t]}",va='center',fontsize=T.label_pt,color=T.text,fontweight='bold')
    ax.text(27,i,f"{P[t]*100:.0f}%",va='center',ha='right',fontsize=T.tick_pt+.5,color=T.muted)
    v=sos[t]; ax.add_patch(Rectangle((x0,i-.3),v*scl,.6,color=T.accent if t in (hard,) else ('#9DB5EE' if v>lg else '#C9D6F7'),lw=0,zorder=1))
    ax.text(max(x0+v*scl,x0+lg*scl)+1.2,i,f"{v:.0f}",va='center',fontsize=T.label_pt,color=T.text,fontweight='bold')
    for x,w in ((84,12),(97,13)):
        o=opp[t][w]; ax.text(x,i,sh[o],va='center',fontsize=T.tick_pt+.5,color=T.muted if o==7 else T.text)
ax.plot([x0+lg*scl]*2,[-.4,n-.5],color=GRAY,lw=1,ls=(0,(3,2)),zorder=2)
ax.text(x0+lg*scl,n-.35,f"League avg {lg:.0f}",ha='center',va='top',fontsize=T.tick_pt,color=T.muted)
p.save(OUT+'t5_remaining_schedule'); out['t5']={sh[t]:(round(sos[t],1),sh[opp[t][12]],sh[opp[t][13]]) for t in ordr}
for k,v in out.items(): print(k,v)
