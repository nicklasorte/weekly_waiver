import sys, glob, pickle, json, numpy as np
sd=glob.glob('/root/.claude/skills/synced/*/dataviz-resources/scripts')[0]; sys.path.insert(0,sd)
from matplotlib.patches import Rectangle
from onepager import OnePager
U=pickle.load(open('U.pkl','rb')); sch=json.load(open('sched.json'))['2026']; import os; OUT=os.environ.get('WW_PR_OUT', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'out')) + '/'
sh={1:"Chumps",2:"Fearsome",3:"Anton's",4:"nondescript",5:"Grim Keeper",6:"Mahomes",7:"Call Tails",8:"Skiing",9:"Pro Bowlers",10:"Interns",11:"Hounds",12:"Zorpwave"}
sc={t:{} for t in sh}
for w,h,hp,a,ap,_ in sch:
    if w<=11: sc[h][w]=hp; sc[a][w]=ap
games=[(h,hp,a,ap) for w,h,hp,a,ap,_ in sch if w==11]
games=[(h,hp,a,ap) if hp>ap else (a,ap,h,hp) for h,hp,a,ap in games]   # winner first
wk=sorted(sc,key=lambda t:-sc[t][11]); top2=wk[:2]; bot2=wk[-2:]
prize={wk[0]:'+$10',wk[1]:'+$5',wk[-2]:'-$5',wk[-1]:'-$10'}
P=U['p_in']; H10=U['hist'][10]; chg={t:(P[t]-H10[t])*100 for t in sh}
others=[t for t in sh if t!=7]
mov_up=max(others,key=lambda t:chg[t]); mov_dn=min(others,key=lambda t:chg[t])
close=min(games,key=lambda g:g[1]-g[3]); blow=max(games,key=lambda g:g[1]-g[3])
head=f"Week 11 swung the race: {sh[mov_up]} gained {chg[mov_up]:.0f} points of playoff odds, and a {close[1]-close[3]:.0f}-point loss cost {sh[close[2]]} {-chg[close[2]]:.0f}"
page=OnePager(headline=head,
 subhead="Week 11 scores, change in modeled playoff odds, and recent scoring for the 11 teams other than Always Call Tails (10-1, clinched)",
 source="Source: ESPN league 1693524206 through Week 11. Playoff odds from 400,000 simulations of Weeks 12 and 13; points per game pulled toward the league average. Weekly prizes: top two scores \\$10 and \\$5, bottom two lose \\$5 and \\$10. Last 3 weeks = Weeks 9 to 11.",
 theme="modern",layout="hero-right2",margin_right=0.4,
 alt=f"Week 11 results as paired score bars, a chart of playoff odds before and after Week 11, and a chart of last-three-week scoring versus season average. {sh[mov_up]} rose most; Mahomes fell most after a 5-point loss to Hounds.")
T=page.theme; acc=T.accent; gray='#8A93A3'
# --- panel 0: results
ax=page.panel(0,title="Week 11 results (winner on top)",grid=None); ax.axis('off')
ax.set_xlim(0,100); ax.set_ylim(len(games)*3.1+.6,-1.2)
mx=165; x0=27; sw=38
for i,(wt,ws,lt,ls) in enumerate(games):
    y=i*3.1+1.0; tails=7 in (wt,lt); c=gray if tails else acc
    ax.text(x0-1.5,y,sh[wt],ha='right',va='center',fontsize=T.label_pt,color=T.muted if tails else T.text,fontweight='bold')
    ax.add_patch(Rectangle((x0,y-.55),sw*ws/mx,1.1,color=c,lw=0))
    ax.text(x0+sw*ws/mx+1,y,f"{ws:.1f}"+(f"   {prize[wt]}".replace('-','\u2212') if wt in prize else ''),ha='left',va='center',fontsize=T.label_pt,color=T.muted if tails else T.text,fontweight='bold')
    ax.text(x0-1.5,y+1.2,sh[lt],ha='right',va='center',fontsize=T.tick_pt+.5,color=T.muted)
    ax.add_patch(Rectangle((x0,y+.65),sw*ls/mx,1.1,color='#C9CED8',lw=0))
    ax.text(x0+sw*ls/mx+1,y+1.2,f"{ls:.1f}"+(f"   {prize[lt]}".replace('-','\u2212') if lt in prize else ''),ha='left',va='center',fontsize=T.tick_pt+.5,color=T.muted)
    tag=[]
    if (wt,ws,lt,ls)==blow: tag.append(f"Blowout, {ws-ls:.0f} pts")
    if (wt,ws,lt,ls)==close: tag.append(f"Closest, {ws-ls:.1f} pts")
    if tails: tag.append('Tails game')
    for k,s in enumerate(tag): ax.text(100,y+.1+k*1.1,s,ha='right',va='center',fontsize=T.tick_pt,color=acc if 'pts' in s else T.muted,fontweight='bold' if 'pts' in s else 'normal')
# --- panel 1: odds change
ax1=page.panel(1,title="Playoff odds: before and after Week 11",grid=None); ax1.axis('off')
ords=sorted([t for t in others if max(P[t],H10[t])>=.02],key=lambda t:-P[t]); n=len(ords)
ax1.set_xlim(-34,106); ax1.set_ylim(n-.4,-1.0)
for v in (0,50,100): ax1.plot([v,v],[-.45,n-.5],color='#E3E7EE',lw=1,zorder=0)
for v in (0,50,100): ax1.text(v,-.75,f"{v}%",ha='center',va='center',fontsize=T.tick_pt,color=T.muted)
for i,t in enumerate(ords):
    b,a=H10[t]*100,P[t]*100; up=a>b
    ax1.text(-3,i,sh[t],ha='right',va='center',fontsize=T.label_pt,color=T.text,fontweight='bold' if abs(a-b)>=10 else 'normal')
    ax1.annotate('',xy=(a,i),xytext=(b,i),arrowprops=dict(arrowstyle='-|>',color=acc if up else '#4B5262',lw=2,shrinkA=0,shrinkB=0),zorder=2)
    ax1.plot([b],[i],'o',color='#C9CED8',ms=5,zorder=3,mec=gray,mew=.8)
    ax1.text(max(a,b)+3,i,f"{a-b:+.0f}".replace('-','−'),ha='left',va='center',fontsize=T.label_pt,color=acc if up else '#4B5262',fontweight='bold')
# --- panel 2: trend
ax2=page.panel(2,title="Scoring, last 3 weeks vs. season average",grid=None); ax2.axis('off')
d={t:(np.mean([sc[t][w] for w in (9,10,11)]),np.mean([sc[t][w] for w in range(1,12)])) for t in others}
ordt=sorted(others,key=lambda t:-(d[t][0]-d[t][1])); n2=len(ordt); mxd=max(abs(d[t][0]-d[t][1]) for t in ordt)
ax2.set_xlim(-34,106); ax2.set_ylim(n2-.4,-1.0); cx=50; sc_=42/mxd
ax2.plot([cx,cx],[-.45,n2-.5],color=gray,lw=1)
ax2.text(cx-25,-.75,'Cooling',ha='center',va='center',fontsize=T.tick_pt,color=T.muted); ax2.text(cx+25,-.75,'Heating up',ha='center',va='center',fontsize=T.tick_pt,color=T.muted)
for i,t in enumerate(ordt):
    df=d[t][0]-d[t][1]; ax2.text(-3,i,sh[t],ha='right',va='center',fontsize=T.label_pt,color=T.text)
    ax2.add_patch(Rectangle((cx if df>0 else cx+df*sc_,i-.33),abs(df)*sc_,.66,color=acc if df>0 else '#6B7384',lw=0))
    ax2.text(cx+df*sc_+(1.5 if df>0 else -1.5),i,f"{df:+.0f}".replace('-','−'),ha='left' if df>0 else 'right',va='center',fontsize=T.tick_pt+.5,color=T.text,fontweight='bold')
page.save(OUT+'fig20_week11_recap_trends')
print(head); print({sh[t]:round(chg[t],1) for t in others}); print({sh[t]:(round(d[t][0],1),round(d[t][1],1)) for t in others}); print(prize)
