import sys, glob, pickle, numpy as np
sd=glob.glob('/root/.claude/skills/synced/*/dataviz-resources/scripts')[0]; sys.path.insert(0,sd)
from matplotlib.patches import Rectangle
from onepager import OnePager
D=pickle.load(open('D.pkl','rb')); S3=pickle.load(open('scen3.pkl','rb'))
import os; OUT=os.environ.get('WW_PR_OUT', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'out')) + '/'
nm={1:"Chancellor's Chumps",2:"Fearsome Creatures",3:"Anton's Haircut",4:"nondescript humans",5:"Grim Keeper",6:"Mahomes Cookin",7:"Always Call Tails",8:"Rather be skiing",9:"Pro Bowlers",10:"Unpaid Interns",11:"Hounds of Higgins",12:"Zorpwave"}
sh={1:"Chumps",2:"Fearsome",3:"Anton's",4:"nondescript",5:"Grim Keeper",6:"Mahomes",7:"Call Tails",8:"Skiing",9:"Pro Bowlers",10:"Interns",11:"Hounds",12:"Zorpwave"}
SRC="Source: ESPN league 1693524206 through Week 10. "
MODEL="Model: points per game this season pulled toward the league average, 400,000 simulations of Weeks 11 to 13. Ignores injuries, byes and waiver moves."
def mk(head,sub,src,alt,mr=0.4):
    p=OnePager(headline=head,subhead=sub,source=src,theme="modern",layout="hero",margin_right=mr,alt=alt)
    ax=p.panel(0,title=None,grid=None); ax.axis('off'); return p,ax,p.theme
def hn(t): return nm[t] if t==7 else sh[t]
def stripe(ax,i,x0=-1,w=110,h=1.0):
    if i%2==0: ax.add_patch(Rectangle((x0,i-h/2),w,h,color='#F4F6F9',lw=0,zorder=0))
order_p=sorted(range(1,13),key=lambda t:-D['p_in'][t])

# ---------- 10 rooting guide
live=[2,11,4,6,10,1]
games=sorted(D['root'].values(),key=lambda r:-sum(abs(r['eff'][t]) for t in live))
top=games[0]
p,ax,T=mk(f"Week 11 rooting guide: {sh[top['h']]} vs. {sh[top['a']]} moves the most playoff odds",
 "Who each contender wants to win each Week 11 game, and how many points of playoff odds it is worth. Blue-outlined cells are the team's own game",
 SRC+MODEL,"Grid of the six Week 11 games against six playoff contenders. Each cell names the team the contender wants to win and the change in playoff odds.")
cm=T.cmap(); ax.set_xlim(0,108); ax.set_ylim(len(games)+.1,-1.2)
ax.text(0,-.65,'Week 11 game (win chance)',ha='left',va='center',fontsize=T.label_pt,color=T.muted)
cx=[40+i*11.4 for i in range(6)]
for x,t in zip(cx,live): ax.text(x,-.65,sh[t],ha='center',va='center',fontsize=T.tick_pt+.5,color=T.muted,fontweight='bold')
for i,r in enumerate(games):
    stripe(ax,i,h=1.0)
    ax.text(0,i,f"{sh[r['h']]} vs. {sh[r['a']]}",ha='left',va='center',fontsize=T.label_pt,color=T.text,fontweight='bold')
    ax.text(34,i,f"{r['ph']*100:.0f}% / {100-r['ph']*100:.0f}%",ha='right',va='center',fontsize=T.tick_pt,color=T.muted)
    for x,t in zip(cx,live):
        e=r['eff'][t]*100; pref=r['h'] if e>0 else r['a']; mag=abs(e)
        own=t in (r['h'],r['a'])
        fc=cm(.04+.55*min(mag/45,1)) if mag>=1 else '#EEF0F4'
        ax.add_patch(Rectangle((x-5.2,i-.42),10.4,.84,color=fc,lw=0,zorder=1))
        if own: ax.add_patch(Rectangle((x-5.2,i-.42),10.4,.84,fill=False,ec=T.accent,lw=2.2,zorder=3))
        if mag<1: ax.text(x,i,'no effect',ha='center',va='center',fontsize=T.tick_pt,color=T.muted)
        else:
            ax.text(x,i-.13,('Win' if own else sh[pref]),ha='center',va='center',fontsize=T.tick_pt,color=T.text,fontweight='bold')
            ax.text(x,i+.2,f"+{mag:.0f} pts",ha='center',va='center',fontsize=T.tick_pt,color=T.text)
ax.text(0,len(games)+.0,"Always Call Tails has clinched a spot, so its games only matter for the other teams. Pts = change in the contender's playoff odds if that team wins.",ha='left',va='center',fontsize=T.tick_pt,color=T.muted)
p.save(OUT+'fig10_week11_rooting_guide')

# ---------- 11 seed grid
p,ax,T=mk("Always Call Tails is a lock for #1; the other three spots are up for grabs",
 "Chance each team finishes at each seed after Week 13. The top two seeds play the 3 and 4 seeds in the two-week semifinals",
 SRC+MODEL,"Heat map of seed odds for 12 teams. Always Call Tails is the 1 seed in 99.7 percent of runs. Fearsome, Hounds, nondescript and Mahomes split the other seeds.")
cm=T.cmap(); ax.set_xlim(0,108); ax.set_ylim(12.1,-1.1)
cols=['#1 seed','#2 seed','#3 seed','#4 seed','Out']; cx=[36+i*8.6 for i in range(5)]
ax.text(0,-.65,'Team',ha='left',va='center',fontsize=T.label_pt,color=T.muted)
for x,c in zip(cx,cols): ax.text(x,-.65,c,ha='center',va='center',fontsize=T.label_pt,color=T.muted)
for i,t in enumerate(order_p):
    stripe(ax,i,w=80)
    ax.text(0,i,nm[t],ha='left',va='center',fontsize=T.label_pt,color=T.text,fontweight='bold' if 0.1<D['p_in'][t]<.9 else 'normal')
    vals=D['seed'][t]+[1-sum(D['seed'][t])]
    for x,v,k in zip(cx,vals,range(5)):
        fc=cm(.04+.62*v) if k<4 else '#E3E7EE'
        if k==4: fc=(0.89-.35*v,0.9-.35*v,0.93-.35*v)
        ax.add_patch(Rectangle((x-4,i-.42),8,.84,color=fc,lw=0,zorder=1))
        txt='<1%' if v<.005 else ('>99%' if v>.995 else f"{v*100:.0f}%")
        ax.text(x,i,txt,ha='center',va='center',fontsize=T.tick_pt+.5,color=T.text,fontweight='bold' if v>=.25 else 'normal')
# semifinal pairs
ax.text(84,-.65,'Likeliest semifinals',ha='left',va='center',fontsize=T.label_pt,color=T.muted)
pr=sorted(D['pairs'].items(),key=lambda x:-x[1])[:6]
for k,((a,b,ty),v) in enumerate(pr):
    ax.text(84,k,f"{sh[a]} vs. {sh[b]}",ha='left',va='center',fontsize=T.tick_pt+.5,color=T.text)
    ax.text(107.5,k,f"{v*100:.0f}%",ha='right',va='center',fontsize=T.tick_pt+.5,color=T.text,fontweight='bold')
ax.text(84,6.4,'Seeds 1 vs. 4 and 2 vs. 3.',ha='left',va='center',fontsize=T.tick_pt,color=T.muted)
p.save(OUT+'fig11_seed_odds_grid')

# ---------- 12 prize ledger
net={t:sum(v) for t,v in D['prize'].items()}; ordr=sorted(net,key=lambda t:-net[t])
lead=[t for t in ordr if net[t]==max(net.values())]; low=ordr[-1]
head=f"{' and '.join(hn(t) for t in lead)} lead the weekly prize pot at +\\${max(net.values())}; {hn(low)} is down \\${-net[low]}"
p,ax,T=mk(head,"Weekly prizes through Week 10: top score +\\$10, second +\\$5, second-lowest −\\$5, lowest −\\$10. Net is the change in each team's franchise account",
 SRC+"Prize rules from the league constitution (amended 2/24/25: prizes run Weeks 1 to 13). Weeks 11 to 13 are still to play.",
 "Grid of weekly prize results for 12 teams over Weeks 1 to 10 with net dollars. Mahomes Cookin and Always Call Tails lead at plus 20 dollars.")
ax.set_xlim(0,108); ax.set_ylim(12.2,-1.1)
ax.text(0,-.65,'Team',ha='left',va='center',fontsize=T.label_pt,color=T.muted)
wx=[34+i*5.9 for i in range(10)]
for i,x in enumerate(wx): ax.text(x,-.65,str(i+1),ha='center',va='center',fontsize=T.label_pt,color=T.muted)
ax.text(34+9*5.9/2,-1.05,'Week',ha='center',va='center',fontsize=T.tick_pt,color=T.muted) if False else None
ax.text(101,-.65,'Net',ha='center',va='center',fontsize=T.label_pt,color=T.muted)
fills={10:(T.accent,'white'),5:('#9DB5EE',T.text),-5:('#C9CED8',T.text),-10:('#6B7384','white')}
for i,t in enumerate(ordr):
    stripe(ax,i,w=108)
    ax.text(0,i,nm[t],ha='left',va='center',fontsize=T.label_pt,color=T.text,fontweight='bold' if abs(net[t])>=20 else 'normal')
    for x,v in zip(wx,D['prize'][t]):
        if v:
            fc,tc=fills[v]; ax.add_patch(Rectangle((x-2.7,i-.38),5.4,.76,color=fc,lw=0,zorder=1))
            ax.text(x,i,f"{v:+d}".replace('-','−'),ha='center',va='center',fontsize=T.tick_pt,color=tc,fontweight='bold')
    n=net[t]; ax.text(101,i,('+$%d'%n if n>0 else ('$0' if n==0 else '−$%d'%-n)),ha='center',va='center',fontsize=T.label_pt,color=T.accent if n>0 else T.text,fontweight='bold')
p.save(OUT+'fig12_weekly_prize_tracker')

# ---------- 13 odds movement
H=D['hist']; cur={t:H[10][t] for t in range(1,13)}; prev={t:H[9][t] for t in range(1,13)}
chg={t:(cur[t]-prev[t])*100 for t in range(1,13)}
up=max((t for t in chg if t!=7),key=lambda t:chg[t]); dn=min(chg,key=lambda t:chg[t])
p,ax,T=mk(f"{sh[up]} jumped {chg[up]:.0f} points in Week 10; {sh[dn]} fell {-chg[dn]:.0f}",
 "Modeled playoff odds after each week, with the change since Week 9. The line shows Weeks 1 to 10",
 SRC+"Each week's odds use only the games played through that week and the schedule still to come. Modeled odds, not ESPN's.",
 "Table of 12 teams with a line of playoff odds by week and the change since Week 9. Mahomes rose the most; Interns fell the most.")
ax.set_xlim(0,108); ax.set_ylim(12.2,-1.1)
ax.text(0,-.65,'Team',ha='left',va='center',fontsize=T.label_pt,color=T.muted)
ax.text(32,-.65,'Playoff odds, Weeks 1 to 10',ha='left',va='center',fontsize=T.label_pt,color=T.muted)
ax.text(80,-.65,'Now',ha='center',va='center',fontsize=T.label_pt,color=T.muted)
ax.text(96,-.65,'vs. Week 9',ha='center',va='center',fontsize=T.label_pt,color=T.muted)
ordr=sorted(range(1,13),key=lambda t:-cur[t])
for i,t in enumerate(ordr):
    stripe(ax,i,w=108)
    ax.text(0,i,nm[t],ha='left',va='center',fontsize=T.label_pt,color=T.text,fontweight='bold' if 0.1<cur[t]<.9 else 'normal')
    xs=[32+k*(40/9) for k in range(10)]; ys=[i+.38-.76*H[k+1][t] for k in range(10)]
    ax.plot([32,72],[i+.38,i+.38],color='#E3E7EE',lw=1,zorder=1)
    ax.plot(xs,ys,color=T.accent if 0.05<cur[t]<.95 else T.context,lw=2,zorder=2)
    ax.plot([xs[-1]],[ys[-1]],'o',color=T.accent if 0.05<cur[t]<.95 else T.context,ms=4,zorder=3)
    ax.text(80,i,'clinched' if cur[t]>=.999 else ('<1%' if cur[t]<.005 else f"{cur[t]*100:.0f}%"),ha='center',va='center',fontsize=T.label_pt,color=T.text,fontweight='bold')
    c=chg[t]
    if abs(c)>=1:
        ax.plot([91],[i],marker='^' if c>0 else 'v',color=T.accent if c>0 else '#6B7384',ms=7,zorder=3)
        ax.text(94,i,f"{abs(c):.0f}",ha='left',va='center',fontsize=T.label_pt,color=T.accent if c>0 else '#4B5262',fontweight='bold')
    else: ax.text(94,i,'–',ha='left',va='center',fontsize=T.label_pt,color=T.muted)
p.save(OUT+'fig13_odds_movement')

# ---------- 14 luck
W=D['W']; E=D['expw']; gap={t:W[t]-E[t] for t in W}
ordr=sorted(gap,key=lambda t:-gap[t]); lk=ordr[0]; ul=ordr[-1]
p,ax,T=mk(f"{hn(lk)} has won {gap[lk]:.1f} more games than its scoring says; {hn(ul)} {-gap[ul]:.1f} fewer",
 "Actual wins (filled dot) vs. wins expected from weekly scoring (open dot), through Week 10. Expected wins use each week's score against all 11 other teams",
 SRC+"Expected wins = all-play winning percentage times games played.",
 "Dot plot of actual and expected wins for 12 teams. Always Call Tails is 2.2 wins above expectation; Anton's Haircut is 1.7 below.")
ax.set_xlim(-0.5,108); ax.set_ylim(12.2,-1.1)
x0,x1=0.0,10.0
def X(v): return 40+ (v-x0)/(x1-x0)*52
ax.text(0,-.65,'Team',ha='left',va='center',fontsize=T.label_pt,color=T.muted)
for v in range(0,11,2):
    ax.plot([X(v)]*2,[-.3,11.5],color='#E3E7EE',lw=1,zorder=0); ax.text(X(v),11.9,str(v),ha='center',va='center',fontsize=T.tick_pt,color=T.muted)
ax.text(X(5),-.65,'Wins through Week 10',ha='center',va='center',fontsize=T.label_pt,color=T.muted)
ax.text(100,-.65,'Luck',ha='center',va='center',fontsize=T.label_pt,color=T.muted)
for i,t in enumerate(ordr):
    hl=t in (lk,ul)
    col=T.accent if hl else T.context
    ax.text(0,i,nm[t],ha='left',va='center',fontsize=T.label_pt,color=T.text,fontweight='bold' if hl else 'normal')
    ax.plot([X(E[t]),X(W[t])],[i,i],color=col,lw=3,zorder=2,solid_capstyle='round')
    ax.plot([X(E[t])],[i],'o',mfc='white',mec=col,mew=2,ms=8,zorder=3)
    ax.plot([X(W[t])],[i],'o',color=col,ms=8,zorder=4)
    g=gap[t]; ax.text(100,i,('%+.1f'%g).replace('-','−'),ha='center',va='center',fontsize=T.label_pt,color=T.text,fontweight='bold' if hl else 'normal')
ax.text(0,12.7,'Positive luck means more wins than the team\'s scoring earned. Wins and expected wins can differ by a lot in a 10-game sample.',ha='left',va='center',fontsize=T.tick_pt,color=T.muted)
p.save(OUT+'fig14_luck_chart')

# ---------- 15 clinch / stay-alive numbers
p,ax,T=mk("Three teams lock a spot with three wins; Mahomes, Interns and Chumps need two",
 "Chance to make the top 4 by wins in the last three games. Fewer wins than the number shown leaves under a 5% chance",
 SRC+MODEL+" Locked means no combination of other results can keep the team out.",
 "Win ladder for 12 teams showing playoff odds with 0, 1, 2 or 3 wins in the last three games, with the wins needed to lock a spot and to stay in the hunt.")
cm=T.cmap(); ax.set_xlim(0,108); ax.set_ylim(12.2,-1.1)
ax.text(0,-.65,'Team (record)',ha='left',va='center',fontsize=T.label_pt,color=T.muted)
lx=[38+i*9.2 for i in range(4)]
for x,k in zip(lx,range(4)): ax.text(x,-.65,f"{k} win" + ("" if k==1 else "s"),ha='center',va='center',fontsize=T.label_pt,color=T.muted)
ax.text(76,-.65,'To lock',ha='center',va='center',fontsize=T.label_pt,color=T.muted)
ax.text(96,-.65,'To stay in the hunt',ha='center',va='center',fontsize=T.label_pt,color=T.muted)
lad=D['ladder']
for i,t in enumerate(order_p):
    stripe(ax,i,w=108)
    ax.text(0,i,nm[t],ha='left',va='center',fontsize=T.label_pt,color=T.text,fontweight='bold' if 0.1<D['p_in'][t]<.9 else 'normal')
    ax.text(32.5,i,f"{D['W'][t]}-{10-D['W'][t]}",ha='right',va='center',fontsize=T.label_pt,color=T.muted)
    if t==7:
        ax.add_patch(Rectangle((lx[0]-4.4,i-.4),lx[3]-lx[0]+8.8,.8,color=T.accent,lw=0,zorder=1)); ax.text((lx[0]+lx[3])/2,i,'CLINCHED',ha='center',va='center',fontsize=T.label_pt,color='white',fontweight='bold')
        ax.text(76,i,'done',ha='center',va='center',fontsize=T.label_pt,color=T.text); ax.text(96,i,'done',ha='center',va='center',fontsize=T.label_pt,color=T.text); continue
    r=S3[t]; probs=[r['k0'],r['k1'],r['k2'],r['k3']]
    for x,k,v in zip(lx,range(4),probs):
        locked=lad[t]['clinch'] is not None and k>=lad[t]['clinch']
        fc=T.accent if locked else (cm(.04+.55*v) if v>=.05 else '#E3E7EE')
        ax.add_patch(Rectangle((x-4.4,i-.4),8.8,.8,color=fc,lw=0,zorder=1))
        txt='LOCKED' if locked else ('<1%' if v<.005 else ('>99%' if v>.995 else f"{v*100:.0f}%"))
        ax.text(x,i,txt,ha='center',va='center',fontsize=T.tick_pt+.5,color='white' if locked else T.text,fontweight='bold' if locked else 'normal')
    ax.text(76,i,f"{lad[t]['clinch']} wins" if lad[t]['clinch'] is not None else 'no lock',ha='center',va='center',fontsize=T.label_pt,color=T.text)
    hunt=next((k for k,v in enumerate(probs) if v>=.05),None)
    ax.text(96,i,(f"{hunt} win" + ("" if hunt==1 else "s")) if hunt is not None else 'out, <5%',ha='center',va='center',fontsize=T.label_pt,color=T.text)
p.save(OUT+'fig15_win_ladder')

# ---------- 16 title odds
tt=D['title']; ordr=sorted(tt,key=lambda t:-tt[t])
p,ax,T=mk(f"Title odds: {hn(ordr[0])} {tt[ordr[0]]*100:.0f}%, then a four-way scramble at 10% to 16%",
 "Modeled chance of winning the championship, and of reaching the final, from the current standings and the playoff bracket (two-week semifinals and final)",
 SRC+MODEL+" Playoff weeks use the same team strength.",
 "Bar chart of modeled title odds for the top teams. Always Call Tails leads at about 39 percent; Fearsome, Hounds, Mahomes and nondescript are between 10 and 16 percent.")
ax.set_xlim(0,108); ax.set_ylim(9.4,-1.1)
ax.text(0,-.65,'Team',ha='left',va='center',fontsize=T.label_pt,color=T.muted)
ax.text(34,-.65,'Win the title',ha='left',va='center',fontsize=T.label_pt,color=T.muted)
ax.text(100,-.65,'Reach the final',ha='center',va='center',fontsize=T.label_pt,color=T.muted)
mx=max(tt.values())
for i,t in enumerate(ordr[:8]):
    stripe(ax,i,w=108)
    ax.text(0,i,nm[t],ha='left',va='center',fontsize=T.label_pt,color=T.text,fontweight='bold' if i==0 else 'normal')
    ax.add_patch(Rectangle((34,i-.3),55*tt[t]/mx*.78,.6,color=T.accent if i==0 else T.context,lw=0,zorder=2))
    ax.text(34+55*tt[t]/mx*.78+1.2,i,'<1%' if tt[t]<.005 else f"{tt[t]*100:.0f}%",ha='left',va='center',fontsize=T.label_pt,color=T.text,fontweight='bold')
    f=D['final'][t]; ax.text(100,i,'<1%' if f<.005 else f"{f*100:.0f}%",ha='center',va='center',fontsize=T.label_pt,color=T.text)
ax.text(0,8.4,'Remaining teams, including Grim Keeper, Anton\'s Haircut and Rather be skiing, are each under 1%.',ha='left',va='center',fontsize=T.tick_pt,color=T.muted)
p.save(OUT+'fig16_title_odds')
