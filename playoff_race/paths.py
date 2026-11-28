import sys, glob, pickle
sd=glob.glob('/root/.claude/skills/synced/*/dataviz-resources/scripts')[0]; sys.path.insert(0,sd)
import numpy as np
from matplotlib.patches import Rectangle
from onepager import OnePager
out=pickle.load(open('scen3.pkl','rb'))
nm={1:"Chumps",2:"Fearsome",3:"Anton's",4:"nondescript",5:"Grim Keeper",6:"Mahomes",7:"Always Call Tails",8:"Skiing",9:"Pro Bowlers",10:"Interns",11:"Hounds",12:"Zorpwave"}
full={1:"Chancellor's Chumps",2:"Fearsome Creatures",4:"nondescript humans",6:"Mahomes Cookin",9:"Pro Bowlers",10:"Unpaid Interns",11:"Hounds of Higgins",12:"Zorpwave"}
rec={2:'6-4',11:'6-4',4:'6-4',6:'5-5',10:'5-5',1:'5-5',12:'4-6',9:'4-6'}
order=[2,11,4,6,10,1,12,9]
winout_mode={10,1,12,9}   # rooting measured when team wins out
def root(t):
    r=out[t]; idx=5 if t in winout_mode else 4
    lev=[x for x in r['lev'] if not np.isnan(x[idx])]
    top=sorted(lev,key=lambda x:-abs(x[idx]))[:2]; s=[]
    for x in top:
        j,w,h,a=x[:4]; d=x[idx]; fav,unf=(h,a) if d>0 else (a,h)
        s.append(f"Wk {w}: {nm[fav]} beats {nm[unf]}")
    return s
page=OnePager(headline="Three teams are in if they win out. Interns and Chumps need help",
 subhead="Chance to make the top 4 by number of wins in each team's last three games, and the results to root for. Mahomes is just short of a lock",
 source="Model: points per game this season, pulled toward the league average; 400,000 simulations of Weeks 11 to 13. 'Locked' means no combination of other results can keep the team out. Fearsome, Hounds and nondescript lock a spot by winning out. Mahomes is locked on wins alone in 91% of result combinations; points decide the rest. Always Call Tails has clinched. Grim Keeper, Anton's Haircut and Rather be skiing are under 2% even if they win out.",
 theme="modern",layout="hero",margin_right=0.4,
 alt="Table of eight playoff contenders showing playoff odds if they win all three, two, or one of their remaining games, plus the results to root for. Fearsome, Hounds and nondescript are locked in by winning out.")
ax=page.panel(0,title=None,grid=None); ax.axis('off'); T=page.theme; cm=T.cmap()
ax.set_xlim(0,108); ax.set_ylim(8.6,-1.1)
hdr=dict(fontsize=T.label_pt,color=T.muted,va='center',ha='center')
ax.text(0,-.6,'Team (record)',fontsize=T.label_pt,color=T.muted,va='center',ha='left')
cols=[('Win all 3',40),('Win 2 of 3',52),('Win 1 of 3',64)]
for lab,x in cols: ax.text(x,-.6,lab,**hdr)
ax.text(70,-.6,'Root for (top two swing results)',fontsize=T.label_pt,color=T.muted,va='center',ha='left')
locked={2,11,4}
for i,t in enumerate(order):
    r=out[t]
    if i%2==0: ax.add_patch(Rectangle((-1,i-.5),110,1,color='#F4F6F9',lw=0,zorder=0))
    ax.text(0,i,full[t],ha='left',va='center',fontsize=T.label_pt,color=T.text,fontweight='bold')
    ax.text(25.5,i,rec[t],ha='right',va='center',fontsize=T.label_pt,color=T.muted)
    ax.text(27,i,f"{r['p']*100:.0f}% now" if r['p']>=.005 else '<1% now',ha='left',va='center',fontsize=T.tick_pt,color=T.muted)
    for (lab,x),k in zip(cols,('k3','k2','k1')):
        v=r[k]
        if k=='k3' and t in locked:
            ax.add_patch(Rectangle((x-5.2,i-.4),10.4,.8,color=T.accent,lw=0,zorder=1)); ax.text(x,i,'LOCKED',ha='center',va='center',fontsize=T.label_pt,color='white',fontweight='bold'); continue
        ax.add_patch(Rectangle((x-5.2,i-.4),10.4,.8,color=cm(.04+.5*v),lw=0,zorder=1))
        txt='<1%' if v<.005 else ('>99%' if v>.995 else f"{v*100:.0f}%")
        ax.text(x,i,txt,ha='center',va='center',fontsize=T.label_pt,color=T.text,fontweight='bold' if k=='k3' else 'normal')
    s=root(t)
    ax.text(70,i-.17,s[0],ha='left',va='center',fontsize=T.tick_pt,color=T.text)
    ax.text(70,i+.2,s[1],ha='left',va='center',fontsize=T.tick_pt,color=T.text)
ax.text(0,7.95,'Root-for results: top four rows are measured across all outcomes; bottom four rows when the team wins out.',ha='left',va='center',fontsize=T.tick_pt,color=T.muted)
page.save(__import__('os').path.join(__import__('os').environ.get('WW_PR_OUT', __import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)), 'out')), 'fig8_paths_to_playoffs'))
