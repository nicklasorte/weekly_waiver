import sys, glob
sd=glob.glob('/root/.claude/skills/synced/*/dataviz-resources/scripts')[0]; sys.path.insert(0,sd)
from matplotlib.patches import FancyBboxPatch, Rectangle
from onepager import OnePager
page=OnePager(headline="Win out and you're in: three teams control their own fate",
 subhead="Win all three remaining games and a playoff spot is guaranteed, whatever the other teams do",
 source="Source: ESPN league 1693524206 through Week 10; all 262,144 possible results of Weeks 11 to 13 checked. Fearsome plays nondescript in Week 12 and Hounds in Week 13, so all three cannot win out.",
 theme="modern",layout="hero",margin_right=0.4,
 alt="Three cards for Fearsome Creatures, Hounds of Higgins and nondescript humans, each 6-4. Each is guaranteed a top-4 seed by winning its last three games, which are listed.")
ax=page.panel(0,title=None,grid=None); ax.axis('off'); T=page.theme
ax.set_xlim(0,100); ax.set_ylim(60,0)
cards=[("Fearsome Creatures",["Wk 11  vs Chumps","Wk 12  vs nondescript","Wk 13  vs Hounds"]),
       ("Hounds of Higgins",["Wk 11  vs Mahomes","Wk 12  vs Zorpwave","Wk 13  vs Fearsome"]),
       ("nondescript humans",["Wk 11  vs Zorpwave","Wk 12  vs Fearsome","Wk 13  vs Skiing"])]
w=30.5; gap=3.25
for i,(n,g) in enumerate(cards):
    x=i*(w+gap)
    ax.add_patch(Rectangle((x,4),w,50,color='#F4F6F9',lw=0))
    ax.add_patch(Rectangle((x,4),w,3,color=T.accent,lw=0))
    ax.text(x+2.2,12,n,ha='left',va='center',fontsize=T.label_pt+3,color=T.text,fontweight='bold')
    ax.text(x+2.2,17.5,'Now 6-4',ha='left',va='center',fontsize=T.label_pt,color=T.muted)
    ax.add_patch(Rectangle((x+2.2,22),w-4.4,9,color=T.accent,lw=0))
    ax.text(x+w/2,26.5,'WIN OUT = IN',ha='center',va='center',fontsize=T.label_pt+1,color='white',fontweight='bold')
    ax.text(x+2.2,35,'Must win',ha='left',va='center',fontsize=T.label_pt,color=T.muted)
    for k,t in enumerate(g): ax.text(x+2.2,40+k*4.6,t,ha='left',va='center',fontsize=T.label_pt,color=T.text)
page.save(__import__('os').path.join(__import__('os').environ.get('WW_PR_OUT', __import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)), 'out')), 'fig9_three_teams_win_out'))
