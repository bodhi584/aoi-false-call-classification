import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, Circle, Polygon, FancyArrowPatch, Ellipse
from matplotlib import font_manager as fm
for f in fm.findSystemFonts():
    if "Inter" in f: fm.fontManager.addfont(f)
plt.rcParams["font.family"]="Inter"
INK="#0F172A"; BLUE="#0284C7"; LB="#E0F2FE"; GREY="#F1F5F9"; MUT="#64748B"; GREEN="#16A34A"; LG="#DCFCE7"; RED="#DC2626"; OR="#F59E0B"; BD="#CBD5E1"
def box(ax,x,y,w,h,fc=GREY,ec="none",r=0.15,lw=1.5,z=1,ls="-"):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle=f"round,pad=0,rounding_size={r}",fc=fc,ec=ec,lw=lw,zorder=z,ls=ls))
def arrow(ax,a,b,c=MUT,lw=2.2,ls="-",rad=0,z=3,ms=18):
    ax.add_patch(FancyArrowPatch(a,b,arrowstyle="-|>",mutation_scale=ms,color=c,lw=lw,ls=ls,connectionstyle=f"arc3,rad={rad}",zorder=z,shrinkA=0,shrinkB=0))
def tx(ax,x,y,s,size=13,c=INK,w="normal",ha="center",va="center",**k):
    ax.text(x,y,s,fontsize=size,color=c,fontweight=w,ha=ha,va=va,**k)
def board(ax,x,y,w=0.9,h=0.55,z=4):
    ax.add_patch(Rectangle((x,y),w,h,fc="#15803D",ec="#14532D",lw=1,zorder=z))
    for i in range(3):
        for j in range(2):
            ax.add_patch(Rectangle((x+0.1+i*0.27,y+0.1+j*0.22),0.16,0.12,fc="#E5E7EB",ec="none",zorder=z+1))
def person(ax,x,y,s=1,c=INK,z=5):
    ax.add_patch(Circle((x,y+0.55*s),0.17*s,fc=c,zorder=z))
    ax.add_patch(FancyBboxPatch((x-0.28*s,y-0.25*s),0.56*s,0.6*s,boxstyle=f"round,pad=0,rounding_size={0.2*s}",fc=c,ec="none",zorder=z))
def tree(ax,x,y,s=1,z=5):
    ax.add_patch(Rectangle((x-0.04*s,y),0.08*s,0.25*s,fc="#78350F",zorder=z))
    ax.add_patch(Polygon([[x-0.25*s,y+0.2*s],[x+0.25*s,y+0.2*s],[x,y+0.75*s]],fc=GREEN,zorder=z))
def screen(ax,x,y,w=0.9,h=0.6,z=5):
    box(ax,x,y,w,h,fc=INK,r=0.05,z=z); box(ax,x+0.06,y+0.06,w-0.12,h-0.12,fc="#38BDF8",r=0.03,z=z+1)
    ax.add_patch(Rectangle((x+w/2-0.05,y-0.15),0.1,0.15,fc=INK,zorder=z)); ax.add_patch(Rectangle((x+w/2-0.22,y-0.19),0.44,0.05,fc=INK,zorder=z))

# ---------- Figure A: Input -> System -> Output ----------
fig=plt.figure(figsize=(12.45,4.57),dpi=200); ax=fig.add_axes([0,0,1,1]); ax.set_xlim(0,24.9); ax.set_ylim(0.75,9.9); ax.axis("off")
# column panels
for x,w,fc,t in [(0.1,6.6,GREY,"INPUT"),(7.6,9.4,LB,"SYSTEM"),(17.9,6.9,GREY,"OUTPUT")]:
    box(ax,x,1.75,w,8.0,fc=fc,r=0.4,z=0); tx(ax,x+0.4,9.25,t,15,BLUE,"bold",ha="left")
arrow(ax,(6.75,5.8),(7.55,5.8),ms=22,lw=3); arrow(ax,(17.05,5.8),(17.85,5.8),ms=22,lw=3)
# INPUT: AOI machine with board + record card
box(ax,0.6,5.9,2.6,2.6,fc="#CBD5E1",r=0.2,z=2); tx(ax,1.9,8.1,"AOI",14,INK,"bold")
ax.add_patch(Polygon([[1.55,7.6],[2.25,7.6],[2.05,7.15],[1.75,7.15]],fc=INK,zorder=3))
ax.add_patch(Polygon([[1.75,7.15],[2.05,7.15],[2.45,6.35],[1.35,6.35]],fc="#FDE68A",alpha=.8,zorder=3))
board(ax,1.45,6.05,1.0,0.45)
arrow(ax,(3.3,7.2),(3.95,7.2),c=MUT)
box(ax,4.0,5.75,2.4,3.0,fc="white",ec=BD,r=0.12,z=2)
tx(ax,5.2,8.4,"one call",12,MUT)
import numpy as np
rng=np.random.default_rng(3)
for i,v in enumerate(rng.uniform(0.2,1,9)):
    ax.add_patch(Rectangle((4.25,8.0-i*0.2),1.9*v,0.12,fc=BLUE,alpha=.75,zorder=3))
for i in range(5):
    box(ax,4.25+i*0.39,6.0,0.32,0.22,fc=OR,r=0.05,z=3)
tx(ax,3.4,4.95,"70 measurements + 5 codes per call",13,INK,"bold")
tx(ax,3.4,4.3,"≈ 5,800 calls per day",13,INK)
# 99 % false calls bar
ax.add_patch(Rectangle((0.8,3.0),5.2,0.45,fc="#94A3B8",zorder=2)); ax.add_patch(Rectangle((5.95,3.0),0.07,0.45,fc=RED,zorder=3))
tx(ax,3.4,2.5,"99 % false calls   |   1 % true defects",12,MUT)
# SYSTEM: forest -> score axis with t
for i,(x,y) in enumerate([(8.4,7.2),(9.0,7.6),(9.6,7.2),(9.0,6.8)]):
    tree(ax,x,y,1.0)
tx(ax,9.0,6.35,"balanced random\nforest (300 trees)",12,INK,"bold")
arrow(ax,(10.3,7.6),(11.0,7.6),c=MUT)
tx(ax,13.9,9.3,"score per call:  grey = false call,  red = true defect",10,MUT)
ax.plot([11.2,16.6],[7.6,7.6],color=INK,lw=2,zorder=3)
for v,l in [(0,"0"),(1,"1")]:
    xx=11.2+5.4*v; ax.plot([xx,xx],[7.5,7.7],color=INK,lw=2); tx(ax,xx,7.2,l,12,MUT)
xs=np.concatenate([rng.beta(1.2,4,40),rng.beta(5,2,6)]); 
for i,v in enumerate(xs):
    isd=i>=40
    ax.add_patch(Circle((11.2+5.4*v,7.95+rng.uniform(0,0.55)),0.08,fc=RED if isd else "#94A3B8",ec="none",zorder=4))
tt=0.16; xt=11.2+5.4*tt
ax.plot([xt,xt],[7.1,8.6],color=BLUE,lw=3,zorder=5); tx(ax,xt-0.3,8.85,"t",16,BLUE,"bold")
tx(ax,(11.2+xt)/2-0.05,6.75,"release",12,GREEN,"bold"); tx(ax,(xt+16.6)/2,6.75,"to operator",12,BLUE,"bold")
# how t is set
box(ax,7.95,2.15,4.45,3.75,fc="white",ec=BD,r=0.15,z=2)
tx(ax,10.17,5.5,"Fixed rule for t",11.5,INK,"bold")
for i in range(10):
    for j in range(4):
        hl=(i,j)==(1,0)
        ax.add_patch(Circle((8.55+i*0.36,3.95+j*0.3),0.1,fc=RED,zorder=3,ec=BLUE if hl else "none",lw=3))
tx(ax,10.17,3.45,"latest 500 true defects, sorted by score",9.5,MUT)
tx(ax,10.17,2.95,"t = 2nd-lowest score",11,INK,"bold")
tx(ax,10.17,2.5,"→ ≤ 1 % missed, 95 % confidence",9.5,INK)
box(ax,12.6,2.15,4.1,3.75,fc="white",ec=BD,r=0.15,z=2)
tx(ax,14.65,5.5,"t, recomputed every 14 days",11.5,INK,"bold")
tv=[0.071,0.085,0.055,0.031]; days=[84,98,112,126]
px=[13.25+i*0.95 for i in range(4)]; py=[2.95+(v/0.09)*1.75 for v in tv]
ax.plot(px,py,color=BLUE,lw=2.5,zorder=3,marker="o",ms=8)
for x,y,v,d in zip(px,py,tv,days):
    tx(ax,x,y+0.33,f"{v:.3f}",10,INK,"bold"); tx(ax,x,2.5,f"day {d}",8.5,MUT)
# OUTPUT
# released bin
box(ax,18.4,5.6,2.9,2.9,fc=LG,r=0.25,z=2); tx(ax,19.85,8.0,"Released",14,GREEN,"bold")
tx(ax,19.85,7.05,"22.7 %",26,GREEN,"bold"); tx(ax,19.85,6.2,"of false calls\noff the list",11.5,INK)
box(ax,21.6,5.6,2.9,2.9,fc="white",ec=BLUE,lw=2,r=0.25,z=2); tx(ax,23.05,8.0,"To operator",14,BLUE,"bold")
person(ax,22.6,6.3,0.9,c=BLUE); screen(ax,23.0,6.25,0.9,0.65)
tx(ax,23.05,5.85,"checks the rest",11.5,INK)
box(ax,18.4,2.15,6.1,3.1,fc="white",ec=BD,r=0.2,z=2)
tx(ax,21.45,4.75,"Unseen test half (38 days)",12.5,INK,"bold")
tx(ax,19.9,3.6,"1.29 %",24,RED,"bold"); tx(ax,19.9,2.75,"true defects missed",10,INK)
tx(ax,23.05,3.6,"5.3–9.4 %",20,MUT,"bold"); tx(ax,23.05,2.75,"paper [7], same data",10,MUT)
# feedback loop
arrow(ax,(23.05,1.75),(9.0,1.75),c=OR,lw=2.5,rad=0.0)
ax.plot([23.05,23.05],[2.15,1.75],color=OR,lw=2.5); 
tx(ax,16.0,1.2,"Operator verdicts + 10 % audit of released calls become labels → retrain + new t every 14 days",12.5,OR,"bold")
fig.savefig("sys_iso.png",dpi=200); plt.close(fig)
