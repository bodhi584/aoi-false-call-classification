exec(open(__file__.replace("draw_sys_deploy.py","draw_sys_iso.py")).read().split("# ---------- Figure A")[0])
import numpy as np
fig=plt.figure(figsize=(12.45,5.05),dpi=200); ax=fig.add_axes([0,0,1,1]); ax.set_xlim(0,24.9); ax.set_ylim(0,10.1); ax.axis("off")
# zones
box(ax,0.1,5.35,24.7,4.65,fc=GREY,r=0.4,z=0); tx(ax,0.45,9.6,"SHOP FLOOR",12,BLUE,"bold",ha="left")
box(ax,0.1,0.1,24.7,4.95,fc="#F8FAFC",ec=BD,r=0.4,z=0); tx(ax,0.45,4.65,"PLANT IT",12,BLUE,"bold",ha="left")
# conveyor
ax.add_patch(Rectangle((0.6,5.95),23.6,0.25,fc="#94A3B8",zorder=1))
for x in np.arange(0.8,24.2,0.6): ax.add_patch(Circle((x,5.9),0.08,fc="#64748B",zorder=2))
def station(x,label,w=3.0):
    box(ax,x,6.25,w,2.85,fc="white",ec=BD,r=0.2,z=2); tx(ax,x+w/2,8.75,label,12.5,INK,"bold")
station(0.6,"Reflow oven")
yy=np.linspace(6.6,8.1,40)
for i in range(3): ax.plot(1.35+i*0.75+0.15*np.sin(yy*6),yy,color=OR,lw=2.5,zorder=3)
station(4.4,"AOI")
ax.add_patch(Polygon([[5.55,8.35],[6.25,8.35],[6.05,7.9],[5.75,7.9]],fc=INK,zorder=3))
ax.add_patch(Polygon([[5.75,7.9],[6.05,7.9],[6.45,6.95],[5.35,6.95]],fc="#FDE68A",alpha=.85,zorder=3))
board(ax,5.4,6.5,1.0,0.45)
tx(ax,5.9,6.38,"",1)
station(14.6,"Review station")
person(ax,15.55,7.05,1.05,c=BLUE); screen(ax,16.15,7.05,1.05,0.8)
station(20.9,"Repair / next")
ax.add_patch(Polygon([[21.9,6.75],[22.25,7.1],[23.2,8.1],[23.0,8.3],[22.05,7.3]],fc="#64748B",zorder=3))
board(ax,21.7,6.5,1.0,0.45)
board(ax,3.72,6.25,0.55,0.35); board(ax,18.1,6.25,0.8,0.4); board(ax,19.3,6.25,0.8,0.4)
# edge PC
box(ax,9.0,7.3,3.9,1.8,fc=BLUE,r=0.18,z=3); tx(ax,10.95,8.6,"Edge PC",14,"white","bold"); tx(ax,10.95,7.95,"industrial PC, CPU only",10.5,"white"); tx(ax,10.95,7.55,"score + compare with t",10.5,"white")
arrow(ax,(7.45,8.2),(8.95,8.2),c=INK,lw=2.5); arrow(ax,(12.95,8.2),(14.55,8.2),c=INK,lw=2.5)
tx(ax,7.95,9.5,"call records",10.5,INK,"bold"); tx(ax,7.95,9.15,"export / IPC-CFX",9,MUT)
tx(ax,13.75,9.45,"only calls ≥ t",10.5,INK,"bold"); tx(ax,13.75,9.1,"22 % fewer",9,GREEN,"bold")
ax.add_patch(FancyArrowPatch((7.45,6.7),(14.55,6.7),arrowstyle="-|>",mutation_scale=14,color=RED,lw=1.8,ls="--",zorder=2))
tx(ax,11.0,6.43,"fail-safe: PC down → all calls to operator, as today",9.5,RED,"bold")
tx(ax,0.5,9.65,"",1)
# IT row
# MES cylinder
def cyl(x,y,w,h,fc):
    ax.add_patch(Rectangle((x,y),w,h,fc=fc,zorder=3)); ax.add_patch(Ellipse((x+w/2,y),w,0.5,fc=fc,zorder=3)); ax.add_patch(Ellipse((x+w/2,y+h),w,0.5,fc="#BAE6FD",ec=fc,lw=1.5,zorder=4))
cyl(15.0,1.3,2.2,1.9,"#0EA5E9"); tx(ax,16.1,2.15,"MES /\ntraceability",11,"white","bold")
tx(ax,16.1,0.5,"labels + model version per board",9.5,MUT)
arrow(ax,(16.1,6.2),(16.1,3.55),c=OR,lw=2.5); tx(ax,17.5,4.5,"verdicts +\n10 % audit",10.5,OR,"bold")
# training server rack
for i in range(3):
    box(ax,8.3,1.1+i*0.72,2.4,0.62,fc=INK,r=0.06,z=3); ax.add_patch(Circle((8.6,1.41+i*0.72),0.08,fc="#22C55E",zorder=4))
    for k in range(4): ax.add_patch(Rectangle((9.0+k*0.38,1.32+i*0.72),0.25,0.18,fc="#475569",zorder=4))
tx(ax,9.5,0.5,"plant server: retrain every 14 days",9.5,MUT)
arrow(ax,(14.8,2.2),(10.85,2.2),c=OR,lw=2.5); tx(ax,12.6,2.6,"labels",10.5,OR,"bold")
arrow(ax,(9.5,3.35),(9.5,7.25),c=OR,lw=2.5)
box(ax,3.9,3.55,5.1,0.85,fc="#FEF3C7",r=0.12,z=3); tx(ax,6.45,3.97,"new model + t, live after QE check",10.5,"#92400E","bold")
# result callout
box(ax,18.6,0.6,5.9,3.4,fc="white",ec=GREEN,lw=2,r=0.25,z=2)
tx(ax,21.55,3.45,"For the plant (test half)",12,INK,"bold")
tx(ax,21.55,2.55,"5,793 → 4,496 calls/day",15,INK,"bold")
tx(ax,21.55,1.65,"7.2 h review saved",19,GREEN,"bold")
tx(ax,21.55,0.95,"≈ 0.9 shift per day at 20 s per call",10,MUT)
fig.savefig("sys_deploy.png",dpi=200); plt.close(fig)
