import os, sys, json, pickle, importlib, numpy as np, pandas as pd
ROOT=os.path.abspath(os.path.join(os.path.dirname(__file__),".."))
sys.path.insert(0,os.path.join(ROOT,"scripts")); sys.path.insert(0,os.path.join(ROOT,"src"))
OUTFIG=os.environ.get("FIGDIR",os.path.join(ROOT,"figures_regenerated")); os.makedirs(OUTFIG,exist_ok=True)
"""Figs. 1-8 (schematic and design figures). Run: python scripts/make_figs_schematic.py"""

# ===== notebook cell 3
import os, pathlib
from figstyle import *
import numpy as np, matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Rectangle, Polygon
apply_figure_style(frame="none", font="DejaVu Sans", sizes=(9,8,7))

COL=dict(env='#4d7f72',sac='#1f6fb2',mpc='#d9822b',sup='#6a3d9a',log='#6b6b6b',fb='#b2182b',neutral='#f2f2f2')
def box(ax,x,y,w,h,txt,fc,ec=None,tc='white',fs=8,bold=False,alpha=1,ls='-'):
    p=FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.012,rounding_size=0.02",fc=fc,ec=ec or fc,lw=1.0,alpha=alpha,ls=ls)
    ax.add_patch(p); ax.text(x+w/2,y+h/2,txt,ha='center',va='center',color=tc,fontsize=fs,fontweight='bold' if bold else 'normal',wrap=True)
def arr(ax,p,q,c='#333333',ls='-',lw=1.1,rad=0,txt=None,tx=None,fs=7):
    a=FancyArrowPatch(p,q,arrowstyle='-|>',mutation_scale=9,color=c,lw=lw,ls=ls,connectionstyle=f"arc3,rad={rad}",shrinkA=2,shrinkB=2); ax.add_patch(a)
    if txt: ax.text(*(tx or ((p[0]+q[0])/2,(p[1]+q[1])/2)),txt,fontsize=fs,color=c,ha='center',va='center',bbox=dict(fc='white',ec='none',pad=0.5))
def save(fig,name):
    fig.savefig(f"{OUTFIG}/{name}.jpg",dpi=600,pil_kwargs={'quality':95}); plt.close(fig)

# ---------- Fig01 architecture
fig,ax=plt.subplots(figsize=(7.2,3.6)); ax.set_xlim(0,1); ax.set_ylim(0,1); ax.axis('off')
box(ax,0.01,0.38,0.15,0.26,"Robot + workcell\nsimulation\n(ROBOGUIDE V10)",COL['env'],bold=True)
box(ax,0.21,0.40,0.13,0.22,"State builder\nnormalise,\nvalidate, Eq. (1)",'#e8eef3',ec='#5a7a92',tc='black')
box(ax,0.39,0.62,0.15,0.24,"SAC policy\n$\\pi_\\theta(a\\mid s)$\nproposal $u^{SAC}$",COL['sac'],bold=True)
box(ax,0.39,0.16,0.15,0.30,"X-MPC\nN-step prediction\nEq. (14) s.t. limits,\nclearance $d_{min}\\geq d_{req}$",COL['mpc'],bold=True)
box(ax,0.60,0.30,0.15,0.36,"Supervisor\nEq. (16)\nstatus · residuals\nbounds · state age\ndeadline",COL['sup'],bold=True)
box(ax,0.81,0.50,0.17,0.18,"Accept: apply\nfirst command $u_{0|k}$",'#e9e2f0',ec=COL['sup'],tc='black')
box(ax,0.81,0.20,0.17,0.18,"Reject: validated hold /\ncontrolled deceleration",'#fbe3e3',ec=COL['fb'],tc='black')
box(ax,0.21,0.88,0.77,0.10,"Explanation logger: attribution · cost terms · active constraints · clearance/TTC · reason code · hashes",'#efefef',ec=COL['log'],tc='black')
arr(ax,(0.16,0.51),(0.21,0.51)); arr(ax,(0.34,0.56),(0.39,0.72)); arr(ax,(0.34,0.46),(0.39,0.33),txt='$q,\\dot q$, obstacles',tx=(0.30,0.33))
arr(ax,(0.465,0.62),(0.465,0.46),c=COL['sac'],txt='$u^{SAC}$',tx=(0.50,0.54)); arr(ax,(0.54,0.31),(0.60,0.42),c=COL['mpc'],txt='$U^\\star$, residuals',tx=(0.57,0.30))
arr(ax,(0.75,0.55),(0.81,0.59),c=COL['sup']); arr(ax,(0.75,0.40),(0.81,0.29),c=COL['fb'])
arr(ax,(0.895,0.20),(0.09,0.38),c=COL['fb'],ls='--',rad=-0.25); arr(ax,(0.98,0.59),(0.09,0.64),c='#333333',rad=0.35)
for xx in [0.27,0.465,0.675,0.89]: arr(ax,(xx,0.86 if xx!=0.465 else 0.86),(xx,0.88),c=COL['log'],lw=0.8)
ax.text(0.53,0.06,"command to robot interface (next state acquired)",fontsize=7,color='#333333',ha='center')
save(fig,"Fig01")

# ---------- Fig02 receding horizon
fig,ax=plt.subplots(figsize=(7.2,2.8)); set_frame(ax,'open')
t=np.arange(0,16); past=np.sin(t[:6]*0.35)*0.4
ax.plot(t[:6],past,'o-',color='#333333',ms=3,lw=1.2,label='executed')
for j,(k0,al) in enumerate([(5,1.0),(6,0.45)]):
    tt=np.arange(k0,k0+9); pr=np.sin(tt*0.35)*0.4+0.05*(tt-k0)*(1-j)*0.3
    ax.plot(tt,pr,'s--' if j==0 else 's:',color=COL['mpc'],alpha=al,ms=3,lw=1.1,label=f'prediction at k = {k0}' )
    ax.axvspan(k0,k0+8,ymin=0.06+0.06*j,ymax=0.1+0.06*j,color=COL['mpc'],alpha=0.35*al)
ax.annotate('apply only $u_{0\\mid k}$',xy=(5.5,np.sin(5.5*0.35)*0.4),xytext=(2.2,0.75),fontsize=7,arrowprops=dict(arrowstyle='->',lw=0.8))
ax.axhline(-0.55,color=COL['fb'],lw=1,ls='-'); ax.text(14.6,-0.62,'clearance limit $d_{req}$',fontsize=7,color=COL['fb'],ha='right',va='top')
ax.text(9,-0.98,'horizon N (k = 5)',fontsize=7,ha='center',color=COL['mpc']); ax.text(10,-0.82,'shifted horizon (k = 6)',fontsize=7,ha='center',color=COL['mpc'],alpha=0.7)
ax.axvline(5,color='grey',lw=0.6,ls=':'); ax.text(5,1.02,'now (k)',fontsize=7,ha='center')
ax.set_xlabel('control step'); ax.set_ylabel('predicted state (a.u.)'); ax.set_ylim(-1.05,1.1); ax.set_xlim(-0.5,15.5)
ax.legend(loc='upper right',fontsize=7,ncol=3); save(fig,"Fig02")

# ---------- Fig03 workcell
fig,ax=plt.subplots(figsize=(7.2,4.4)); ax.set_aspect('equal'); set_frame(ax,'boxed')
ax.add_patch(Rectangle((0,0),1500,1200,fc='#fafafa',ec='black',lw=1.2))
ax.add_patch(Circle((750,120),90,fc='#c9d6df',ec='#333333')); ax.text(750,120,'robot\nbase',ha='center',va='center',fontsize=7)
ax.add_patch(Circle((750,120),717,fc='none',ec='#5a7a92',ls='--',lw=0.9)); ax.text(1300,560,'nominal reach 717 mm',fontsize=7,color='#5a7a92',rotation=-58)
ax.add_patch(Rectangle((150,250),220,160,fc='#cfe3d6',ec=COL['env'])); ax.text(260,330,'source\nstation',ha='center',va='center',fontsize=7)
ax.add_patch(Rectangle((1130,780),220,160,fc='#cfe3d6',ec=COL['env'])); ax.text(1240,860,'destination\nstation',ha='center',va='center',fontsize=7)
for (cx,cy,r) in [(720,580,110),(1000,420,80)]:
    ax.add_patch(Circle((cx,cy),r+60,fc='none',ec=COL['fb'],ls=':',lw=0.9)); ax.add_patch(Rectangle((cx-r*0.8,cy-r*0.8),1.6*r,1.6*r,fc='#9e9e9e',ec='#333333'))
ax.text(720,580,'fixture A',ha='center',va='center',fontsize=7,color='white'); ax.text(1000,420,'fixture B',ha='center',va='center',fontsize=7,color='white')
ax.add_patch(Polygon([[150,700],[1350,640],[1350,760],[150,820]],fc=COL['sac'],alpha=0.10,ec=COL['sac'],ls='--'))
ax.add_patch(Circle((420,760),80,fc=COL['sac'],alpha=0.5,ec=COL['sac'])); ax.annotate('',xy=(640,750),xytext=(500,757),arrowprops=dict(arrowstyle='-|>',color=COL['sac']))
ax.text(420,880,'moving obstacle corridor',fontsize=7,color=COL['sac'],ha='left')
ax.plot([260,520,960,1240],[410,700,700,780],color=COL['mpc'],lw=1.6); ax.text(560,960,'planned TCP path (illustrative)',fontsize=7,color=COL['mpc'])
ax.text(860,250,'dotted: inflated\nclearance band',fontsize=7,color=COL['fb'])
ax.set_xlim(-30,1530); ax.set_ylim(-30,1230); ax.set_xlabel('x (mm)'); ax.set_ylabel('y (mm)')
ax.tick_params(direction='in',top=True,right=True); save(fig,"Fig03")

# ---------- Fig04 link-wise clearance
fig,ax=plt.subplots(figsize=(7.2,3.4)); ax.set_aspect('equal'); ax.axis('off')
j=np.array([[0,0],[0.35,0.55],[0.95,0.75],[1.35,0.55]])
for a_,b_ in zip(j[:-1],j[1:]):
    ax.plot(*zip(a_,b_),color='#5a7a92',lw=14,solid_capstyle='round',alpha=0.55); ax.plot(*zip(a_,b_),color='#333333',lw=1)
ax.plot(*j.T,'o',color='black',ms=4); ax.text(1.38,0.48,'TCP',fontsize=7,ha='left')
obs=np.array([0.70,1.12]); ax.add_patch(Circle(obs,0.18,fc='#9e9e9e',ec='#333333')); ax.text(*obs,'obstacle',ha='center',va='center',fontsize=7,color='white')
# closest points
p_link=np.array([0.66,0.69]); ax.plot([p_link[0],obs[0]],[p_link[1]+0.06,obs[1]-0.18],color=COL['fb'],lw=1.4)
ax.text(0.47,0.92,'link-wise $d_{min}$\n(forearm, binding)',fontsize=7,color=COL['fb'],ha='right')
ax.plot([j[-1][0],obs[0]+0.13],[j[-1][1],obs[1]-0.13],color='#333333',ls='--',lw=1)
ax.text(1.20,0.95,'TCP-only distance\n(overstates margin)',fontsize=7,ha='left')
ax.text(0.05,-0.12,'base',fontsize=7); ax.text(0.15,0.35,'link 1',fontsize=7,color='#5a7a92'); ax.text(0.60,0.56,'link 2 (forearm)',fontsize=7,color='#5a7a92'); ax.text(1.05,0.53,'tool',fontsize=7,color='#5a7a92')
ax.set_xlim(-0.1,1.9); ax.set_ylim(-0.2,1.35); save(fig,"Fig04")

# ---------- Fig05 supervisor flowchart
fig,ax=plt.subplots(figsize=(7.2,3.3)); ax.set_xlim(0,1); ax.set_ylim(0,1); ax.axis('off')
conds=["solver status\naccepted?","residuals\n≤ ε_g?","command within\nbounds?","state age\n≤ τ_max?","solve time\n≤ deadline?"]
codes=["INFEASIBLE","RESIDUAL","BOUND","STALE","DEADLINE"]
box(ax,0.005,0.55,0.11,0.2,"MPC\nsolution",COL['mpc'],bold=True)
xs=np.linspace(0.15,0.75,5)
for i,(c,cd) in enumerate(zip(conds,codes)):
    d=Polygon([[xs[i]+0.055,0.80],[xs[i]+0.11,0.65],[xs[i]+0.055,0.50],[xs[i],0.65]],fc='#e9e2f0',ec=COL['sup']); ax.add_patch(d)
    ax.text(xs[i]+0.055,0.65,c,ha='center',va='center',fontsize=6.6)
    arr(ax,(xs[i]+0.055,0.50),(xs[i]+0.055,0.30),c=COL['fb'],txt='no',tx=(xs[i]+0.075,0.40))
    box(ax,xs[i]+0.005,0.17,0.10,0.12,cd,'#fbe3e3',ec=COL['fb'],tc='black',fs=6.6)
    if i<4: arr(ax,(xs[i]+0.11,0.65),(xs[i+1],0.65),c=COL['sup'],txt='yes',tx=(xs[i]+0.125,0.71))
arr(ax,(0.115,0.65),(0.15,0.65))
box(ax,0.88,0.55,0.115,0.2,"ACCEPT\napply $u_{0|k}$",COL['sup'],bold=True); arr(ax,(0.86,0.65),(0.88,0.65),c=COL['sup'],txt='yes',tx=(0.87,0.71))
ax.plot([0.205,0.805],[0.10,0.10],color=COL['fb'],lw=1)
for x in xs+0.055: ax.plot([x,x],[0.17,0.10],color=COL['fb'],lw=1)
box(ax,0.84,0.02,0.155,0.14,"REJECT: log reason,\nvalidated hold /\ndeceleration",'#fbe3e3',ec=COL['fb'],tc='black',fs=6.6)
arr(ax,(0.805,0.10),(0.84,0.09),c=COL['fb'])
save(fig,"Fig05")

# ---------- Fig06 workflow swimlane
fig,ax=plt.subplots(figsize=(7.2,3.6)); ax.set_xlim(0,1); ax.set_ylim(0,1); ax.axis('off')
lanes=[("Verification",COL['env']),("Training",COL['sac']),("Frozen evaluation",COL['mpc']),("Analysis",COL['sup'])]
for i,(n,c) in enumerate(lanes):
    y=0.77-i*0.24; ax.add_patch(Rectangle((0,y),1,0.22,fc=c,alpha=0.07,ec='none')); ax.text(0.01,y+0.11,n,rotation=90,va='center',ha='left',fontsize=7.5,color=c,fontweight='bold')
steps=[(0,["Build cell +\ngeometry","Interface\nqualification","Model\ncalibration"]),(1,["Curriculum\nC0–C5","Seed-level\ndiagnostics","Checkpoint\nfreeze (hash)"]),
       (2,["Scenario\nseeds S1–S8","Matched runs\nM1–M5","Immutable\nraw logs"]),(3,["Log\nvalidation","Metrics +\nstatistics","Tables +\nfigures"])]
for lane,items in steps:
    y=0.77-lane*0.24+0.04
    for k,t_ in enumerate(items):
        x=0.08+lane*0.03+k*0.30; box(ax,x,y,0.2,0.14,t_,'white',ec=lanes[lane][1],tc='black',fs=7)
        if k<2: arr(ax,(x+0.2,y+0.07),(x+0.30,y+0.07),c=lanes[lane][1])
    if lane<3: 
        xe=0.08+lane*0.03+2*0.30+0.1; xs_=0.08+(lane+1)*0.03+0.1
        arr(ax,(xe,y),(xs_,y-0.10),c='#333333',rad=0.15)
        ax.add_patch(Polygon([[xe+0.015,y-0.03],[xe+0.03,y-0.045],[xe+0.015,y-0.06],[xe,y-0.045]],fc='#fbe3e3',ec=COL['fb']))
ax.text(0.98,0.005,'diamonds: release gates (failed check stops the pipeline)',fontsize=6.6,ha='right',color=COL['fb'])
save(fig,"Fig06")

# ---------- Fig07 curriculum + coverage
fig,(a1,a2)=plt.subplots(1,2,figsize=(7.2,3.0),gridspec_kw=dict(width_ratios=[1,1.25],wspace=0.45))
stg=['C0','C1','C2','C3','C4','C5']; adds=['free space','+1 static','+2 static','+1 moving','+2 moving','+payload,\ntarget']
for i,(s_,ad) in enumerate(zip(stg,adds)):
    a1.add_patch(Rectangle((i,0),0.86,i+1,fc=COL['sac'],alpha=0.25+0.12*i,ec=COL['sac'])); a1.text(i+0.43,i+1.15,ad,fontsize=6.6,ha='center',va='bottom',rotation=0)
a1.set_xlim(-0.2,6.1); a1.set_ylim(0,8.2); a1.set_xticks(np.arange(6)+0.43); a1.set_xticklabels(stg); a1.set_yticks([]); a1.set_ylabel('stage order (not performance)')
set_frame(a1,'open'); a1.spines['left'].set_visible(False); panel_letter(a1,'a',dx=-0.08)
fac=['static obs.','moving obs.','target offset','payload var.','held out']
M=np.array([[0,0,0,0,0],[1,0,0,0,0],[2,0,0,0,0],[0,1,0,0,0],[0,2,0,0,0],[1,1,1,0,0],[1,1,0,1,0],[1,1,1,0,1]])
cm=plt.cm.Blues
for r in range(8):
    for c_ in range(5):
        v=M[r,c_]; a2.add_patch(Rectangle((c_,7-r),0.95,0.92,fc=cm(0.15+0.35*v) if v else 'white',ec='#999999',lw=0.5,hatch='////' if r==7 else None))
        if v: a2.text(c_+0.47,7-r+0.46,str(v) if c_<2 else '✓',ha='center',va='center',fontsize=7,color='white' if v>1 else 'black')
a2.set_xlim(0,5); a2.set_ylim(0,8); a2.set_xticks(np.arange(5)+0.47); a2.set_xticklabels(fac,rotation=30,ha='right'); a2.set_yticks(np.arange(8)+0.46); a2.set_yticklabels([f'S{8-i}' for i in range(8)])
set_frame(a2,'none'); a2.tick_params(length=0); panel_letter(a2,'b',dx=-0.12)
save(fig,"Fig07")

# ---------- Fig08 matched design
fig,ax=plt.subplots(figsize=(7.2,2.8)); ax.set_xlim(0,1); ax.set_ylim(0,1); ax.axis('off')
box(ax,0.01,0.35,0.16,0.3,"Scenario seed\n(S, i)\nfixes $q_0$, target,\nobstacle paths",'#e8eef3',ec='#5a7a92',tc='black',fs=7)
cs=['#7f7f7f','#9e9ac8','#d9822b','#1f6fb2','#6a3d9a']; nm=['M1 taught','M2 RRT*','M3 MPC-only','M4 SAC-only','M5 SAC–X-MPC']
for i,(c,n) in enumerate(zip(cs,nm)):
    y=0.82-i*0.17; box(ax,0.30,y,0.18,0.12,n,c,fs=7); arr(ax,(0.17,0.5),(0.30,y+0.06),c='#555555',lw=0.8)
    box(ax,0.58,y,0.16,0.12,f"outcome $Y_{{{i+1},S,i}}$",'white',ec=c,tc='black',fs=7); arr(ax,(0.48,y+0.06),(0.58,y+0.06),c=c,lw=0.9)
for i in range(4):
    y=0.82-i*0.17; ax.annotate('',xy=(0.77,0.82-4*0.17+0.06),xytext=(0.77,y+0.06),arrowprops=dict(arrowstyle='-',lw=0.6,color='#999999',connectionstyle='bar,fraction=%.2f'%(0.08+0.05*i)))
box(ax,0.84,0.30,0.155,0.4,"within-seed\ndifferences\n$Y_{5}-Y_{m}$\n→ McNemar,\nWilcoxon,\nmixed model",'#efefef',ec=COL['log'],tc='black',fs=7)
save(fig,"Fig08")
print(sorted(os.listdir(OUTFIG)))
# ===== notebook cell 5
import os, pathlib
from figstyle import *
import numpy as np, matplotlib.pyplot as plt, shutil
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Rectangle, Polygon

apply_figure_style(frame="none", font="DejaVu Sans", sizes=(9,8,7))
COL=dict(env='#4d7f72',sac='#1f6fb2',mpc='#d9822b',sup='#6a3d9a',log='#6b6b6b',fb='#b2182b')
def box(ax,x,y,w,h,txt,fc,ec=None,tc='white',fs=7.2,bold=False,ls='-',title=None):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0,rounding_size=0.015",fc=fc,ec=ec or fc,lw=1.0,ls=ls))
    if title:
        ax.text(x+w/2,y+h-2.2,title,ha='center',va='top',color=tc,fontsize=fs+0.3,fontweight='bold')
        ax.text(x+w/2,y+(h-4.5)/2,txt,ha='center',va='center',color=tc,fontsize=fs,linespacing=1.25)
    else:
        ax.text(x+w/2,y+h/2,txt,ha='center',va='center',color=tc,fontsize=fs,fontweight='bold' if bold else 'normal',linespacing=1.25)
def arr(ax,p,q,c='#333333',ls='-',lw=1.1):
    ax.add_patch(FancyArrowPatch(p,q,arrowstyle='-|>',mutation_scale=9,color=c,lw=lw,ls=ls,shrinkA=1,shrinkB=1))
def poly_arrow(ax,pts,c,ls='-',lw=1.0):
    pts=np.array(pts); ax.plot(pts[:-1,0],pts[:-1,1],color=c,ls=ls,lw=lw); ax.plot(pts[-2:,0],pts[-2:,1],color=c,ls=ls,lw=lw); arr(ax,pts[-2],pts[-1],c=c,lw=lw)
def save(fig,name):
    fig.savefig(f"{OUTFIG}/{name}.jpg",dpi=600,pil_kwargs={'quality':95})
    f=render_check(fig,final_width_in=7.2,min_pt=6.5); print(name,{k:v for k,v in f.items() if v}); plt.close(fig)

# Fig01
fig,ax=plt.subplots(figsize=(7.2,4.0)); ax.set_xlim(0,100); ax.set_ylim(0,58); ax.axis('off')
box(ax,0,20,15,16,"(ROBOGUIDE V10)",COL['env'],title="Robot +\nworkcell",fs=6.8)
box(ax,19,21,13,14,"normalise,\nvalidate,\nEq. (1)",'#e8eef3',ec='#5a7a92',tc='black',title="State\nbuilder",fs=6.8)
box(ax,37,31,19,13,"$\\pi_\\theta(a\\mid s)$\nproposal $u^{SAC}$",COL['sac'],title="SAC policy")
box(ax,37,7,19,18,"N-step prediction\nEq. (14) with limits\nand $d_{\\min}\\geq d_{req}$",COL['mpc'],title="X-MPC")
box(ax,61,12,14,27,"Eq. (16)\nstatus\nresiduals\nbounds\nstate age\ndeadline",COL['sup'],title="Supervisor")
box(ax,80,29,20,10,"ACCEPT\napply $u_{0\\mid k}$",'#e9e2f0',ec=COL['sup'],tc='black')
box(ax,80,12,20,10,"REJECT\nvalidated hold or\ndeceleration",'#fbe3e3',ec=COL['fb'],tc='black')
box(ax,19,50,81,7,"Explanation logger: attribution · cost terms · active constraints · clearance and TTC · reason codes · hashes",'#efefef',ec=COL['log'],tc='black',fs=6.8)
arr(ax,(15,28),(19,28)); arr(ax,(32,31),(37,37)); arr(ax,(32,25),(37,17))
arr(ax,(46.5,31),(46.5,25),c=COL['sac']); ax.text(47.5,28,'$u^{SAC}$',fontsize=7,color=COL['sac'],va='center')
arr(ax,(56,16),(61,20),c=COL['mpc']); ax.text(56.5,11.5,'$U^\\star$, residuals',fontsize=6.8,color=COL['mpc'])
arr(ax,(75,31),(80,33),c=COL['sup']); arr(ax,(75,20),(80,18),c=COL['fb'])
poly_arrow(ax,[(90,12),(90,3),(7.5,3),(7.5,20)],COL['fb'],ls='--')
poly_arrow(ax,[(90,39),(90,46),(7.5,46),(7.5,36)],'#333333')
ax.text(50,0.2,'dashed: fallback request replaces a rejected command; the raw SAC action never bypasses X-MPC',fontsize=6.8,color=COL['fb'],ha='center',va='bottom')
ax.text(52,46.8,'accepted command → robot interface → next state',fontsize=6.8,color='#333333',ha='center',va='bottom')
for xx,y0 in [(25.5,35),(46.5,44),(68,39)]: arr(ax,(xx,y0),(xx,y0+3.2) if xx!=25.5 else (xx,45.5),c=COL['log'],lw=0.7)
save(fig,"Fig01")

# Fig02
fig,ax=plt.subplots(figsize=(7.2,2.8)); set_frame(ax,'open')
t=np.arange(0,16)
ax.plot(t[:6],np.sin(t[:6]*0.35)*0.4,'o-',color='#333333',ms=3,lw=1.2,label='executed')
for j,(k0,al,ls) in enumerate([(5,1.0,'s--'),(6,0.5,'s:')]):
    tt=np.arange(k0,k0+9); ax.plot(tt,np.sin(tt*0.35)*0.4-0.02*(tt-k0)*j,ls,color=COL['mpc'],alpha=al,ms=3,lw=1.1,label=f'prediction at k = {k0}')
    yb=-0.95+0.13*j; ax.add_patch(Rectangle((k0,yb),8,0.08,color=COL['mpc'],alpha=0.45*al)); ax.text(k0+8.2,yb+0.04,f'horizon at k = {k0} (N = 8)',fontsize=7,va='center',color='#a85a10')
ax.annotate('apply only $u_{0\\mid k}$',xy=(5.5,np.sin(5.5*0.35)*0.4),xytext=(1.6,0.8),fontsize=7,arrowprops=dict(arrowstyle='->',lw=0.8))
ax.axhline(-0.55,color=COL['fb'],lw=1); ax.text(0,-0.5,'constraint limit (e.g. $d_{req}$)',fontsize=7,color=COL['fb'],va='bottom')
ax.axvline(5,color='grey',lw=0.6,ls=':'); ax.text(5.1,1.0,'now (k)',fontsize=7)
ax.set_xlabel('control step'); ax.set_ylabel('predicted state (a.u.)'); ax.set_ylim(-1.0,1.12); ax.set_xlim(-0.5,19.5); ax.set_xticks(range(0,16,2))
ax.legend(loc='upper right',fontsize=7); save(fig,"Fig02")

# Fig03
fig,ax=plt.subplots(figsize=(7.2,4.6)); ax.set_aspect('equal'); set_frame(ax,'boxed')
ax.add_patch(Rectangle((0,0),1500,1200,fc='#fafafa',ec='black',lw=1.2))
ax.add_patch(Circle((750,120),90,fc='#c9d6df',ec='#333333')); ax.text(750,120,'robot\nbase',ha='center',va='center',fontsize=7)
ax.add_patch(Circle((750,120),717,fc='none',ec='#5a7a92',ls='--',lw=0.9)); ax.text(1110,40,'nominal reach\n717 mm (verify)',fontsize=7,color='#3d5a6c')
ax.add_patch(Rectangle((150,250),220,160,fc='#cfe3d6',ec=COL['env'])); ax.text(260,330,'source\nstation',ha='center',va='center',fontsize=7)
ax.add_patch(Rectangle((1130,880),240,160,fc='#cfe3d6',ec=COL['env'])); ax.text(1250,960,'destination\nstation',ha='center',va='center',fontsize=7)
for (cx,cy,r,nm) in [(720,540,110,'fixture A'),(1080,420,90,'fixture B')]:
    ax.add_patch(Circle((cx,cy),r*1.414+50,fc='none',ec=COL['fb'],ls=':',lw=0.9)); ax.add_patch(Rectangle((cx-r,cy-r),2*r,2*r,fc='#6e6e6e',ec='#333333'))
    ax.text(cx,cy,nm,ha='center',va='center',fontsize=7,color='white')
ax.add_patch(Polygon([[150,700],[1350,650],[1350,790],[150,840]],fc=COL['sac'],alpha=0.10,ec=COL['sac'],ls='--'))
ax.add_patch(Circle((400,775),65,fc=COL['sac'],alpha=0.55,ec=COL['sac'])); ax.annotate('',xy=(620,762),xytext=(475,770),arrowprops=dict(arrowstyle='-|>',color=COL['sac']))
ax.text(160,880,'moving-obstacle corridor',fontsize=7,color=COL['sac'])
ax.plot([260,520,980,1250],[410,820,820,880],color=COL['mpc'],lw=1.6); ax.text(520,1080,'illustrative TCP path',fontsize=7,color='#a85a10')
ax.annotate('',xy=(700,825),xytext=(640,1065),arrowprops=dict(arrowstyle='->',color=COL['mpc'],lw=0.7))
ax.text(1200,190,'dotted: inflated\nclearance band',fontsize=7,color=COL['fb'],ha='center')
ax.set_xlim(-30,1530); ax.set_ylim(-30,1230); ax.set_xlabel('x (mm)'); ax.set_ylabel('y (mm)')
ax.tick_params(direction='in',top=True,right=True); save(fig,"Fig03")

# Fig04
fig,ax=plt.subplots(figsize=(7.2,3.6)); ax.set_aspect('equal'); ax.axis('off')
j=np.array([[0,0],[0.35,0.55],[1.0,0.80],[1.45,0.55]]); R=0.05
for a_,b_ in zip(j[:-1],j[1:]):
    ax.plot(*zip(a_,b_),color='#5a7a92',lw=14,solid_capstyle='round',alpha=0.5); ax.plot(*zip(a_,b_),color='#333333',lw=1)
ax.plot(*j.T,'o',color='black',ms=4)
obs=np.array([0.62,1.22]); ro=0.17; ax.add_patch(Circle(obs,ro,fc='#6e6e6e',ec='#333333')); ax.text(*obs,'obstacle',ha='center',va='center',fontsize=7,color='white')
a_,b_=j[1],j[2]; tt=np.clip(np.dot(obs-a_,b_-a_)/np.dot(b_-a_,b_-a_),0,1); cp=a_+tt*(b_-a_); n=(obs-cp)/np.linalg.norm(obs-cp)
p1=cp+n*R*1.6; p2=obs-n*ro; ax.plot(*zip(p1,p2),color=COL['fb'],lw=1.8); ax.text(p1[0]-0.05,(p1[1]+p2[1])/2,'link-wise $d_{\\min}$\n(forearm: binding pair)',fontsize=7,color=COL['fb'],ha='right',va='center')
tcp=j[-1]; n2=(obs-tcp)/np.linalg.norm(obs-tcp); q2=obs-n2*ro
ax.plot(*zip(tcp,q2),color='#333333',ls='--',lw=1); ax.text(1.22,1.05,'TCP-only distance\n(overstates the margin)',fontsize=7,ha='left')
for txt,pos in [('base',(0.04,-0.08)),('link 1',(-0.02,0.33)),('link 2 (forearm)',(0.55,0.50)),('tool',(1.30,0.76)),('TCP',(1.52,0.5))]: ax.text(*pos,txt,fontsize=7,color='#333333' if txt in('base','TCP') else '#3d5a6c')
ax.set_xlim(-0.6,2.0); ax.set_ylim(-0.15,1.45); save(fig,"Fig04")

# Fig05
fig,ax=plt.subplots(figsize=(7.2,3.4)); ax.set_xlim(0,100); ax.set_ylim(0,48); ax.axis('off')
conds=["solver\nstatus OK?","residuals\n≤ $\\epsilon_g$?","command\nin bounds?","state age\n≤ $\\tau_{max}$?","solve time\n≤ deadline?"]
codes=["INFEASIBLE","RESIDUAL","BOUND","STALE","DEADLINE"]
box(ax,0,26,9,10,"MPC\nsolution",COL['mpc'],bold=True)
xs=np.arange(5)*15.5+12
for i,(c,cd) in enumerate(zip(conds,codes)):
    ax.add_patch(Polygon([[xs[i]+6.5,40],[xs[i]+13,31],[xs[i]+6.5,22],[xs[i],31]],fc='#e9e2f0',ec=COL['sup']))
    ax.text(xs[i]+6.5,31,c,ha='center',va='center',fontsize=6.6,linespacing=1.15)
    arr(ax,(xs[i]+6.5,22),(xs[i]+6.5,15),c=COL['fb']); ax.text(xs[i]+7.3,18.5,'no',fontsize=7,color=COL['fb'])
    box(ax,xs[i]+0.5,9,12,6,cd,'#fbe3e3',ec=COL['fb'],tc='black',fs=6.6)
    ax.plot([xs[i]+6.5,xs[i]+6.5],[9,5],color=COL['fb'],lw=1)
    if i<4: arr(ax,(xs[i]+13,31),(xs[i+1],31),c=COL['sup']); ax.text(xs[i]+13.2,33,'yes',fontsize=7,color=COL['sup'])
arr(ax,(9,31),(12,31))
ax.text(xs[4]+13.2,33,'yes',fontsize=7,color=COL['sup']); arr(ax,(xs[4]+13,31),(88,31),c=COL['sup'])
box(ax,88,26,12,10,"ACCEPT\napply $u_{0\\mid k}$",COL['sup'],bold=True)
ax.plot([xs[0]+6.5,xs[4]+6.5],[5,5],color=COL['fb'],lw=1); arr(ax,(xs[4]+6.5,5),(88,5),c=COL['fb'])
box(ax,88,0.5,12,9,"REJECT\nlog reason,\nhold or\ndecelerate",'#fbe3e3',ec=COL['fb'],tc='black',fs=6.6)
save(fig,"Fig05")

# Fig06
fig,ax=plt.subplots(figsize=(7.2,3.9)); ax.set_xlim(0,100); ax.set_ylim(0,53); ax.axis('off')
lanes=[("Verification",COL['env']),("Training",COL['sac']),("Frozen\nevaluation",COL['mpc']),("Analysis",COL['sup'])]
steps=[["Build cell and\ncollision geometry","Interface\nqualification","Prediction-model\ncalibration"],["Curriculum\nC0–C5","Seed-level\ndiagnostics","Checkpoint\nfreeze (hash)"],
       ["Scenario seeds\nS1–S8","Matched runs\nM1–M5","Immutable\nraw logs"],["Log\nvalidation","Metrics and\nstatistics","Tables and\nfigures"]]
for i,((n,c),items) in enumerate(zip(lanes,steps)):
    y=40-i*12.5; ax.add_patch(Rectangle((0,y),100,11.5,fc=c,alpha=0.08,ec='none')); ax.text(1,y+5.75,n,va='center',ha='left',fontsize=7.2,color=c,fontweight='bold')
    for k,t_ in enumerate(items):
        x=16+k*24; box(ax,x,y+1.5,17,8.5,t_,'white',ec=c,tc='black',fs=6.8)
        if k<2: arr(ax,(x+17,y+5.75),(x+24,y+5.75),c=c)
    if i<3:
        gx=88; arr(ax,(16+2*24+17,y+5.75),(gx-2,y+5.75),c=c)
        ax.add_patch(Polygon([[gx,y+7.5],[gx+2,y+5.75],[gx,y+4],[gx-2,y+5.75]],fc='#fbe3e3',ec=COL['fb']))
        poly_arrow(ax,[(gx,y+4),(gx,y+0.6),(24.5,y+0.6),(24.5,y-1.5)],'#333333',lw=0.9)
ax.text(99,0.2,'diamonds: release gates; a failed check stops the pipeline',fontsize=6.8,ha='right',va='bottom',color=COL['fb'])
save(fig,"Fig06")

# Fig08
fig,ax=plt.subplots(figsize=(7.2,3.0)); ax.set_xlim(0,100); ax.set_ylim(0,42); ax.axis('off')
box(ax,0,14,17,14,"Scenario seed (S, i)\nfixes $q_0$, target\nand obstacle paths",'#e8eef3',ec='#5a7a92',tc='black',fs=7)
cs=['#7f7f7f','#8073ac','#d9822b','#1f6fb2','#6a3d9a']; nm=['M1 taught','M2 RRT*','M3 MPC-only','M4 SAC-only','M5 SAC–X-MPC']
for i,(c,n) in enumerate(zip(cs,nm)):
    y=34-i*8; box(ax,27,y,18,6,n,c,fs=7); arr(ax,(17,21),(27,y+3),c='#555555',lw=0.8)
    box(ax,53,y,16,6,f"outcome $Y_{{{i+1}}}(S,i)$",'white',ec=c,tc='black',fs=7); arr(ax,(45,y+3),(53,y+3),c=c,lw=0.9)
ax.plot([71,73,73,71],[37,37,5,5],color='#555555',lw=0.9); arr(ax,(73,21),(78,21),c='#555555')
box(ax,78,11,22,20,"within-seed\ndifferences\n$Y_5-Y_m$, m = 1…4\n→ McNemar, Wilcoxon,\nmixed-effects model",'#efefef',ec=COL['log'],tc='black',fs=7)
save(fig,"Fig08")
# ===== notebook cell 19
import os, pathlib
from figstyle import *
import numpy as np, matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Rectangle, Polygon
apply_figure_style(frame="none", font="DejaVu Sans", sizes=(9,8,7))
COL=dict(env='#4d7f72',sac='#1f6fb2',mpc='#d9822b',sup='#6a3d9a',log='#6b6b6b',fb='#b2182b')
def box(ax,x,y,w,h,txt,fc,ec=None,tc='white',fs=7.2,bold=False,title=None):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0,rounding_size=0.015",fc=fc,ec=ec or fc,lw=1.0))
    if title:
        ax.text(x+w/2,y+h-1.5,title,ha='center',va='top',color=tc,fontsize=fs+0.3,fontweight='bold',linespacing=1.15)
        ax.text(x+w/2,y+1.5,txt,ha='center',va='bottom',color=tc,fontsize=fs,linespacing=1.25)
    else:
        ax.text(x+w/2,y+h/2,txt,ha='center',va='center',color=tc,fontsize=fs,fontweight='bold' if bold else 'normal',linespacing=1.25)
def arr(ax,p,q,c='#333333',ls='-',lw=1.1):
    ax.add_patch(FancyArrowPatch(p,q,arrowstyle='-|>',mutation_scale=9,color=c,lw=lw,ls=ls,shrinkA=1,shrinkB=1))
def poly_arrow(ax,pts,c,ls='-',lw=1.0):
    pts=np.array(pts); ax.plot(pts[:,0],pts[:,1],color=c,ls=ls,lw=lw); arr(ax,pts[-2],pts[-1],c=c,lw=lw)
def save(fig,name):
    fig.savefig(f"{OUTFIG}/{name}.jpg",dpi=600,pil_kwargs={'quality':95}); f=render_check(fig,final_width_in=7.2,min_pt=6.5); print(name,{k:v for k,v in f.items() if v}); plt.close(fig)
fig,ax=plt.subplots(figsize=(7.2,4.0)); ax.set_xlim(0,100); ax.set_ylim(0,58); ax.axis('off')
box(ax,0,18,15,20,"(ROBOGUIDE V10)",COL['env'],title="Robot +\nworkcell",fs=6.8)
box(ax,19,18,13,20,"normalise,\nvalidate,\nEq. (1)",'#e8eef3',ec='#5a7a92',tc='black',title="State\nbuilder",fs=6.8)
box(ax,37,31,19,13,"$\\pi_\\theta(a\\mid s)$\nproposal $u^{SAC}$",COL['sac'],title="SAC policy")
box(ax,37,7,19,18,"N-step prediction\nEq. (14) with limits\nand $d_{\\min}\\geq d_{req}$",COL['mpc'],title="X-MPC")
box(ax,61,12,14,27,"Eq. (16)\nstatus\nresiduals\nbounds\nstate age\ndeadline",COL['sup'],title="Supervisor")
box(ax,80,29,20,10,"ACCEPT\napply $u_{0\\mid k}$",'#e9e2f0',ec=COL['sup'],tc='black')
box(ax,80,12,20,10,"REJECT\nvalidated hold or\ndeceleration",'#fbe3e3',ec=COL['fb'],tc='black')
box(ax,19,50,81,7,"Explanation logger: attribution · cost terms · active constraints · clearance and TTC · reason codes · hashes",'#efefef',ec=COL['log'],tc='black',fs=6.8)
arr(ax,(15,28),(19,28)); arr(ax,(32,31),(37,37)); arr(ax,(32,25),(37,17))
arr(ax,(46.5,31),(46.5,25),c=COL['sac']); ax.text(47.5,28,'$u^{SAC}$',fontsize=7,color=COL['sac'],va='center')
arr(ax,(56,16),(61,20),c=COL['mpc']); ax.text(56.5,11.5,'$U^\\star$, residuals',fontsize=6.8,color='#a85a10')
arr(ax,(75,31),(80,33),c=COL['sup']); arr(ax,(75,20),(80,18),c=COL['fb'])
poly_arrow(ax,[(90,12),(90,3),(7.5,3),(7.5,18)],COL['fb'],ls='--')
poly_arrow(ax,[(90,39),(90,46),(7.5,46),(7.5,38)],'#333333')
ax.text(50,0.2,'dashed: fallback request replaces a rejected command; the raw SAC action never bypasses X-MPC',fontsize=6.8,color=COL['fb'],ha='center',va='bottom')
ax.text(52,46.8,'accepted command → robot interface → next state',fontsize=6.8,color='#333333',ha='center',va='bottom')
for xx,y0,y1 in [(25.5,38,45.5),(46.5,44,46),(68,39,45.5)]: arr(ax,(xx,y0),(xx,y1),c=COL['log'],lw=0.7)
save(fig,"Fig01")
fig,ax=plt.subplots(figsize=(7.2,3.6)); ax.set_aspect('equal'); ax.axis('off')
j=np.array([[0,0],[0.35,0.55],[1.0,0.80],[1.45,0.55]]); R=0.05
for a_,b_ in zip(j[:-1],j[1:]):
    ax.plot(*zip(a_,b_),color='#5a7a92',lw=14,solid_capstyle='round',alpha=0.5); ax.plot(*zip(a_,b_),color='#333333',lw=1)
ax.plot(*j.T,'o',color='black',ms=4)
obs=np.array([0.62,1.22]); ro=0.17; ax.add_patch(Circle(obs,ro,fc='#6e6e6e',ec='#333333')); ax.text(*obs,'obstacle',ha='center',va='center',fontsize=7,color='white')
a_,b_=j[1],j[2]; tt=np.clip(np.dot(obs-a_,b_-a_)/np.dot(b_-a_,b_-a_),0,1); cp=a_+tt*(b_-a_); n=(obs-cp)/np.linalg.norm(obs-cp)
p1=cp+n*R*1.6; p2=obs-n*ro; ax.plot(*zip(p1,p2),color=COL['fb'],lw=1.8); ax.text(p1[0]-0.14,(p1[1]+p2[1])/2,'link-wise $d_{\\min}$\n(forearm: binding pair)',fontsize=7,color=COL['fb'],ha='right',va='center')
tcp=j[-1]; n2=(obs-tcp)/np.linalg.norm(obs-tcp); q2=obs-n2*ro
ax.plot(*zip(tcp,q2),color='#333333',ls='--',lw=1); ax.text(1.22,1.05,'TCP-only distance\n(overstates the margin)',fontsize=7,ha='left')
for txt,pos in [('base',(0.04,-0.08)),('link 1',(-0.02,0.33)),('link 2 (forearm)',(0.55,0.50)),('tool',(1.30,0.76)),('TCP',(1.52,0.5))]: ax.text(*pos,txt,fontsize=7,color='#333333' if txt in('base','TCP') else '#3d5a6c')
ax.set_xlim(-0.6,2.0); ax.set_ylim(-0.15,1.45); save(fig,"Fig04")
fig,ax=plt.subplots(figsize=(7.2,3.4)); ax.set_xlim(0,100); ax.set_ylim(0,48); ax.axis('off')
conds=["solver\nstatus OK?","residuals\n≤ $\\epsilon_g$?","command\nin bounds?","state age\n≤ $\\tau_{max}$?","solve time\n≤ deadline?"]
codes=["INFEASIBLE","RESIDUAL","BOUND","STALE","DEADLINE"]
box(ax,0,26,9,10,"MPC\nsolution",COL['mpc'],bold=True)
xs=np.arange(5)*15+11.5
for i,(c,cd) in enumerate(zip(conds,codes)):
    ax.add_patch(Polygon([[xs[i]+6.5,40],[xs[i]+13,31],[xs[i]+6.5,22],[xs[i],31]],fc='#e9e2f0',ec=COL['sup']))
    ax.text(xs[i]+6.5,31,c,ha='center',va='center',fontsize=6.6,linespacing=1.15)
    arr(ax,(xs[i]+6.5,22),(xs[i]+6.5,15),c=COL['fb']); ax.text(xs[i]+7.3,18.5,'no',fontsize=7,color=COL['fb'])
    box(ax,xs[i]+0.5,9,12,6,cd,'#fbe3e3',ec=COL['fb'],tc='black',fs=6.6)
    ax.plot([xs[i]+6.5,xs[i]+6.5],[9,5],color=COL['fb'],lw=1)
    nx=xs[i+1] if i<4 else 86
    arr(ax,(xs[i]+13,31),(nx,31),c=COL['sup']); ax.text(xs[i]+13.1,32.5,'yes',fontsize=6.8,color=COL['sup'])
arr(ax,(9,31),(11.5,31))
box(ax,86,26,14,10,"ACCEPT\napply $u_{0\\mid k}$",COL['sup'],bold=True)
ax.plot([xs[0]+6.5,xs[4]+6.5],[5,5],color=COL['fb'],lw=1); arr(ax,(xs[4]+6.5,5),(86,5),c=COL['fb'])
box(ax,86,0.5,14,9,"REJECT\nlog reason,\nhold or decelerate",'#fbe3e3',ec=COL['fb'],tc='black',fs=6.6)
save(fig,"Fig05")
fig,ax=plt.subplots(figsize=(7.2,3.0)); ax.set_xlim(0,100); ax.set_ylim(0,42); ax.axis('off')
box(ax,0,13,19,16,"Scenario seed (S, i)\nfixes $q_0$, target\nand obstacle paths",'#e8eef3',ec='#5a7a92',tc='black',fs=7)
cs=['#7f7f7f','#8073ac','#d9822b','#1f6fb2','#6a3d9a']; nm=['M1 taught','M2 RRT*','M3 MPC-only','M4 SAC-only','M5 SAC–X-MPC']
for i,(c,n) in enumerate(zip(cs,nm)):
    y=34-i*8; box(ax,27,y,18,6,n,c,fs=7); arr(ax,(19,21),(27,y+3),c='#555555',lw=0.8)
    box(ax,53,y,16,6,f"outcome $Y_{{{i+1}}}(S,i)$",'white',ec=c,tc='black',fs=7); arr(ax,(45,y+3),(53,y+3),c=c,lw=0.9)
ax.plot([71,73,73,71],[37,37,5,5],color='#555555',lw=0.9); arr(ax,(73,21),(78,21),c='#555555')
box(ax,78,11,22,20,"within-seed\ndifferences\n$Y_5-Y_m$, m = 1…4\n→ McNemar, Wilcoxon,\nmixed-effects model",'#efefef',ec=COL['log'],tc='black',fs=7)
save(fig,"Fig08")