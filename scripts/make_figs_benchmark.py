import os, sys, json, pickle, importlib, numpy as np, pandas as pd
ROOT=os.path.abspath(os.path.join(os.path.dirname(__file__),".."))
sys.path.insert(0,os.path.join(ROOT,"scripts")); sys.path.insert(0,os.path.join(ROOT,"src"))
OUTFIG=os.environ.get("FIGDIR",os.path.join(ROOT,"figures_regenerated")); os.makedirs(OUTFIG,exist_ok=True)
"""Figs. 9-13 and Table 12 CSV from the constraint-layer benchmark outputs in data/benchmark.
Run after src/constraint_layer_benchmark.py (or use the shipped data). Run: python scripts/make_figs_benchmark.py"""
from constraint_layer_benchmark import *
BD=os.path.join(ROOT,"data","benchmark"); C=os.path.join(ROOT,"data","intermediate")
os.chdir(BD)
df=pd.read_csv("benchmark_trials.csv"); sv=pd.read_csv(os.path.join(C,"solve_times.csv"))
stress=pd.read_csv("benchmark_deadline_stress.csv"); sw=pd.read_csv("benchmark_sensitivity.csv"); att=pd.read_csv("benchmark_attribution.csv")
_L=pickle.load(open(os.path.join(C,"logged_episode.pkl"),"rb")); obs_log=_L["obs"]; logs=_L["logs"]
groups=['goal error','obstacle position','obstacle velocity','own velocity']
A=att[[g_+'_share' for g_ in groups]].copy(); A.columns=groups

# ===== notebook cell 12
import os, pathlib
from figstyle import *
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from matplotlib.ticker import AutoMinorLocator
apply_figure_style(frame="boxed", font="DejaVu Sans", sizes=(9,8,7))
def origin(ax):
    set_frame(ax,'boxed'); ax.tick_params(direction='in',which='both',top=True,right=True); ax.xaxis.set_minor_locator(AutoMinorLocator()); ax.yaxis.set_minor_locator(AutoMinorLocator())
    for s_ in ax.spines.values(): s_.set_linewidth(1.0)
def save(fig,name,w=7.2):
    fig.savefig(f"{OUTFIG}/{name}.jpg",dpi=600,pil_kwargs={'quality':95}); f=render_check(fig,final_width_in=w,min_pt=6.5); print(name,{k_:v_ for k_,v_ in f.items() if v_}); plt.close(fig)
MC={'prop':'#7f7f7f','mpc':'#d9822b','hybrid':'#1f6fb2','hybrid_sup':'#6a3d9a'}
ML={'prop':'Surrogate proposal only','mpc':'MPC-only','hybrid':'Proposal + MPC','hybrid_sup':'Proposal + MPC + supervisor'}
MK={'prop':'o','mpc':'s','hybrid':'^','hybrid_sup':'D'}
tb=[]
for m in ['prop','mpc','hybrid','hybrid_sup']:
    for k in ['static','moving','mixed']:
        d=df[(df['mode']==m)&(df.kind==k)]; s=sv[(sv['mode']==m)&(sv.kind==k)].ms; ds=d[d.status=='success']
        tb.append(dict(config=ML[m],scene=k,n=len(d),succ=int((d.status=='success').sum()),coll=int((d.status=='collision').sum()),dmin_med_mm=1000*d.dmin.median(),
                       T_med=ds['T'].median() if len(ds) else np.nan,path_med=ds['path'].median() if len(ds) else np.nan,
                       st50=s.median() if len(s) else np.nan,st95=s.quantile(.95) if len(s) else np.nan,stmax=s.max() if len(s) else np.nan,rej=int(d.rej.sum())))
tb=pd.DataFrame(tb); tb.to_csv("benchmark_table12.csv",index=False); print(tb.round(1).to_string())
swt=sw.groupby(['N','dreq']).agg(succ=('status',lambda s_:(s_=='success').sum()),n=('status','size'),T=('T','median'),dmin_mm=('dmin',lambda x:1000*x.min()),st50=('stmed','median'),st95=('st95','median'),rej=('rej','sum')).reset_index()
swt.to_csv("benchmark_table13_sensitivity.csv",index=False); print(swt.round(1).to_string())
print(stress.groupby(['deadline','mode']).agg(succ=('status',lambda s_:(s_=='success').sum()),to=('status',lambda s_:(s_=='timeout').sum()),coll=('status',lambda s_:(s_=='collision').sum()),rej=('rej','sum'),nsolve=('nsolve','sum'),dmin=('dmin','min')))

fig=plt.figure(figsize=(7.2,5.4)); gs=fig.add_gridspec(2,2,hspace=0.42,wspace=0.30)
a=fig.add_subplot(gs[:,0]); a.set_aspect('equal'); origin(a)
for o in obs_log:
    if not np.any(o['v']): a.add_patch(Circle(o['p0'],o['r'],fc='#8c8c8c',ec='#333333',lw=0.8)); a.add_patch(Circle(o['p0'],o['r']+RBODY,fc='none',ec='#555555',ls=':',lw=0.8))
    else:
        for tt,al in [(0,0.15),(1.0,0.3),(2.0,0.45),(3.0,0.6)]:
            a.add_patch(Circle(o['p0']+o['v']*tt,o['r'],fc='#4d7f72',alpha=al,ec='none')); a.text(*(o['p0']+o['v']*tt+np.array([0,-o['r']-0.035])),f'{tt:.0f} s',fontsize=6.5,ha='center',color='#2f5048')
for m in ['prop','mpc','hybrid_sup']:
    e=logs[m][1]; xs=np.r_[START[0],e.x]; ys=np.r_[START[1],e.y]; a.plot(xs,ys,'-',color=MC[m],lw=1.4,marker=MK[m],ms=2.5,markevery=4,label=ML[m])
    if logs[m][0]['status']=='collision': a.plot(xs[-1],ys[-1],'x',color='#b2182b',ms=8,mew=2)
a.plot(*START,'ko',ms=4); a.plot(*GOAL,'k*',ms=8); a.text(START[0]+0.02,START[1]-0.05,'start',fontsize=7); a.text(GOAL[0]-0.12,GOAL[1]+0.04,'goal',fontsize=7)
a.set_xlim(0.1,1.45); a.set_ylim(0.15,1.1); a.set_xlabel('x (m)'); a.set_ylabel('y (m)'); a.legend(loc='lower right',fontsize=6.5,frameon=False); panel_letter(a,'a')
b=fig.add_subplot(gs[0,1]); origin(b)
for m in ['prop','mpc','hybrid_sup']:
    e=logs[m][1]; b.plot(e.t,1000*e.dmin,color=MC[m],lw=1.2,marker=MK[m],ms=2.5,markevery=4)
b.axhline(30,color='#b2182b',ls='--',lw=0.9); b.text(6.95,45,'$d_{req}$ = 30 mm',fontsize=7,color='#b2182b',ha='right')
b.axhline(0,color='black',lw=0.6); b.set_xlabel('time (s)'); b.set_ylabel('minimum clearance (mm)'); b.set_xlim(0,7); b.set_ylim(-30,420); panel_letter(b,'b')
c=fig.add_subplot(gs[1,1]); origin(c)
for m in ['prop','mpc','hybrid_sup']:
    e=logs[m][1]; c.plot(e.t,np.hypot(e.vx,e.vy),color=MC[m],lw=1.2,marker=MK[m],ms=2.5,markevery=4)
c.axhline(VMAX,color='#333333',ls=':',lw=0.9); c.text(6.95,VMAX+0.02,'speed limit',fontsize=7,ha='right',va='bottom')
c.set_xlabel('time (s)'); c.set_ylabel('TCP speed (m s$^{-1}$)'); c.set_xlim(0,7); c.set_ylim(0,0.72); panel_letter(c,'c')
save(fig,"Fig09")

e=logs['hybrid_sup'][1]; terms=['J_track','J_terminal','J_risk','J_policy','J_smooth','J_effort']; tl=['tracking','terminal','risk','policy deviation','smoothness','effort']
tc=['#1f6fb2','#9ecae1','#b2182b','#6a3d9a','#d9822b','#7f7f7f']
fig,axs=plt.subplots(3,1,figsize=(7.2,5.6),sharex=True,gridspec_kw=dict(height_ratios=[2.2,1.0,1.6],hspace=0.12))
Jm=e[terms].values; Js=Jm/Jm.sum(1,keepdims=True)
axs[0].stackplot(e.t,Js.T,colors=tc,alpha=0.85,labels=tl); origin(axs[0]); axs[0].set_ylabel('share of\nobjective (–)'); axs[0].set_ylim(0,1); axs[0].legend(loc='upper left',bbox_to_anchor=(1.005,1),fontsize=6.8,frameon=False); panel_letter(axs[0],'a',dx=-0.1)
rast=[('act_clear','#b2182b'),('act_vel','#1f6fb2'),('act_u','#d9822b')]
for i,(cname,cc) in enumerate(rast):
    on=e[cname].values.astype(bool); axs[1].scatter(e.t[on],np.full(on.sum(),i),marker='s',s=18,color=cc)
rejt=e.t[e.reason!='accept']; axs[1].scatter(rejt,np.full(len(rejt),3),marker='v',s=22,color='black')
axs[1].set_yticks(range(4)); axs[1].set_yticklabels(['clearance','speed','accel.','rejected']); axs[1].set_ylim(-0.6,3.6); origin(axs[1]); axs[1].yaxis.set_minor_locator(plt.NullLocator()); axs[1].set_ylabel('active'); panel_letter(axs[1],'b',dx=-0.1)
dev=np.hypot(e.ux-e.upx,e.uy-e.upy); axs[2].plot(e.t,dev,color='#6a3d9a',lw=1.3,marker='D',ms=2.5,label='correction $\\|u-u^{prop}\\|$')
axs[2].set_ylabel('correction\n(m s$^{-2}$)'); origin(axs[2]); axs[2].set_xlabel('time (s)')
ax2=axs[2].twinx(); ax2.plot(e.t,1000*e.dpred,color='#2f5048',lw=1.1,ls='--',label='predicted min. clearance'); ax2.set_ylabel('predicted\nclearance (mm)',color='#2f5048'); ax2.tick_params(direction='in',colors='#2f5048')
axs[2].legend(loc='upper right',fontsize=6.8,frameon=False); ax2.legend(loc='center right',fontsize=6.8,frameon=False); panel_letter(axs[2],'c',dx=-0.1)
axs[2].set_xlim(0,e.t.max()+0.05); save(fig,"Fig10")

groups=['goal error','obstacle position','obstacle velocity','own velocity']; gc=['#1f6fb2','#b2182b','#d9822b','#4d7f72']
rho=pd.read_csv(os.path.join(C,"attr_rho.csv")).rho.values
fig=plt.figure(figsize=(7.2,4.6)); gs=fig.add_gridspec(2,2,height_ratios=[1.25,1],hspace=0.5,wspace=0.32)
a=fig.add_subplot(gs[0,:]); A=att[[g_+'_share' for g_ in groups]].values
a.stackplot(att.t,A.T,colors=gc,alpha=0.85,labels=groups); origin(a); a.set_ylim(0,1); a.set_xlim(att.t.min(),att.t.max()); a.set_ylabel('attribution share (–)'); a.set_xlabel('time (s)')
a.legend(loc='upper left',bbox_to_anchor=(1.005,1),fontsize=6.8,frameon=False); panel_letter(a,'a',dx=-0.07)
b=fig.add_subplot(gs[1,0]); origin(b)
med=np.median(A,0); q1=np.percentile(A,25,0); q3=np.percentile(A,75,0)
for i in range(4):
    b.bar(i,med[i],color=gc[i],width=0.6,edgecolor='black',lw=0.6,alpha=0.85); b.errorbar(i,med[i],yerr=[[med[i]-q1[i]],[q3[i]-med[i]]],color='black',capsize=3,lw=0.9)
    b.scatter(i+np.random.default_rng(i).uniform(-0.18,0.18,len(A)),A[:,i],s=5,color='black',alpha=0.35,zorder=3)
b.set_xticks(range(4)); b.set_xticklabels(['goal\nerror','obstacle\nposition','obstacle\nvelocity','own\nvelocity']); b.set_ylabel('share (median, IQR)'); b.set_ylim(0,1); panel_letter(b,'b')
c=fig.add_subplot(gs[1,1]); origin(c); c.hist(rho[~np.isnan(rho)],bins=np.linspace(-1,1,11),color='#6a3d9a',edgecolor='black',lw=0.6)
c.set_xlabel('Spearman ρ, consecutive steps'); c.set_ylabel('count'); panel_letter(c,'c')
save(fig,"Fig11")

fig,(a,b)=plt.subplots(1,2,figsize=(7.2,3.0),gridspec_kw=dict(wspace=0.32))
for m in ['mpc','hybrid','hybrid_sup']:
    s=np.sort(sv[sv['mode']==m].ms.values); a.step(s,np.arange(1,len(s)+1)/len(s),where='post',color=MC[m],lw=1.3,label=ML[m],ls='-' if m!='hybrid_sup' else '--')
for dl in [30,80]: a.axvline(dl,color='#b2182b',ls=':',lw=0.9); a.text(dl*1.06,0.06,f'{dl} ms',fontsize=7,color='#b2182b')
a.set_xscale('log'); a.set_xlim(3,400); a.set_ylim(0,1.02); origin(a); a.set_xlabel('solve time (ms, log scale)'); a.set_ylabel('cumulative fraction'); a.legend(loc='upper left',fontsize=6.5,frameon=False); panel_letter(a,'a')
a.set_xticks([3,10,30,100,300]); a.set_xticklabels(['3','10','30','100','300'])
Ns=[4,6,8,12]; d1=[sw[(sw.N==n)].stmed.values for n in Ns]; d2=[sw[(sw.N==n)].st95.values for n in Ns]
bp=b.boxplot(d2,positions=np.arange(4)+0.18,widths=0.3,patch_artist=True,medianprops=dict(color='black'),flierprops=dict(ms=2))
for p in bp['boxes']: p.set_facecolor('#d9822b'); p.set_alpha(0.7)
bp2=b.boxplot(d1,positions=np.arange(4)-0.18,widths=0.3,patch_artist=True,medianprops=dict(color='black'),flierprops=dict(ms=2))
for p in bp2['boxes']: p.set_facecolor('#9ecae1')
b.set_yscale('log'); b.set_xticks(range(4)); b.set_xticklabels([str(n) for n in Ns]); b.set_xlabel('prediction horizon N (steps)'); b.set_ylabel('per-episode solve time (ms)')
b.axhline(80,color='#b2182b',ls=':',lw=0.9); b.text(-0.35,90,'80 ms deadline',fontsize=7,color='#b2182b'); origin(b)
b.legend([bp2['boxes'][0],bp['boxes'][0]],['median','95th percentile'],loc='upper left',fontsize=6.8,frameon=False); panel_letter(b,'b')
save(fig,"Fig12")

fig,axs=plt.subplots(1,3,figsize=(7.2,2.7),gridspec_kw=dict(wspace=0.55))
mats=[('succ','successful scenes (of 8)','Blues'),('st95','median P95 solve time (ms)','Oranges'),('rej','supervisor rejections','Purples')]
for ax,(col,lab,cm) in zip(axs,mats):
    M=swt.pivot(index='N',columns='dreq',values=col).values.astype(float); im=ax.imshow(M,cmap=cm,aspect='auto',origin='lower',vmin=0)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v=M[i,j]; ax.text(j,i,f'{v:.0f}',ha='center',va='center',fontsize=7,color='white' if v>0.55*np.nanmax(M) else 'black')
    ax.set_xticks(range(3)); ax.set_xticklabels(['10','30','50']); ax.set_yticks(range(4)); ax.set_yticklabels(['4','6','8','12']); ax.set_xlabel('$d_{req}$ (mm)'); ax.set_ylabel('horizon N'); ax.set_title(lab,fontsize=7.5)
    ax.tick_params(direction='in')
for ax,l in zip(axs,'abc'): panel_letter(ax,l,dx=-0.35,dy=1.08)
save(fig,"Fig13")
# ===== notebook cell 13
fig=plt.figure(figsize=(7.2,5.4)); gs=fig.add_gridspec(2,2,hspace=0.42,wspace=0.30)
a=fig.add_subplot(gs[:,0]); a.set_aspect('equal'); origin(a)
for o in obs_log:
    if not np.any(o['v']): a.add_patch(Circle(o['p0'],o['r'],fc='#8c8c8c',ec='#333333',lw=0.8)); a.add_patch(Circle(o['p0'],o['r']+RBODY,fc='none',ec='#555555',ls=':',lw=0.8))
    else:
        for tt,al in [(0,0.15),(1.0,0.3),(2.0,0.45),(3.0,0.6)]:
            a.add_patch(Circle(o['p0']+o['v']*tt,o['r'],fc='#4d7f72',alpha=al,ec='none')); a.text(*(o['p0']+o['v']*tt+np.array([0,o['r']+0.012])),f'{tt:.0f} s',fontsize=6.5,ha='center',color='#2f5048')
for m in ['prop','mpc','hybrid_sup']:
    e=logs[m][1]; xs=np.r_[START[0],e.x]; ys=np.r_[START[1],e.y]; a.plot(xs,ys,'-',color=MC[m],lw=1.4,marker=MK[m],ms=2.5,markevery=4,label=ML[m])
    if logs[m][0]['status']=='collision': a.plot(xs[-1],ys[-1],'x',color='#b2182b',ms=8,mew=2,label='collision')
a.plot(*START,'ko',ms=4); a.plot(*GOAL,'k*',ms=8); a.text(START[0]+0.02,START[1]-0.05,'start',fontsize=7); a.text(GOAL[0]+0.03,GOAL[1]-0.07,'goal',fontsize=7)
a.set_xlim(0.1,1.45); a.set_ylim(0.15,1.1); a.set_xlabel('x (m)'); a.set_ylabel('y (m)'); a.legend(loc='lower right',fontsize=6.5,frameon=False); panel_letter(a,'a')
b=fig.add_subplot(gs[0,1]); origin(b)
for m in ['prop','mpc','hybrid_sup']:
    e=logs[m][1]; b.plot(e.t,1000*e.dmin,color=MC[m],lw=1.2,marker=MK[m],ms=2.5,markevery=4)
b.axhline(30,color='#b2182b',ls='--',lw=0.9); b.text(6.6,45,'$d_{req}$ = 30 mm',fontsize=7,color='#b2182b',ha='right')
b.axhline(0,color='black',lw=0.6); b.set_xlabel('time (s)'); b.set_ylabel('minimum clearance (mm)'); b.set_xlim(0,7); b.set_ylim(-60,420); panel_letter(b,'b')
c=fig.add_subplot(gs[1,1]); origin(c)
for m in ['prop','mpc','hybrid_sup']:
    e=logs[m][1]; c.plot(e.t,np.hypot(e.vx,e.vy),color=MC[m],lw=1.2,marker=MK[m],ms=2.5,markevery=4)
c.axhline(VMAX,color='#333333',ls=':',lw=0.9); c.text(6.6,VMAX+0.02,'speed limit',fontsize=7,ha='right',va='bottom')
c.set_xlabel('time (s)'); c.set_ylabel('TCP speed (m s$^{-1}$)'); c.set_xlim(0,7); c.set_ylim(0,0.72); panel_letter(c,'c')
save(fig,"Fig09")
fig,(a,b)=plt.subplots(1,2,figsize=(7.2,3.0),gridspec_kw=dict(wspace=0.32))
for m in ['mpc','hybrid','hybrid_sup']:
    s=np.sort(sv[sv['mode']==m].ms.values); a.step(s,np.arange(1,len(s)+1)/len(s),where='post',color=MC[m],lw=1.3,label=ML[m],ls='-' if m!='hybrid_sup' else '--')
for dl in [30,80]: a.axvline(dl,color='#b2182b',ls=':',lw=0.9); a.text(dl*1.06,0.5,f'{dl} ms',fontsize=7,color='#b2182b')
a.set_xscale('log'); a.set_xlim(3,400); a.set_ylim(0,1.02); set_frame(a,'boxed'); a.tick_params(direction='in',which='both',top=True,right=True); a.set_xlabel('solve time (ms, log scale)'); a.set_ylabel('cumulative fraction'); a.legend(loc='lower right',fontsize=6.5,frameon=False); panel_letter(a,'a')
a.set_xticks([3,10,30,100,300]); a.set_xticklabels(['3','10','30','100','300'])
bp=b.boxplot(d2,positions=np.arange(4)+0.18,widths=0.3,patch_artist=True,medianprops=dict(color='black'),flierprops=dict(ms=2))
for p in bp['boxes']: p.set_facecolor('#d9822b'); p.set_alpha(0.7)
bp2=b.boxplot(d1,positions=np.arange(4)-0.18,widths=0.3,patch_artist=True,medianprops=dict(color='black'),flierprops=dict(ms=2))
for p in bp2['boxes']: p.set_facecolor('#9ecae1')
b.set_yscale('log'); b.set_xticks(range(4)); b.set_xticklabels([str(n) for n in Ns]); b.set_xlabel('prediction horizon N (steps)'); b.set_ylabel('per-episode solve time (ms)')
b.axhline(80,color='#b2182b',ls=':',lw=0.9); b.text(-0.35,90,'80 ms deadline',fontsize=7,color='#b2182b'); set_frame(b,'boxed'); b.tick_params(direction='in',which='both',top=True,right=True)
b.legend([bp2['boxes'][0],bp['boxes'][0]],['median','95th percentile'],loc='upper left',fontsize=6.8,frameon=False); panel_letter(b,'b')
save(fig,"Fig12")
# ===== notebook cell 14
fig=plt.figure(figsize=(7.2,5.4)); gs=fig.add_gridspec(2,2,hspace=0.42,wspace=0.30)
a=fig.add_subplot(gs[:,0]); a.set_aspect('equal'); origin(a)
for o in obs_log:
    if not np.any(o['v']): a.add_patch(Circle(o['p0'],o['r'],fc='#8c8c8c',ec='#333333',lw=0.8)); a.add_patch(Circle(o['p0'],o['r']+RBODY,fc='none',ec='#555555',ls=':',lw=0.8))
    else:
        for tt,al in [(0,0.15),(1.0,0.3),(2.0,0.45),(3.0,0.6)]:
            a.add_patch(Circle(o['p0']+o['v']*tt,o['r'],fc='#4d7f72',alpha=al,ec='none')); a.text(*(o['p0']+o['v']*tt+np.array([0,-o['r']-0.045])),f'{tt:.0f} s',fontsize=6.5,ha='center',color='#2f5048')
hs=[]
for m in ['prop','mpc','hybrid_sup']:
    e=logs[m][1]; xs=np.r_[START[0],e.x]; ys=np.r_[START[1],e.y]; a.plot(xs,ys,'-',color=MC[m],lw=1.4,marker=MK[m],ms=2.5,markevery=4,label=ML[m])
    if logs[m][0]['status']=='collision': a.plot(xs[-1],ys[-1],'x',color='#b2182b',ms=8,mew=2,label='collision (proposal only)')
a.plot(*START,'ko',ms=4); a.plot(*GOAL,'k*',ms=8); a.text(START[0]+0.02,START[1]-0.05,'start',fontsize=7); a.text(GOAL[0]+0.02,GOAL[1]+0.05,'goal',fontsize=7)
a.set_xlim(0.1,1.45); a.set_ylim(0.15,1.1); a.set_xlabel('x (m)'); a.set_ylabel('y (m)'); a.legend(loc='upper center',bbox_to_anchor=(0.5,-0.2),fontsize=6.8,frameon=False,ncol=1); panel_letter(a,'a')
b=fig.add_subplot(gs[0,1]); origin(b)
mx=0
for m in ['prop','mpc','hybrid_sup']:
    e=logs[m][1]; b.plot(e.t,1000*e.dmin,color=MC[m],lw=1.2,marker=MK[m],ms=2.5,markevery=4); mx=max(mx,1000*e.dmin.max())
b.axhline(30,color='#b2182b',ls='--',lw=0.9); b.text(6.6,60,'$d_{req}$ = 30 mm',fontsize=7,color='#b2182b',ha='right')
b.axhline(0,color='black',lw=0.6); b.set_xlabel('time (s)'); b.set_ylabel('minimum clearance (mm)'); b.set_xlim(0,7); b.set_ylim(-60,mx*1.05); panel_letter(b,'b')
c=fig.add_subplot(gs[1,1]); origin(c)
for m in ['prop','mpc','hybrid_sup']:
    e=logs[m][1]; c.plot(e.t,np.hypot(e.vx,e.vy),color=MC[m],lw=1.2,marker=MK[m],ms=2.5,markevery=4)
c.axhline(VMAX,color='#333333',ls=':',lw=0.9); c.text(6.6,VMAX+0.02,'speed limit',fontsize=7,ha='right',va='bottom')
c.set_xlabel('time (s)'); c.set_ylabel('TCP speed (m s$^{-1}$)'); c.set_xlim(0,7); c.set_ylim(0,0.72); panel_letter(c,'c')
save(fig,"Fig09")
fig,(a,b)=plt.subplots(1,2,figsize=(7.2,3.0),gridspec_kw=dict(wspace=0.32))
for m in ['mpc','hybrid','hybrid_sup']:
    s=np.sort(sv[sv['mode']==m].ms.values); a.step(s,np.arange(1,len(s)+1)/len(s),where='post',color=MC[m],lw=1.3,label=ML[m],ls='-' if m!='hybrid_sup' else '--')
for dl in [30,80]: a.axvline(dl,color='#b2182b',ls=':',lw=0.9); a.text(dl*1.06,0.3,f'{dl} ms',fontsize=7,color='#b2182b')
a.set_xscale('log'); a.set_xlim(3,400); a.set_ylim(0,1.02); set_frame(a,'boxed'); a.tick_params(direction='in',which='both',top=True,right=True); a.set_xlabel('solve time (ms, log scale)'); a.set_ylabel('cumulative fraction')
a.legend(loc='upper left',bbox_to_anchor=(0.0,0.75),fontsize=6.5,frameon=False); panel_letter(a,'a')
a.set_xticks([3,10,30,100,300]); a.set_xticklabels(['3','10','30','100','300'])
bp=b.boxplot(d2,positions=np.arange(4)+0.18,widths=0.3,patch_artist=True,medianprops=dict(color='black'),flierprops=dict(ms=2))
for p in bp['boxes']: p.set_facecolor('#d9822b'); p.set_alpha(0.7)
bp2=b.boxplot(d1,positions=np.arange(4)-0.18,widths=0.3,patch_artist=True,medianprops=dict(color='black'),flierprops=dict(ms=2))
for p in bp2['boxes']: p.set_facecolor('#9ecae1')
b.set_yscale('log'); b.set_xticks(range(4)); b.set_xticklabels([str(n) for n in Ns]); b.set_xlabel('prediction horizon N (steps)'); b.set_ylabel('per-episode solve time (ms)')
b.axhline(80,color='#b2182b',ls=':',lw=0.9); b.text(-0.35,90,'80 ms deadline',fontsize=7,color='#b2182b'); set_frame(b,'boxed'); b.tick_params(direction='in',which='both',top=True,right=True)
b.legend([bp2['boxes'][0],bp['boxes'][0]],['median','95th percentile'],loc='upper left',fontsize=6.8,frameon=False); panel_letter(b,'b')
save(fig,"Fig12")
# ===== notebook cell 15
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
e=logs['hybrid_sup'][1]
print("logged hybrid_sup: rejections",(e.reason!='accept').sum(),"active clearance steps",int(e.act_clear.sum()),"of",len(e),"max corr",np.hypot(e.ux-e.upx,e.uy-e.upy).max().round(2),"T",logs['hybrid_sup'][0]['T'],"risk share max",(e.J_risk/e[terms].sum(1)).max().round(2))
# Fig10 legend fix
fig,axs=plt.subplots(3,1,figsize=(7.2,5.6),sharex=True,gridspec_kw=dict(height_ratios=[2.2,1.0,1.6],hspace=0.12))
Jm=e[terms].values; Js=Jm/Jm.sum(1,keepdims=True)
axs[0].stackplot(e.t,Js.T,colors=tc,alpha=0.85,labels=tl); origin(axs[0]); axs[0].set_ylabel('share of\nobjective (–)'); axs[0].set_ylim(0,1); axs[0].legend(loc='upper left',bbox_to_anchor=(1.005,1),fontsize=6.8,frameon=False); panel_letter(axs[0],'a',dx=-0.1)
for i,(cname,cc) in enumerate(rast):
    on=e[cname].values.astype(bool); axs[1].scatter(e.t[on],np.full(on.sum(),i),marker='s',s=18,color=cc)
rejt=e.t[e.reason!='accept']; axs[1].scatter(rejt,np.full(len(rejt),3),marker='v',s=22,color='black')
axs[1].set_yticks(range(4)); axs[1].set_yticklabels(['clearance','speed','accel.','rejected']); axs[1].set_ylim(-0.6,3.6); origin(axs[1]); axs[1].yaxis.set_minor_locator(plt.NullLocator()); axs[1].set_ylabel('active'); panel_letter(axs[1],'b',dx=-0.1)
dev=np.hypot(e.ux-e.upx,e.uy-e.upy); l1,=axs[2].plot(e.t,dev,color='#6a3d9a',lw=1.3,marker='D',ms=2.5)
axs[2].set_ylabel('correction\n(m s$^{-2}$)'); origin(axs[2]); axs[2].set_xlabel('time (s)')
ax2=axs[2].twinx(); l2,=ax2.plot(e.t,1000*e.dpred,color='#2f5048',lw=1.1,ls='--'); ax2.set_ylabel('predicted\nclearance (mm)',color='#2f5048'); ax2.tick_params(direction='in',colors='#2f5048')
axs[2].legend([l1,l2],['correction $\\|u-u^{prop}\\|$','predicted min. clearance'],loc='upper left',bbox_to_anchor=(0.22,1.0),fontsize=6.8,frameon=False); panel_letter(axs[2],'c',dx=-0.1)
axs[2].set_xlim(0,e.t.max()+0.05); save(fig,"Fig10")
# Fig12 legend fix
fig,(a,b)=plt.subplots(1,2,figsize=(7.2,3.0),gridspec_kw=dict(wspace=0.32))
for m in ['mpc','hybrid','hybrid_sup']:
    s=np.sort(sv[sv['mode']==m].ms.values); a.step(s,np.arange(1,len(s)+1)/len(s),where='post',color=MC[m],lw=1.3,label=ML[m],ls='-' if m!='hybrid_sup' else '--')
for dl in [30,80]: a.axvline(dl,color='#b2182b',ls=':',lw=0.9); a.text(dl*1.06,0.6,f'{dl} ms',fontsize=7,color='#b2182b')
a.set_xscale('log'); a.set_xlim(3,400); a.set_ylim(0,1.02); set_frame(a,'boxed'); a.tick_params(direction='in',which='both',top=True,right=True); a.set_xlabel('solve time (ms, log scale)'); a.set_ylabel('cumulative fraction')
a.legend(loc='upper right',bbox_to_anchor=(1.0,0.5),fontsize=6.3,frameon=False); panel_letter(a,'a')
a.set_xticks([3,10,30,100,300]); a.set_xticklabels(['3','10','30','100','300'])
bp=b.boxplot(d2,positions=np.arange(4)+0.18,widths=0.3,patch_artist=True,medianprops=dict(color='black'),flierprops=dict(ms=2))
for p in bp['boxes']: p.set_facecolor('#d9822b'); p.set_alpha(0.7)
bp2=b.boxplot(d1,positions=np.arange(4)-0.18,widths=0.3,patch_artist=True,medianprops=dict(color='black'),flierprops=dict(ms=2))
for p in bp2['boxes']: p.set_facecolor('#9ecae1')
b.set_yscale('log'); b.set_xticks(range(4)); b.set_xticklabels([str(n) for n in Ns]); b.set_xlabel('prediction horizon N (steps)'); b.set_ylabel('per-episode solve time (ms)')
b.axhline(80,color='#b2182b',ls=':',lw=0.9); b.text(-0.35,90,'80 ms deadline',fontsize=7,color='#b2182b'); set_frame(b,'boxed'); b.tick_params(direction='in',which='both',top=True,right=True)
b.legend([bp2['boxes'][0],bp['boxes'][0]],['median','95th percentile'],loc='upper left',fontsize=6.8,frameon=False); panel_letter(b,'b')
save(fig,"Fig12")


# ===== notebook cell 16
from matplotlib.ticker import NullFormatter, NullLocator
apply_figure_style(frame="boxed", font="DejaVu Sans", sizes=(9,8,7))
def stamp(fig): fig.text(0.995,1.0,SYN,ha='right',va='bottom',fontsize=6.8,color='#b2182b',style='italic')
# Fig10
fig,axs=plt.subplots(3,1,figsize=(7.2,5.6),sharex=True,gridspec_kw=dict(height_ratios=[2.2,1.0,1.6],hspace=0.12))
axs[0].stackplot(e.t,Js.T,colors=tc,alpha=0.85,labels=tl); origin(axs[0]); axs[0].set_ylabel('share of\nobjective (–)'); axs[0].set_ylim(0,1); axs[0].legend(loc='upper left',bbox_to_anchor=(1.005,1),fontsize=6.8,frameon=False); panel_letter(axs[0],'a',dx=-0.1)
for i,(cname,cc) in enumerate(rast):
    on=e[cname].values.astype(bool); axs[1].scatter(e.t[on],np.full(on.sum(),i),marker='s',s=18,color=cc)
axs[1].scatter(rejt,np.full(len(rejt),3),marker='v',s=22,color='black')
axs[1].set_yticks(range(4)); axs[1].set_yticklabels(['clearance','speed','accel.','rejected']); axs[1].set_ylim(-0.6,3.6); origin(axs[1]); axs[1].yaxis.set_minor_locator(NullLocator()); axs[1].set_ylabel('active'); panel_letter(axs[1],'b',dx=-0.1)
l1,=axs[2].plot(e.t,dev,color='#6a3d9a',lw=1.3,marker='D',ms=2.5); axs[2].set_ylabel('correction\n(m s$^{-2}$)'); origin(axs[2]); axs[2].set_xlabel('time (s)')
ax2=axs[2].twinx(); l2,=ax2.plot(e.t,1000*e.dpred,color='#2f5048',lw=1.1,ls='--'); ax2.set_ylabel('predicted\nclearance (mm)',color='#2f5048'); ax2.tick_params(direction='in',colors='#2f5048')
axs[2].legend([l1,l2],['correction $\\|u-u^{prop}\\|$','predicted min. clearance'],loc='upper right',bbox_to_anchor=(1.0,0.72),fontsize=6.8,frameon=False); panel_letter(axs[2],'c',dx=-0.1)
axs[2].set_xlim(0,e.t.max()+0.05); save(fig,"Fig10")
# Fig12
fig,(a,b)=plt.subplots(1,2,figsize=(7.2,3.0),gridspec_kw=dict(wspace=0.32))
for m,lab in [('mpc','MPC-only'),('hybrid','Prop. + MPC'),('hybrid_sup','Prop. + MPC + gate')]:
    s=np.sort(sv[sv['mode']==m].ms.values); a.step(s,np.arange(1,len(s)+1)/len(s),where='post',color=MC[m],lw=1.3,label=lab,ls='-' if m!='hybrid_sup' else '--')
for dl in [30,80]: a.axvline(dl,color='#b2182b',ls=':',lw=0.9); a.text(dl*0.93,0.03,f'{dl} ms',fontsize=7,color='#b2182b',ha='right')
a.set_xscale('log'); a.set_xlim(3,400); a.set_ylim(0,1.02); set_frame(a,'boxed'); a.tick_params(direction='in',which='both',top=True,right=True); a.set_xlabel('solve time (ms, log scale)'); a.set_ylabel('cumulative fraction')
a.legend(loc='upper right',bbox_to_anchor=(1.0,0.88),fontsize=6.5,frameon=False,handlelength=1.5); panel_letter(a,'a')
a.set_xticks([3,10,30,100,300]); a.set_xticklabels(['3','10','30','100','300']); a.xaxis.set_minor_formatter(NullFormatter())
bp=b.boxplot(d2,positions=np.arange(4)+0.18,widths=0.3,patch_artist=True,medianprops=dict(color='black'),flierprops=dict(ms=2))
for p in bp['boxes']: p.set_facecolor('#d9822b'); p.set_alpha(0.7)
bp2=b.boxplot(d1,positions=np.arange(4)-0.18,widths=0.3,patch_artist=True,medianprops=dict(color='black'),flierprops=dict(ms=2))
for p in bp2['boxes']: p.set_facecolor('#9ecae1')
b.set_yscale('log'); b.set_xticks(range(4)); b.set_xticklabels([str(n) for n in Ns]); b.set_xlabel('prediction horizon N (steps)'); b.set_ylabel('per-episode solve time (ms)')
b.axhline(80,color='#b2182b',ls=':',lw=0.9); b.text(-0.35,90,'80 ms deadline',fontsize=7,color='#b2182b'); set_frame(b,'boxed'); b.tick_params(direction='in',which='both',top=True,right=True)
b.legend([bp2['boxes'][0],bp['boxes'][0]],['median','95th percentile'],loc='upper left',fontsize=6.8,frameon=False); panel_letter(b,'b')
save(fig,"Fig12")
