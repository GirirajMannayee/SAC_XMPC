import os, sys, json, pickle, importlib, numpy as np, pandas as pd
ROOT=os.path.abspath(os.path.join(os.path.dirname(__file__),".."))
sys.path.insert(0,os.path.join(ROOT,"scripts")); sys.path.insert(0,os.path.join(ROOT,"src"))
OUTFIG=os.environ.get("FIGDIR",os.path.join(ROOT,"figures_regenerated")); os.makedirs(OUTFIG,exist_ok=True)
"""Tables 14-16 summaries, Figs. 3, 14-18 and the graphical abstract from the matched-trial simulation study.
Run: python scripts/make_figs_simstudy.py"""

# ===== notebook cell 35
import json, pickle, os, numpy as np, pandas as pd
from scipy import stats
R=os.path.join(ROOT,"data","simstudy")
main=pd.DataFrame(json.load(open(f"{R}/main_rows.json"))); abl=pd.DataFrame(json.load(open(f"{R}/ablation_rows.json")))
pay=pd.DataFrame(json.load(open(f"{R}/payload_rows.json"))); seeds=pd.DataFrame(json.load(open(f"{R}/seed_rows.json")))
timing=pickle.load(open(f"{R}/main_timing.pkl","rb"))
def wilson(k,n,z=1.959964):
    p=k/n; d=1+z*z/n; c=(p+z*z/(2*n))/d; h=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/d; return 100*(c-h),100*(c+h)
def bh(p):
    p=np.asarray(p); n=len(p); o=np.argsort(p); q=np.empty(n); prev=1.0
    for r,i in list(enumerate(o))[::-1]: prev=min(prev,p[i]*n/(r+1)); q[i]=prev
    return q
C=['M1','M2','M3','M4','M5']
out=[]
for c in C:
    d=main[main.controller==c]; n=len(d); row=dict(controller=c,n=n)
    for o in ['success','collision','timeout']:
        k=int((d.status==o).sum()); lo,hi=wilson(k,n); row.update({o:k,o+'_pct':100*k/n,o+'_lo':lo,o+'_hi':hi})
    out.append(row)
summ=pd.DataFrame(out); summ.to_csv(f"{R}/table14_outcomes.csv",index=False); print(summ.round(1).to_string())
g=np.random.default_rng(1)
m5=main[main.controller=='M5'].set_index(['scenario','trial']).sort_index(); res=[]
for c in C[:-1]:
    o=main[main.controller==c].set_index(['scenario','trial']).sort_index()
    a=(m5.status=='success').values; b=(o.status=='success').values; n10=int((a&~b).sum()); n01=int((~a&b).sum())
    p=stats.binomtest(min(n01,n10),n01+n10,0.5).pvalue if n01+n10 else 1.0
    ca=(m5.status=='collision').values; cb=(o.status=='collision').values; c10=int((ca&~cb).sum()); c01=int((~ca&cb).sum())
    pc=stats.binomtest(min(c01,c10),c01+c10,0.5).pvalue if c01+c10 else 1.0
    bs=[100*(a[i].mean()-b[i].mean()) for i in (g.integers(0,len(a),len(a)) for _ in range(5000))]
    both=(m5.status=='success').values&(o.status=='success').values
    dT=m5['T'].values[both]-o['T'].values[both]; pw=stats.wilcoxon(dT).pvalue if both.sum()>5 and np.any(dT!=0) else np.nan
    res.append(dict(comp=f"M5 vs {c}",diff=100*(a.mean()-b.mean()),lo=np.percentile(bs,2.5),hi=np.percentile(bs,97.5),n10=n10,n01=n01,p_succ=p,c10=c10,c01=c01,p_coll=pc,n_both=int(both.sum()),dT_med=np.median(dT) if len(dT) else np.nan,p_T=pw))
res=pd.DataFrame(res); res['q_succ']=bh(res.p_succ); res['q_coll']=bh(res.p_coll); res['q_T']=bh(res.p_T.fillna(1)); res.to_csv(f"{R}/table14_paired.csv",index=False); print(res.round(4).to_string())
sc=main.assign(s=main.status=='success').groupby(['controller','scenario']).s.mean().unstack()*100; sc.to_csv(f"{R}/scenario_success.csv"); print(sc.round(0))
scc=main.assign(s=main.status=='collision').groupby(['controller','scenario']).s.mean().unstack()*100; print('collision %\n',scc.round(0))
def q(x,p): return np.nanpercentile(x,p) if len(x) else np.nan
ct=[]
for c in C:
    d=main[main.controller==c]; nc=d[d.status!='collision']; s_=d[d.status=='success']
    ct.append(dict(controller=c,dmin_med=1000*nc.dmin.median(),dmin_q1=1000*q(nc.dmin,25),dmin_q3=1000*q(nc.dmin,75),dmin_min=1000*nc.dmin.min(),
                   T_med=s_['T'].median(),T_q1=q(s_['T'],25),T_q3=q(s_['T'],75),path_mean=s_.path.mean(),path_sd=s_.path.std(),jerk_med=s_.jerk.median(),effort_mean=s_.effort.mean(),effort_sd=s_.effort.std(),err_med=1000*d.final_err.median(),n_nc=len(nc),n_s=len(s_)))
ct=pd.DataFrame(ct); ct.to_csv(f"{R}/table15_continuous.csv",index=False); print(ct.round(2).to_string())
T=pd.DataFrame(timing)
lat={}
for c in ['M3','M4','M5']:
    t=T[T.controller==c]; mpc=np.concatenate([np.asarray(x) for x in t.mpc_ms]) if c!='M4' else np.array([])
    sac=np.concatenate([np.asarray(x) for x in t.sac_ms]) if c!='M3' else np.array([])
    sup=np.concatenate([np.asarray(x) for x in t.sup_ms]) if c=='M5' else np.array([])
    n=max(len(mpc),len(sac)); tot=(mpc if len(mpc) else 0)+(sac if len(sac) else 0)+(sup if len(sup) else 0)
    lat[c]=dict(mpc=mpc,sac=sac,sup=sup,tot=np.asarray(tot))
    print(c,'n',len(lat[c]['tot']),'SAC med',np.median(sac) if len(sac) else '-','MPC med/p95',(np.median(mpc),np.percentile(mpc,95)) if len(mpc) else '-','sup med',np.median(sup) if len(sup) else '-','tot med/p95/p99/max',[round(np.percentile(lat[c]['tot'],p),2) for p in (50,95,99)],round(lat[c]['tot'].max(),1))
plan=np.concatenate([np.asarray(x) for x in T[T.controller=='M2'].plan_ms]); print('RRT* plan ms med/p95/max',np.median(plan).round(1),np.percentile(plan,95).round(1),plan.max().round(1),'n',len(plan))
print('M5 rejections total',main[main.controller=='M5'].rej.sum(),'updates',sum(len(x) for x in T[T.controller=='M5'].mpc_ms))
pickle.dump(lat,open(os.path.join(ROOT,"data","intermediate","lat.pkl"),"wb"))
ab=pd.concat([abl, main[(main.controller.isin(['M4','M5']))&(main.scenario.isin(['S4','S5','S6']))].assign(config=lambda d:d.controller.map({'M4':'SAC only','M5':'full'}))])
abs_=ab.groupby('config').agg(n=('status','size'),succ=('status',lambda s:(s=='success').mean()*100),coll=('status',lambda s:(s=='collision').mean()*100),to=('status',lambda s:(s=='timeout').mean()*100),dmin=('dmin',lambda x:1000*np.median(x)),rej=('rej','mean'),T=('T',lambda x:np.median(x)))
abs_.to_csv(f"{R}/ablation_summary.csv"); print(abs_.round(2))
ps=pay.groupby(['controller','payload']).agg(k=('status',lambda s:(s=='success').sum()),coll=('status',lambda s:(s=='collision').sum()),n=('status','size')).reset_index()
ps[['lo','hi']]=[wilson(k,n) for k,n in zip(ps.k,ps.n)]; ps['pct']=100*ps.k/ps.n; ps.to_csv(f"{R}/payload_summary.csv",index=False); print(ps.pivot(index='payload',columns='controller',values='pct').round(0)); print(ps.pivot(index='payload',columns='controller',values='coll'))
sd=seeds.groupby('seed').agg(succ=('status',lambda s:(s=='success').mean()*100),coll=('status',lambda s:(s=='collision').mean()*100)); sd.to_csv(f"{R}/seed_summary.csv"); print(sd.round(1), sd.succ.mean().round(1), sd.succ.std().round(1))
# ===== notebook cell 36
import os, pathlib
from figstyle import *
import sys, matplotlib.pyplot as plt, importlib
from matplotlib.ticker import AutoMinorLocator, NullLocator, NullFormatter
from matplotlib.patches import Circle
import xmpc_sim as X, fig3_render as F3; importlib.reload(F3)
apply_figure_style(frame="boxed", font="DejaVu Sans", sizes=(9,8,7))
FD=OUTFIG
def origin(ax,minor=True):
    set_frame(ax,'boxed'); ax.tick_params(direction='in',which='both',top=True,right=True)
    if minor: ax.xaxis.set_minor_locator(AutoMinorLocator()); ax.yaxis.set_minor_locator(AutoMinorLocator())
def save(fig,name):
    fig.savefig(f"{FD}/{name}.jpg",dpi=600,pil_kwargs={'quality':95}); f=render_check(fig,final_width_in=7.2,min_pt=6.5); print(name,{k:v for k,v in f.items() if v}); plt.close(fig)
CC=dict(M1='#7f7f7f',M2='#8073ac',M3='#d9822b',M4='#1f6fb2',M5='#6a3d9a'); CM=dict(M1='o',M2='v',M3='s',M4='^',M5='D')
NM=dict(M1='M1 Taught',M2='M2 RRT*',M3='M3 MPC-only',M4='M4 SAC-only',M5='M5 SAC–X-MPC')
SD=os.path.join(ROOT,"models","sac")
logs=[json.load(open(f"{SD}/trainlog_seed{s}.json"))['log'] for s in range(5)]
# Fig14 training
fig,axs=plt.subplots(1,3,figsize=(7.2,2.7),gridspec_kw=dict(wspace=0.55))
st=np.array([r['step'] for r in logs[0]])/1e3
for key,ax,lab,col in [('ret',axs[0],'training return (last 20 episodes)','#1f6fb2')]:
    M=np.array([[r[key] for r in L] for L in logs])
    for row in M: ax.plot(st,row,color=col,lw=0.5,alpha=0.35)
    ax.fill_between(st,M.mean(0)-M.std(0),M.mean(0)+M.std(0),color=col,alpha=0.2,lw=0); ax.plot(st,M.mean(0),color=col,lw=1.5)
    origin(ax); ax.set_xlabel('environment steps (×10$^3$)'); ax.set_ylabel(lab)
ax=axs[1]
for key,col,lab in [('val_success','#6a3d9a','success'),('val_collision','#b2182b','collision')]:
    M=100*np.array([[r[key] for r in L] for L in logs]); ax.fill_between(st,np.clip(M.mean(0)-M.std(0),0,100),np.clip(M.mean(0)+M.std(0),0,100),color=col,alpha=0.2,lw=0); ax.plot(st,M.mean(0),color=col,lw=1.4,label=lab)
origin(ax); ax.set_xlabel('environment steps (×10$^3$)'); ax.set_ylabel('validation rate (%), 30 scenes'); ax.set_ylim(0,102); ax.legend(loc='center right',fontsize=6.5,frameon=False)
ax=axs[2]; M=np.array([[r['alpha'] for r in L[1:]] for L in logs]); ax.plot(st[1:],M.T,color='#d9822b',lw=0.6,alpha=0.4); ax.plot(st[1:],np.nanmean(M,0),color='#d9822b',lw=1.5)
ax.set_yscale('log'); set_frame(ax,'boxed'); ax.tick_params(direction='in',which='both',top=True,right=True); ax.yaxis.set_minor_formatter(NullFormatter()); ax.set_xlabel('environment steps (×10$^3$)'); ax.set_ylabel('temperature α (log)')
ax.set_yticks([0.02,0.05,0.1,0.2]); ax.set_yticklabels(['0.02','0.05','0.1','0.2'])
for a_,l in zip(axs,'abc'): panel_letter(a_,l,dx=-0.32)
save(fig,"Fig14")
# Fig15 success/collision Wilson
fig,axs=plt.subplots(1,2,figsize=(7.2,2.8),gridspec_kw=dict(wspace=0.08)); S=summ.set_index('controller')
for ax,o,lab,xl in [(axs[0],'success','task success (%) — higher = better',(60,102)),(axs[1],'collision','collision incidence (%) — lower = better',(-1,32))]:
    for i,c in enumerate(C):
        ax.errorbar(S[o+'_pct'][c],i,xerr=[[S[o+'_pct'][c]-S[o+'_lo'][c]],[S[o+'_hi'][c]-S[o+'_pct'][c]]],fmt=CM[c],color=CC[c],ms=6,capsize=3,lw=1.2,mec='black',mew=0.5)
        ax.text(S[o+'_pct'][c],i-0.28,f"{S[o][c]}/{S['n'][c]}",va='bottom',ha='center',fontsize=6.8)
    ax.set_yticks(range(5)); ax.set_yticklabels([NM[c] for c in C]); ax.set_ylim(4.6,-0.8); origin(ax); ax.yaxis.set_minor_locator(NullLocator()); ax.set_xlabel(lab); ax.set_xlim(*xl)
axs[1].set_yticklabels([]); panel_letter(axs[0],'a',dx=-0.5); panel_letter(axs[1],'b',dx=-0.05)
save(fig,"Fig15")
# Fig16 trajectories S6 + heatmap
LG=pickle.load(open(f"{R}/logged_S6.pkl","rb")); scn=LG['scene']
fig=plt.figure(figsize=(7.2,6.2)); gs=fig.add_gridspec(2,1,height_ratios=[1.25,1],hspace=0.35)
a=fig.add_subplot(gs[0]); a.set_aspect('equal'); origin(a)
for o in scn['obs']:
    if not np.any(o['v']): a.add_patch(Circle(o['p0'],o['r'],fc='#8c8c8c',ec='#333333',lw=0.8)); a.add_patch(Circle(o['p0'],o['r']+X.RBODY,fc='none',ec='#555555',ls=':',lw=0.8))
    else:
        for tt,al in [(0,0.12),(1,0.25),(2,0.4),(3,0.55)]:
            a.add_patch(Circle(o['p0']+o['v']*tt,o['r'],fc='#4d7f72',alpha=al,ec='none')); a.text(*(o['p0']+o['v']*tt+np.array([0,o['r']+0.015])),f'{tt} s',fontsize=6.5,ha='center',color='#2f5048')
for c in C:
    r,rec=LG['logs'][c]; P=np.r_[[scn['start']],[[q_['x'],q_['y']] for q_ in rec]]
    a.plot(P[:,0],P[:,1],color=CC[c],lw=1.3,marker=CM[c],ms=2.5,markevery=5,label=f"{NM[c]}: {r['status']}, {r['T']:.1f} s")
    if r['status']=='collision': a.plot(*P[-1],'x',color='#b2182b',ms=8,mew=2)
a.plot(*scn['start'],'ko',ms=4); a.plot(*scn['goal'],'k*',ms=9); a.text(scn['start'][0]+0.02,scn['start'][1]-0.06,'start',fontsize=7); a.text(scn['goal'][0]+0.03,scn['goal'][1]-0.06,'goal (offset)',fontsize=7)
a.set_xlim(0,1.5); a.set_ylim(0,1.2); a.set_xlabel('x (m)'); a.set_ylabel('y (m)'); a.legend(loc='upper left',bbox_to_anchor=(1.02,1.0),fontsize=6.6,frameon=False); panel_letter(a,'a',dx=-0.12)
b=fig.add_subplot(gs[1]); Mh=sc.loc[C].values
im=b.imshow(Mh,cmap='viridis',vmin=0,vmax=100,aspect='auto')
for i in range(5):
    for j in range(8): b.text(j,i,f'{Mh[i,j]:.0f}',ha='center',va='center',fontsize=7,color='white' if Mh[i,j]<60 else 'black')
b.set_xticks(range(8)); b.set_xticklabels(sc.columns); b.set_yticks(range(5)); b.set_yticklabels([NM[c] for c in C]); b.set_xlabel('scenario (30 matched trials each)'); b.tick_params(direction='in')
cb=fig.colorbar(im,ax=b,pad=0.02); cb.set_label('task success (%)'); panel_letter(b,'b',dx=-0.2)
save(fig,"Fig16")
# Fig17 distributions + trade-off
fig=plt.figure(figsize=(7.2,5.2)); gs=fig.add_gridspec(2,2,hspace=0.45,wspace=0.35)
a=fig.add_subplot(gs[0,0]); b=fig.add_subplot(gs[0,1]); c=fig.add_subplot(gs[1,:])
for ax,col,lab,flt,scale in [(a,'dmin','minimum clearance (mm)',lambda d:d[d.status!='collision'],1000),(b,'T','cycle time (s)',lambda d:d[d.status=='success'],1)]:
    data=[scale*flt(main[main.controller==c_])[col].values for c_ in C]
    vp=ax.violinplot(data,positions=range(5),showextrema=False,widths=0.8)
    for body,c_ in zip(vp['bodies'],C): body.set_facecolor(CC[c_]); body.set_alpha(0.35); body.set_edgecolor(CC[c_])
    ax.boxplot(data,positions=range(5),widths=0.18,showfliers=False,medianprops=dict(color='black',lw=1.2),patch_artist=True,boxprops=dict(facecolor='white'))
    ax.set_xticks(range(5)); ax.set_xticklabels(C); origin(ax); ax.xaxis.set_minor_locator(NullLocator()); ax.set_ylabel(lab)
a.axhline(30,color='#b2182b',ls='--',lw=0.9); a.text(4.45,36,'$d_{req}$',color='#b2182b',fontsize=7,ha='right')
a.set_yscale('log'); a.yaxis.set_minor_formatter(NullFormatter()); a.set_yticks([1,3,10,30,100,300]); a.set_yticklabels(['1','3','10','30','100','300']); a.set_ylim(0.5,600)
goodness_arrow(a,'higher = better',loc='upper left'); goodness_arrow(b,'lower = better',loc='upper left'); b.set_ylim(2.0,5.2)
for c_ in C:
    r_=ct.set_index('controller').loc[c_]; sp=summ.set_index('controller').loc[c_]
    c.errorbar(r_.T_med,sp.success_pct,xerr=[[r_.T_med-r_.T_q1],[r_.T_q3-r_.T_med]],fmt=CM[c_],color=CC[c_],ms=8+0.5*sp.collision_pct,mec='black',mew=0.6,capsize=3,lw=1.1)
off=dict(M1=(0.04,-3.5),M2=(0.04,1.2),M3=(-0.5,1.6),M4=(0.06,-3.5),M5=(0.06,1.6))
for c_ in C:
    r_=ct.set_index('controller').loc[c_]; sp=summ.set_index('controller').loc[c_]
    c.text(r_.T_med+off[c_][0],sp.success_pct+off[c_][1],f"{NM[c_]} ({sp.collision_pct:.1f} % coll.)",fontsize=7)
origin(c); c.set_xlabel('median cycle time of successful trials (s), IQR whiskers'); c.set_ylabel('task success (%)'); c.set_xlim(2.2,4.4); c.set_ylim(70,97)
panel_letter(a,'a',dx=-0.2); panel_letter(b,'b',dx=-0.2); panel_letter(c,'c',dx=-0.09)
save(fig,"Fig17")
# Fig18 latency, budget, ablation, seeds
fig=plt.figure(figsize=(7.2,5.4)); gs=fig.add_gridspec(2,2,hspace=0.55,wspace=0.42)
a=fig.add_subplot(gs[0,0]); b=fig.add_subplot(gs[0,1]); c=fig.add_subplot(gs[1,0]); d_=fig.add_subplot(gs[1,1])
for c_,lab in [('M3','M3 MPC-only (per update)'),('M5','M5 SAC–X-MPC (per update)')]:
    s=np.sort(lat[c_]['tot']); a.plot(s,np.arange(1,len(s)+1)/len(s),color=CC[c_],lw=1.4,label=lab)
s=np.sort(plan); a.plot(s,np.arange(1,len(s)+1)/len(s),color=CC['M2'],lw=1.4,ls='--',label='M2 RRT* (per plan)')
a.axvline(80,color='#b2182b',ls=':',lw=0.9); a.text(74,0.4,'80 ms deadline',fontsize=7,color='#b2182b',rotation=90,ha='right')
a.set_xscale('log'); a.set_xlim(3,250); set_frame(a,'boxed'); a.tick_params(direction='in',which='both',top=True,right=True); a.xaxis.set_minor_formatter(NullFormatter())
a.set_xticks([3,10,30,100]); a.set_xticklabels(['3','10','30','100']); a.set_xlabel('computation time (ms, log)'); a.set_ylabel('cumulative fraction'); a.legend(loc='lower right',fontsize=6.2,frameon=False)
comp=[(c_,np.median(lat[c_]['sac']) if len(lat[c_]['sac']) else 0,np.median(lat[c_]['mpc']) if len(lat[c_]['mpc']) else 0,np.median(lat[c_]['sup']) if len(lat[c_]['sup']) else 0) for c_ in ['M3','M4','M5']]
left=np.zeros(3)
for k,(col,lab) in enumerate([('#1f6fb2','SAC inference'),('#d9822b','MPC solve'),('#6a3d9a','supervisor check')]):
    v=np.array([x[k+1] for x in comp]); b.barh(range(3),v,left=left,color=col,edgecolor='black',lw=0.5,label=lab,height=0.55); left+=v
for i,x in enumerate(comp): b.text(left[i]+0.3,i,f"{sum(x[1:]):.2f} ms",va='center',fontsize=6.8)
b.set_yticks(range(3)); b.set_yticklabels(['M3','M4','M5']); origin(b); b.yaxis.set_minor_locator(NullLocator()); b.set_xlabel('median computation per update (ms)'); b.legend(loc='upper right',fontsize=6.3,frameon=False); b.set_xlim(0,26); b.set_ylim(-0.5,3.3)
abl_order=['SAC only','no risk term','no supervisor','full']; A_=abs_.loc[abl_order]; x=np.arange(4); w=0.38
c.bar(x-w/2,A_.succ,w,color='#6a3d9a',edgecolor='black',lw=0.5,label='success'); c.bar(x+w/2,A_.coll,w,color='#b2182b',edgecolor='black',lw=0.5,hatch='///',label='collision')
for i,(s1,s2) in enumerate(zip(A_.succ,A_.coll)): c.text(i-w/2,s1+1.5,f'{s1:.0f}',ha='center',fontsize=6.5); c.text(i+w/2,s2+1.5,f'{s2:.0f}',ha='center',fontsize=6.5)
c.set_xticks(x); c.set_xticklabels(['SAC\nonly','no risk\nterm','no\nsupervisor','full'],fontsize=7); origin(c); c.xaxis.set_minor_locator(NullLocator()); c.set_ylabel('rate on S4–S6 (%), n = 90'); c.set_ylim(0,118); c.legend(loc='upper left',fontsize=6.5,frameon=False,ncol=2)
SDm=sd.reset_index()
d_.bar(SDm.seed-0.19,SDm.succ,0.38,color='#1f6fb2',edgecolor='black',lw=0.5,label='success'); d_.bar(SDm.seed+0.19,SDm.coll,0.38,color='#b2182b',edgecolor='black',lw=0.5,hatch='///',label='collision')
d_.axhline(SDm.succ.mean(),color='#1f6fb2',ls='--',lw=0.8); d_.text(4.45,SDm.succ.mean()+2,f'mean {SDm.succ.mean():.1f} %',fontsize=6.8,ha='right',color='#1f4f8a')
d_.set_xticks(range(5)); d_.set_xticklabels([f'seed {s}' for s in range(5)],fontsize=7); origin(d_); d_.xaxis.set_minor_locator(NullLocator()); d_.set_ylabel('M4 SAC-only on S1–S8 (%), n = 240'); d_.set_ylim(0,100); d_.legend(loc='center right',fontsize=6.5,frameon=False)
for a_,l in zip([a,b,c,d_],'abcd'): panel_letter(a_,l,dx=-0.22)
save(fig,"Fig18")
# Figure 3 render with simulated M5 path for a nominal S2 scene
sc2=X.make_scenario('S2',np.random.default_rng(7000+100*1+0)); POL=X.SAC(0); _wz=np.load(f"{SD}/actor_seed2_best.npz"); POL.load_actor([_wz[k] for k in _wz.files])
r2,rec2=X.run_episode(sc2,'M5',policy=POL,log=True); P2=np.r_[[sc2['start']],[[q_['x'],q_['y']] for q_ in rec2]]*1000
print('fig3 path',r2['status'],round(r2['T'],1))
F3.render(P2, f"{FD}/Fig03.jpg", obstacles=[(sc2['obs'][0]['p0'][0]*1000, sc2['obs'][0]['p0'][1]*1000, 100)])
print({c_:(stats.wilcoxon(m5['T'].values[((m5.status=='success')&(main[main.controller==c_].set_index(['scenario','trial']).sort_index().status=='success')).values]-main[main.controller==c_].set_index(['scenario','trial']).sort_index()['T'].values[((m5.status=='success')&(main[main.controller==c_].set_index(['scenario','trial']).sort_index().status=='success')).values]).pvalue) for c_ in C[:-1]})
# ===== notebook cell 37
importlib.reload(F3)
F3.render(P2, f"{FD}/Fig03.jpg", obstacles=[(sc2['obs'][0]['p0'][0]*1000, sc2['obs'][0]['p0'][1]*1000, 100)])
mo=main[main.scenario!='S1']
ct2=[]
for c_ in C:
    d=mo[mo.controller==c_]; nc=d[d.status!='collision']
    ct2.append(dict(controller=c_,dmin_med=1000*nc.dmin.median(),dmin_q1=1000*q(nc.dmin,25),dmin_q3=1000*q(nc.dmin,75),dmin_min=1000*nc.dmin.min(),n_nc=len(nc)))
ct2=pd.DataFrame(ct2); ct=ct.drop(columns=['dmin_med','dmin_q1','dmin_q3','dmin_min','n_nc']).merge(ct2,on='controller'); ct.to_csv(f"{R}/table15_continuous.csv",index=False); print(ct.round(2).to_string())
# (Fig17/Fig18 drawing of this cell superseded by cell 38)

# ===== notebook cell 38
plt.close('all'); w=0.38
fig=plt.figure(figsize=(7.2,5.2)); gs=fig.add_gridspec(2,2,hspace=0.45,wspace=0.38)
a=fig.add_subplot(gs[0,0]); b=fig.add_subplot(gs[0,1]); c=fig.add_subplot(gs[1,:])
for ax,col,lab,flt,scale in [(a,'dmin','min. clearance, S2–S8 (mm)',lambda d:d[(d.status!='collision')&(d.scenario!='S1')],1000),(b,'T','cycle time, successes (s)',lambda d:d[d.status=='success'],1)]:
    data=[scale*flt(main[main.controller==c_])[col].values for c_ in C]
    vp=ax.violinplot(data,positions=range(5),showextrema=False,widths=0.8)
    for body,c_ in zip(vp['bodies'],C): body.set_facecolor(CC[c_]); body.set_alpha(0.35); body.set_edgecolor(CC[c_])
    ax.boxplot(data,positions=range(5),widths=0.18,showfliers=False,medianprops=dict(color='black',lw=1.2),patch_artist=True,boxprops=dict(facecolor='white'))
    ax.set_xticks(range(5)); ax.set_xticklabels(C); origin(ax); ax.xaxis.set_minor_locator(NullLocator()); ax.set_ylabel(lab)
a.axhline(30,color='#b2182b',ls='--',lw=0.9); a.text(4.45,17,'$d_{req}$',color='#b2182b',fontsize=7,ha='right')
a.set_yscale('log'); a.yaxis.set_minor_formatter(NullFormatter()); a.set_yticks([1,3,10,30,100,300,1000]); a.set_yticklabels(['1','3','10','30','100','300','1000']); a.set_ylim(0.5,2000)
goodness_arrow(a,'higher = better',loc='upper left'); goodness_arrow(b,'lower = better',loc='upper left'); b.set_ylim(2.2,8.4)
for c_ in C:
    r_=ct.set_index('controller').loc[c_]; sp=summ.set_index('controller').loc[c_]
    c.errorbar(r_.T_med,sp.success_pct,xerr=[[r_.T_med-r_.T_q1],[r_.T_q3-r_.T_med]],fmt=CM[c_],color=CC[c_],ms=8,mec='black',mew=0.6,capsize=3,lw=1.1)
for c_ in C:
    r_=ct.set_index('controller').loc[c_]; sp=summ.set_index('controller').loc[c_]
    c.text(r_.T_med+off[c_][0],sp.success_pct+off[c_][1],f"{NM[c_]} ({sp.collision_pct:.1f} % coll.)",fontsize=7)
origin(c); c.set_xlabel('median cycle time of successful trials (s), IQR whiskers'); c.set_ylabel('task success (%)'); c.set_xlim(2.2,4.4); c.set_ylim(72,97)
panel_letter(a,'a',dx=-0.3); panel_letter(b,'b',dx=-0.3); panel_letter(c,'c',dx=-0.09)
save(fig,"Fig17")
fig=plt.figure(figsize=(7.2,5.4)); gs=fig.add_gridspec(2,2,hspace=0.55,wspace=0.42)
a=fig.add_subplot(gs[0,0]); b=fig.add_subplot(gs[0,1]); c=fig.add_subplot(gs[1,0]); d_=fig.add_subplot(gs[1,1])
for c_,lab in [('M3','M3 MPC-only (per update)'),('M5','M5 SAC–X-MPC (per update)')]:
    s=np.sort(lat[c_]['tot']); a.plot(s,np.arange(1,len(s)+1)/len(s),color=CC[c_],lw=1.4,label=lab)
s=np.sort(plan); a.plot(s,np.arange(1,len(s)+1)/len(s),color=CC['M2'],lw=1.4,ls='--',label='M2 RRT* (per plan)')
a.axvline(80,color='#b2182b',ls=':',lw=0.9); a.text(74,0.45,'80 ms deadline',fontsize=7,color='#b2182b',rotation=90,ha='right')
a.set_xscale('log'); a.set_xlim(3,250); a.set_ylim(0,1.03); set_frame(a,'boxed'); a.tick_params(direction='in',which='both',top=True,right=True); a.xaxis.set_minor_formatter(NullFormatter())
a.set_xticks([3,10,30,100]); a.set_xticklabels(['3','10','30','100']); a.set_xlabel('computation time (ms, log)'); a.set_ylabel('cumulative fraction'); a.legend(loc='lower right',fontsize=6.2,frameon=False)
left=np.zeros(3)
for k,(col,lab) in enumerate([('#1f6fb2','SAC inference'),('#d9822b','MPC solve'),('#6a3d9a','supervisor check')]):
    v=np.array([x_[k+1] for x_ in comp]); b.barh(range(3),v,left=left,color=col,edgecolor='black',lw=0.5,label=lab,height=0.55); left+=v
for i,x_ in enumerate(comp): b.text(max(left[i],1.0)+0.4,i,f"{sum(x_[1:]):.2f} ms",va='center',fontsize=6.8)
b.set_yticks(range(3)); b.set_yticklabels(['M3','M4','M5']); origin(b); b.yaxis.set_minor_locator(NullLocator()); b.set_xlabel('median computation per update (ms)'); b.legend(loc='upper right',fontsize=6.3,frameon=False); b.set_xlim(0,26); b.set_ylim(-0.5,3.4)
xx=np.arange(4)
c.bar(xx-w/2,A_.succ,w,color='#6a3d9a',edgecolor='black',lw=0.5,label='success'); c.bar(xx+w/2,A_.coll,w,color='#b2182b',edgecolor='black',lw=0.5,hatch='///',label='collision')
for i,(s1,s2) in enumerate(zip(A_.succ,A_.coll)): c.text(i-w/2,s1+1.5,f'{s1:.0f}',ha='center',fontsize=6.5); c.text(i+w/2,s2+1.5,f'{s2:.0f}',ha='center',fontsize=6.5)
c.set_xticks(xx); c.set_xticklabels(['SAC\nonly','no risk\nterm','no\nsupervisor','full'],fontsize=7); origin(c); c.xaxis.set_minor_locator(NullLocator()); c.set_ylabel('rate on S4–S6 (%)'); c.set_ylim(0,122); c.legend(loc='upper left',fontsize=6.5,frameon=False,ncol=2)
d_.bar(SDm.seed-0.19,SDm.succ,0.38,color='#1f6fb2',edgecolor='black',lw=0.5,label='success'); d_.bar(SDm.seed+0.19,SDm.coll,0.38,color='#b2182b',edgecolor='black',lw=0.5,hatch='///',label='collision')
d_.axhline(SDm.succ.mean(),color='#1f6fb2',ls='--',lw=0.8); d_.text(-0.4,SDm.succ.mean()+3,f'mean {SDm.succ.mean():.1f} %',fontsize=6.8,color='#1f4f8a')
d_.set_xticks(range(5)); d_.set_xticklabels([f'seed {s}' for s in range(5)],fontsize=7); origin(d_); d_.xaxis.set_minor_locator(NullLocator()); d_.set_ylabel('SAC-only rate, S1–S8 (%)'); d_.set_ylim(0,118); d_.legend(loc='upper right',fontsize=6.5,frameon=False,ncol=2)
for a_,l in zip([a,b,c,d_],'abcd'): panel_letter(a_,l,dx=-0.22)
save(fig,"Fig18")
# ===== notebook cell 39
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
apply_figure_style(frame="none", font="DejaVu Sans", sizes=(9,8,7))
fig=plt.figure(figsize=(7.2,3.2)); ax=fig.add_axes([0,0,1,1]); ax.set_xlim(0,100); ax.set_ylim(0,45); ax.axis('off')
def gbox(x,y,w_,h,t,fc,tc='white',fs=7.5,b=True): ax.add_patch(FancyBboxPatch((x,y),w_,h,boxstyle="round,pad=0,rounding_size=1.2",fc=fc,ec=fc)); ax.text(x+w_/2,y+h/2,t,ha='center',va='center',color=tc,fontsize=fs,fontweight='bold' if b else 'normal',linespacing=1.3)
def garr(p,q_,c='#333333'): ax.add_patch(FancyArrowPatch(p,q_,arrowstyle='-|>',mutation_scale=11,color=c,lw=1.6))
ax.text(50,42,'Explainable SAC–X-MPC with supervisory command validation',ha='center',fontsize=10,fontweight='bold')
gbox(1,16,13,14,'Dynamic\nworkcell\nstate',"#4d7f72"); gbox(18,24,14,10,'SAC\nproposal',"#1f6fb2"); gbox(18,8,14,12,'X-MPC\nclearance\nconstraints',"#d9822b")
gbox(36,12,13,18,'Supervisor\naccept /\nreject',"#6a3d9a"); gbox(53,22,12,8,'Robot\ncommand','#e9e2f0','black'); gbox(53,9,12,8,'Hold /\ndecelerate','#fbe3e3','black')
garr((14,26),(18,29)); garr((14,20),(18,14)); garr((25,24),(25,20),'#1f6fb2'); garr((32,14),(36,18),'#d9822b'); garr((49,24),(53,26),'#6a3d9a'); garr((49,17),(53,13),'#b2182b')
gbox(18,1,47,5,'Decision record: cost terms · active constraints · clearance/TTC · reason codes','#efefef','black',fs=6.8,b=False)
ia=fig.add_axes([0.73,0.16,0.25,0.62])
cp=summ.set_index('controller').loc[C,'collision_pct'].values
ia.barh(range(5),cp,color=[CC[c_] for c_ in C],edgecolor='black',lw=0.5)
for i,v in enumerate(cp): ia.text(v+0.6,i,f'{v:.1f} %',va='center',fontsize=6.5)
ia.set_yticks(range(5)); ia.set_yticklabels(['Taught','RRT*','MPC-only','SAC-only','SAC–X-MPC'],fontsize=6.5); ia.invert_yaxis(); ia.set_xlim(0,32)
ia.set_xlabel('collision incidence (%)',fontsize=6.8); ia.tick_params(labelsize=6.5,direction='in'); ia.set_title('Simulation, 1200 matched trials',fontsize=7)
for s_ in ia.spines.values(): s_.set_visible(True)
fig.savefig(f"{FD}/GA.jpg",dpi=600,pil_kwargs={'quality':95}); plt.close(fig)
# ===== notebook cell 40
import os, pathlib, json, numpy as np
from figstyle import *
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator, NullFormatter
apply_figure_style(frame="boxed", font="DejaVu Sans", sizes=(9,8,7))
SD=os.path.join(ROOT,"models","sac"); FD=OUTFIG
def origin(ax):
    set_frame(ax,'boxed'); ax.tick_params(direction='in',which='both',top=True,right=True); ax.xaxis.set_minor_locator(AutoMinorLocator()); ax.yaxis.set_minor_locator(AutoMinorLocator())
# Methods:
# 1. Training logs of five SAC seeds (validation every 2000 steps on 30 fixed scenes) are loaded.
# 2. Thin lines are seeds; thick lines the across-seed mean; bands the mean ± 1 SD.
# 3. Panel c shows the entropy temperature on a log scale.
logs=[json.load(open(f"{SD}/trainlog_seed{s}.json"))['log'] for s in range(5)]
st=np.array([r['step'] for r in logs[0]])/1e3
fig,axs=plt.subplots(1,3,figsize=(7.2,2.7),gridspec_kw=dict(wspace=0.55))
M=np.array([[r['ret'] for r in L] for L in logs])
for row in M: axs[0].plot(st,row,color='#1f6fb2',lw=0.5,alpha=0.35)
axs[0].fill_between(st,M.mean(0)-M.std(0),M.mean(0)+M.std(0),color='#1f6fb2',alpha=0.2,lw=0); axs[0].plot(st,M.mean(0),color='#1f6fb2',lw=1.5)
origin(axs[0]); axs[0].set_xlabel('environment steps (×10$^3$)'); axs[0].set_ylabel('training return (last 20 episodes)')
ax=axs[1]
for key,col,lab in [('val_success','#6a3d9a','success'),('val_collision','#b2182b','collision')]:
    M=100*np.array([[r[key] for r in L] for L in logs]); ax.fill_between(st,np.clip(M.mean(0)-M.std(0),0,100),np.clip(M.mean(0)+M.std(0),0,100),color=col,alpha=0.2,lw=0); ax.plot(st,M.mean(0),color=col,lw=1.4,label=lab)
origin(ax); ax.set_xlabel('environment steps (×10$^3$)'); ax.set_ylabel('validation rate (%), 30 scenes'); ax.set_ylim(0,125); ax.set_yticks([0,20,40,60,80,100])
ax.legend(loc='upper center',ncol=2,fontsize=6.5,frameon=False)
ax=axs[2]; M=np.array([[r['alpha'] for r in L[1:]] for L in logs]); ax.plot(st[1:],M.T,color='#d9822b',lw=0.6,alpha=0.4); ax.plot(st[1:],np.nanmean(M,0),color='#d9822b',lw=1.5)
ax.set_yscale('log'); set_frame(ax,'boxed'); ax.tick_params(direction='in',which='both',top=True,right=True); ax.yaxis.set_minor_formatter(NullFormatter()); ax.set_xlabel('environment steps (×10$^3$)'); ax.set_ylabel('temperature α (log)')
ax.set_yticks([0.02,0.05,0.1,0.2]); ax.set_yticklabels(['0.02','0.05','0.1','0.2'])
for a_,l in zip(axs,'abc'): panel_letter(a_,l,dx=-0.32)
fig.savefig(f"{FD}/Fig14.jpg",dpi=600,pil_kwargs={'quality':95}); print({k:v for k,v in render_check(fig,final_width_in=7.2,min_pt=6.5).items() if v}); plt.close(fig)