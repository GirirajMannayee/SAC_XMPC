"""Constraint-layer benchmark (manuscript Section 5.1, Tables 12-13, Figs. 9-13).

Planar double-integrator TCP model; a deterministic goal-directed surrogate proposal stands in
for the learned policy. Compares: surrogate proposal only ('prop'), MPC-only ('mpc'),
proposal + MPC ('hybrid') and proposal + MPC + supervisor ('hybrid_sup') on 60 matched scenes,
then runs the deadline stress test, the horizon/clearance sweep and the perturbation attribution.

Usage:  python src/constraint_layer_benchmark.py [OUTDIR]      (default: data/benchmark)
Runtime: about 20-40 min on two CPU cores (SciPy SLSQP, interpreted).
"""
import numpy as np, time, json, os, sys, pickle, copy, pandas as pd
from scipy.optimize import minimize
DT=0.1; T_END=7.0; VMAX=0.6; UMAX=3.0; GOAL=np.array([1.25,0.90]); START=np.array([0.25,0.30])
RBODY=0.06  # inflated TCP/tool radius (m)

def obstacles_at(obs,t):
    return [(o['p0']+o['v']*t, o['r']) for o in obs]

def clear(p,obs,t):
    return min(np.linalg.norm(p-c)-r-RBODY for c,r in obstacles_at(obs,t)) if obs else 9.9

def proposal(x,v,obs,t):
    # surrogate learned proposal: goal-directed velocity reference + weak repulsion (stand-in for SAC)
    e=GOAL-x; vref=1.5*e
    for c,r in obstacles_at(obs,t):
        d=np.linalg.norm(x-c)-r-RBODY
        if d<0.12: vref+=0.02*(x-c)/np.linalg.norm(x-c)/max(d,0.01)
    n=np.linalg.norm(vref); vref=vref*min(1,VMAX/n) if n>0 else vref
    return np.clip((vref-v)/0.3,-UMAX,UMAX)

def rollout(x,v,U):
    P=[];V=[]
    for u in U:
        x=x+DT*v+0.5*DT**2*u; v=v+DT*u; P.append(x); V.append(v)
    return np.array(P),np.array(V)

def risk_terms(P,V,obs,t0,sd=0.08,sT=1.0,kap=0.5):
    R=np.zeros(len(P)); D=np.zeros(len(P))
    for k,(p,vv) in enumerate(zip(P,V)):
        tk=t0+(k+1)*DT; dmin=9.9
        for o in obs:
            c=o['p0']+o['v']*tk; d=np.linalg.norm(p-c)-o['r']-RBODY; dmin=min(dmin,d)
            n=(c-p)/max(np.linalg.norm(c-p),1e-6); vc=np.dot(vv-o['v'],n)
            ttc=d/vc if vc>1e-6 and d>0 else np.inf
            R[k]+=np.exp(-max(d,0)/sd)+(kap*np.exp(-ttc/sT) if np.isfinite(ttc) else 0)
        D[k]=dmin
    return R,D

W=dict(e=4.0,u=0.01,s=0.02,r=0.6,a=0.08,f=20.0)
def mpc(x,v,obs,t,uprop,uprev,N,dreq,wa,warm):
    def unpack(z): return z.reshape(N,2)
    def terms(z):
        U=unpack(z); P,V=rollout(x,v,U); R,_=risk_terms(P,V,obs,t)
        dU=np.diff(np.vstack([uprev,U]),axis=0)
        return dict(track=W['e']*np.sum((P[:-1]-GOAL)**2), effort=W['u']*np.sum(U**2),
                    smooth=W['s']*np.sum(dU**2), risk=W['r']*np.sum(R),
                    policy=wa*np.sum((U-uprop)**2), terminal=W['f']*np.sum((P[-1]-GOAL)**2))
    f=lambda z: sum(terms(z).values())
    cons=[]
    if obs: cons.append({'type':'ineq','fun':lambda z: risk_terms(*rollout(x,v,unpack(z)),obs,t)[1]-dreq})
    cons.append({'type':'ineq','fun':lambda z: (VMAX**2-np.sum(rollout(x,v,unpack(z))[1]**2,axis=1))})
    t0=time.perf_counter()
    res=minimize(f,warm.ravel(),method='SLSQP',bounds=[(-UMAX,UMAX)]*(2*N),constraints=cons,options={'maxiter':60,'ftol':1e-5})
    st=(time.perf_counter()-t0)*1e3
    U=unpack(res.x); P,V=rollout(x,v,U); _,D=risk_terms(P,V,obs,t)
    return U,res,st,terms(res.x),D

def scenario(rng,kind):
    obs=[]
    if kind in('static','mixed'):
        obs.append(dict(p0=np.array([0.72+rng.uniform(-0.05,0.05),0.58+rng.uniform(-0.05,0.05)]),v=np.zeros(2),r=0.11))
    if kind in('moving','mixed'):
        sp=rng.uniform(0.10,0.22); y0=rng.uniform(0.62,0.78); x0=rng.uniform(0.10,0.25) if kind=='moving' else rng.uniform(1.25,1.4)
        dirn=1 if kind=='moving' else -1
        obs.append(dict(p0=np.array([x0 if dirn==1 else x0, y0]),v=np.array([dirn*sp,-0.05*dirn]),r=0.08))
    return obs

def episode(obs,mode,N=8,dreq=0.03,deadline=100.0,log=False,wa=None):
    x=START.copy(); v=np.zeros(2); uprev=np.zeros(2); warm=np.zeros((N,2)); t=0.0
    rec=[]; rej=0; st_list=[]; dmin_traj=9.9; path=0.0; status='timeout'
    if wa is None: wa = 0.0 if mode=='mpc' else W['a']
    while t<T_END-1e-9:
        up=proposal(x,v,obs,t)
        if mode=='prop':
            u=up; info=None
        else:
            U,res,st,tm,D=mpc(x,v,obs,t,up,uprev,N,dreq,wa,warm); st_list.append(st)
            u=U[0]; accept=True; reason='accept'
            if mode=='hybrid_sup':
                vnext=v+DT*u
                if not res.success and (obs and D.min()<dreq-2e-3): accept=False; reason='infeasible'
                elif obs and D.min()<dreq-2e-3: accept=False; reason='residual'
                elif np.linalg.norm(vnext)>VMAX+1e-3: accept=False; reason='bound'
                elif st>deadline: accept=False; reason='deadline'
            if not accept:
                rej+=1; u=np.clip(-v/DT*0.5,-UMAX,UMAX); warm=np.zeros((N,2))
            else:
                warm=np.vstack([U[1:],U[-1:]])
            info=dict(tm=tm,act_clear=int(obs!=[] and D.min()<dreq+1e-3),act_vel=int(np.max(np.linalg.norm(rollout(x,v,U)[1],axis=1))>VMAX-1e-3),
                      act_u=int(np.max(np.abs(U))>UMAX-1e-3),st=st,reason=reason,dpred=D.min() if obs else 9.9)
        xn=x+DT*v+0.5*DT**2*u; vn=v+DT*u
        path+=np.linalg.norm(xn-x); x,v=xn,vn; t+=DT; uprev=u
        d=clear(x,obs,t); dmin_traj=min(dmin_traj,d)
        if log: rec.append(dict(t=t,x=x[0],y=x[1],vx=v[0],vy=v[1],ux=u[0],uy=u[1],upx=up[0],upy=up[1],dmin=d,**({} if info is None else {k:(vv if not isinstance(vv,dict) else None) for k,vv in info.items() if k!='tm'}),**({} if info is None else {('J_'+k):val for k,val in info['tm'].items()})))
        if d<0: status='collision'; break
        if np.linalg.norm(x-GOAL)<0.02 and np.linalg.norm(v)<0.05: status='success'; break
    return dict(status=status,T=t,dmin=dmin_traj,path=path,rej=rej,st=st_list,err=np.linalg.norm(x-GOAL)),rec



def main(outdir="data/benchmark"):
    global GOAL
    outdir=os.path.abspath(outdir); C=os.path.join(outdir,"intermediate")
    os.makedirs(C,exist_ok=True); os.chdir(outdir)
    rng=np.random.default_rng(2026)
    modes=['prop','mpc','hybrid','hybrid_sup']; kinds=['static','moving','mixed']
    rows=[]; solve=[]
    t0=time.time()
    for kind in kinds:
        for i in range(20):
            obs=scenario(rng,kind)
            for m in modes:
                r,_=episode(obs,m)
                rows.append(dict(mode=m,kind=kind,trial=i,status=r['status'],T=r['T'],dmin=r['dmin'],path=r['path'],rej=r['rej'],err=r['err']))
                solve+= [dict(mode=m,kind=kind,ms=s) for s in r['st']]
    df=pd.DataFrame(rows); sv=pd.DataFrame(solve)
    df.to_csv("benchmark_trials.csv",index=False); sv.to_csv(os.path.join(C,"solve_times.csv"),index=False)
    print("elapsed s",round(time.time()-t0,1))
    print(df.groupby(['mode','status']).size().unstack(fill_value=0))
    print(df.groupby('mode')[['dmin','T','path','rej']].median().round(3))
    print(sv.groupby('mode').ms.describe(percentiles=[.5,.95]).round(2))
    # ---- deadline stress test, horizon-clearance sweep and logged episode
    print(df.groupby(['kind','mode','status']).size().unstack(fill_value=0))
    print("total rejections:",df.groupby('mode').rej.sum().to_dict())
    print(sv.groupby(['mode','kind']).ms.quantile([.5,.95]).unstack().round(1))
    # deadline stress
    rng2=np.random.default_rng(7); stress=[]
    for i in range(15):
        obs=scenario(rng2,'mixed')
        for dl,m in [(1e9,'hybrid'),(30.0,'hybrid_sup'),(20.0,'hybrid_sup')]:
            r,_=episode(obs,m,deadline=dl)
            stress.append(dict(trial=i,deadline=dl,mode=m,status=r['status'],T=r['T'],dmin=r['dmin'],rej=r['rej'],nsolve=len(r['st'])))
    stress=pd.DataFrame(stress); stress.to_csv("benchmark_deadline_stress.csv",index=False)
    print(stress.groupby(['deadline','mode']).agg(succ=('status',lambda s:(s=='success').sum()),coll=('status',lambda s:(s=='collision').sum()),rej=('rej','sum'),nsolve=('nsolve','sum'),T=('T','median'),dmin=('dmin','min')))
    # sweep
    rng3=np.random.default_rng(11); scen=[scenario(rng3,'mixed') for _ in range(8)]
    sw=[]
    for N in [4,6,8,12]:
        for dq in [0.01,0.03,0.05]:
            for i,obs in enumerate(scen):
                r,_=episode(obs,'hybrid_sup',N=N,dreq=dq,deadline=80.0)
                sw.append(dict(N=N,dreq=dq,trial=i,status=r['status'],T=r['T'],dmin=r['dmin'],rej=r['rej'],st95=np.percentile(r['st'],95),stmed=np.median(r['st'])))
    sw=pd.DataFrame(sw); sw.to_csv("benchmark_sensitivity.csv",index=False)
    print(sw.groupby(['N','dreq']).agg(succ=('status',lambda s:(s=='success').mean()),T=('T','mean'),dmin=('dmin','min'),st95=('st95','median'),rej=('rej','sum')).round(3))
    # logged episode
    rng4=np.random.default_rng(3); obs_log=scenario(rng4,'mixed')
    logs={}
    for m in ['prop','mpc','hybrid_sup']:
        r,rec=episode(obs_log,m,log=True,deadline=80.0); logs[m]=(r,pd.DataFrame(rec))
        print(m,r['status'],round(r['T'],2),round(r['dmin'],4))
    pickle.dump(dict(obs=obs_log,logs=logs),open(os.path.join(C,"logged_episode.pkl"),"wb"))
    for m in logs: logs[m][1].to_csv(f"episode_{m}.csv",index=False)
    print(time.strftime('%X'))
    # ---- perturbation attribution of the logged supervised-hybrid episode
    from scipy.stats import spearmanr
    obs=obs_log; ep=logs['hybrid_sup'][1]
    groups=['goal error','obstacle position','obstacle velocity','own velocity']
    att=[]
    x=START.copy(); v=np.zeros(2); uprev=np.zeros(2); N=8
    for _,row in ep.iterrows():
        t=row.t-DT; x=np.array([row.x-DT*row.vx+0.5*DT**2*row.ux, 0]) # placeholder, replaced below
    att=[]
    # replay exact states from log: state before command k is previous row's (x,y,vx,vy)
    states=[(START.copy(),np.zeros(2),np.zeros(2),0.0)]
    for i in range(len(ep)-1):
        r=ep.iloc[i]; states.append((np.array([r.x,r.y]),np.array([r.vx,r.vy]),np.array([r.ux,r.uy]),r.t))
    import copy
    for k,(x,v,uprev,t) in enumerate(states):
        up=proposal(x,v,obs,t); U0,res,st,tm,D=mpc(x,v,obs,t,up,uprev,N,0.03,W['a'],np.zeros((N,2)))
        base=U0[0]; rec={'t':t+DT}
        for gname in groups:
            dl=[]
            for sgn in (+1,-1):
                o2=copy.deepcopy(obs); x2=x.copy(); v2=v.copy()
                G0=GOAL.copy()
                if gname=='goal error': GOAL=G0+sgn*np.array([0.02,0.02])
                if gname=='obstacle position':
                    for o in o2: o['p0']=o['p0']+sgn*np.array([0.02,0.02])
                if gname=='obstacle velocity':
                    for o in o2: o['v']=o['v']+sgn*np.array([0.02,0.02]) if np.any(o['v']) else o['v']
                if gname=='own velocity': v2=v+sgn*np.array([0.02,0.02])
                up2=proposal(x2,v2,o2,t); U2,_,_,_,_=mpc(x2,v2,o2,t,up2,uprev,N,0.03,W['a'],np.zeros((N,2)))
                GOAL=G0; dl.append(np.linalg.norm(U2[0]-base)/0.02)
            rec[gname]=np.mean(dl)
        rec.update({('J_'+kk):vv for kk,vv in tm.items()}); rec['dpred']=D.min(); att.append(rec)
    att=pd.DataFrame(att)
    A=att[groups].div(att[groups].sum(axis=1),axis=0); att[[g_+'_share' for g_ in groups]]=A.values
    att.to_csv("benchmark_attribution.csv",index=False)
    rho=[spearmanr(A.iloc[i],A.iloc[i+1]).correlation for i in range(len(A)-1)]
    print(A.describe().round(3)); print("median consecutive-step Spearman rho:",np.nanmedian(rho).round(3),"IQR",np.nanpercentile(rho,[25,75]).round(3))
    pd.DataFrame({'rho':rho}).to_csv(os.path.join(C,"attr_rho.csv"),index=False)
    # solve time per N from sweep
    print(sw.groupby('N')[['stmed','st95']].median().round(1))

if __name__=="__main__":
    main(sys.argv[1] if len(sys.argv)>1 else "data/benchmark")
