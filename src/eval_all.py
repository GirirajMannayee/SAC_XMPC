"""Matched-trial evaluation of M1-M5 on S1-S8, ablation, payload sweep and seed variability (planar simulation)."""
import sys, os, json, numpy as np, pickle
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(__file__))
import xmpc_sim as X

OUT = sys.argv[1]; SACDIR = sys.argv[2]; NTRIAL = int(sys.argv[3]) if len(sys.argv) > 3 else 30

def load_policy(path):
    ag = X.SAC(0); w = np.load(path); ag.load_actor([w[k] for k in w.files]); return ag

def select_seed():
    best = None
    for s in range(5):
        f = os.path.join(SACDIR, f'trainlog_seed{s}.json')
        if not os.path.exists(f): continue
        L = json.load(open(f))
        if best is None or L['best_val_success'] > best[1]: best = (s, L['best_val_success'])
    return best

SEL = select_seed()
POL = load_policy(os.path.join(SACDIR, f'actor_seed{SEL[0]}_best.npz'))

def summarise(r):
    m = r['mpc_ms']
    return dict(status=r['status'], T=r['T'], dmin=r['dmin'], path=r['path'], jerk=r['jerk'], effort=r['effort'], final_err=r['final_err'], rej=r['rej'],
                mpc_med=np.median(m) if m else np.nan, mpc_p95=np.percentile(m, 95) if m else np.nan, mpc_max=max(m) if m else np.nan,
                n_upd=len(m), sac_med=np.median(r['sac_ms']) if r['sac_ms'] else np.nan, plan_med=np.median(r['plan_ms']) if r['plan_ms'] else np.nan,
                n_plan=len(r['plan_ms']))

def main_job(args):
    sid, i = args
    sc = X.make_scenario(sid, np.random.default_rng(7000 + 100 * X.SCEN.index(sid) + i))
    rows = []; timing = []
    for c in ['M1', 'M2', 'M3', 'M4', 'M5']:
        r = X.run_episode(sc, c, policy=POL, rng=np.random.default_rng(11 + i))
        rows.append(dict(controller=c, scenario=sid, trial=i, payload=sc['payload'], **summarise(r)))
        timing.append(dict(controller=c, scenario=sid, trial=i, mpc_ms=r['mpc_ms'], sac_ms=r['sac_ms'], sup_ms=r['sup_ms'], plan_ms=r['plan_ms']))
    return rows, timing

def abl_job(args):
    sid, i = args
    sc = X.make_scenario(sid, np.random.default_rng(7000 + 100 * X.SCEN.index(sid) + i))
    rows = []
    for name, kw in [('no risk term', dict(wr=0.0)), ('no supervisor', dict(supervisor=False))]:
        r = X.run_episode(sc, 'M5', policy=POL, rng=np.random.default_rng(11 + i), **kw)
        rows.append(dict(config=name, scenario=sid, trial=i, **summarise(r)))
    return rows

def payload_job(args):
    m, i = args
    sc = X.make_scenario('S7', np.random.default_rng(9000 + i)); sc['payload'] = m
    rows = []
    for c in ['M3', 'M4', 'M5']:
        r = X.run_episode(sc, c, policy=POL, rng=np.random.default_rng(11 + i))
        rows.append(dict(controller=c, payload=m, trial=i, **summarise(r)))
    return rows

def seed_job(args):
    s, sid, i = args
    pol = load_policy(os.path.join(SACDIR, f'actor_seed{s}_best.npz'))
    sc = X.make_scenario(sid, np.random.default_rng(7000 + 100 * X.SCEN.index(sid) + i))
    r = X.run_episode(sc, 'M4', policy=pol)
    return dict(seed=s, scenario=sid, trial=i, status=r['status'])

if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    print('selected seed', SEL, flush=True)
    with Pool(2) as pool:
        res = pool.map(main_job, [(s, i) for s in X.SCEN for i in range(NTRIAL)], chunksize=2)
        rows = [r for a, _ in res for r in a]; timing = [t for _, b in res for t in b]
        json.dump(rows, open(os.path.join(OUT, 'main_rows.json'), 'w')); pickle.dump(timing, open(os.path.join(OUT, 'main_timing.pkl'), 'wb'))
        print('main done', flush=True)
        ab = pool.map(abl_job, [(s, i) for s in ['S4', 'S5', 'S6'] for i in range(NTRIAL)], chunksize=2)
        json.dump([r for a in ab for r in a], open(os.path.join(OUT, 'ablation_rows.json'), 'w')); print('ablation done', flush=True)
        pl = pool.map(payload_job, [(m, i) for m in [0.5, 1.0, 1.5, 2.0, 2.5, 3.0] for i in range(20)], chunksize=2)
        json.dump([r for a in pl for r in a], open(os.path.join(OUT, 'payload_rows.json'), 'w')); print('payload done', flush=True)
        sd = pool.map(seed_job, [(s, sid, i) for s in range(5) for sid in X.SCEN for i in range(NTRIAL)], chunksize=8)
        json.dump(sd, open(os.path.join(OUT, 'seed_rows.json'), 'w')); print('seeds done', flush=True)
    # logged representative episodes (S6, trial 0) for figures
    sc = X.make_scenario('S6', np.random.default_rng(7000 + 100 * 5 + 0))
    logs = {c: X.run_episode(sc, c, policy=POL, rng=np.random.default_rng(11), log=True) for c in ['M1', 'M2', 'M3', 'M4', 'M5']}
    pickle.dump(dict(scene=sc, logs=logs, selected=SEL), open(os.path.join(OUT, 'logged_S6.pkl'), 'wb'))
    print('all done', flush=True)
