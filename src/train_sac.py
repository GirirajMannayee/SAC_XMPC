"""Train one SAC seed in the planar workcell simulation; saves actor weights and a training log."""
import sys, os, json, time, numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import xmpc_sim as X

def validate(agent, scenes):
    out = {'success': 0, 'collision': 0, 'timeout': 0}
    for sc in scenes:
        r = X.run_episode(sc, 'M4', policy=agent)
        out[r['status']] += 1
    return out

def train(seed, steps, outdir, val_every=2000, warmup=3000):
    rng = np.random.default_rng(1000 + seed)
    vrng = np.random.default_rng(424242)                       # fixed validation scenes (training distribution)
    val_scenes = [X.training_scenario(vrng) for _ in range(30)]
    ag = X.SAC(seed)
    log = []; ep_ret = 0.0; ep_rets = []; best = (-1, None)
    sc = X.training_scenario(rng); pl = X.Plant(sc); a_prev = np.zeros(2)
    s = X.observe(pl.p, pl.v, sc, pl.t, a_prev); ql = alpha = ent = np.nan
    t0 = time.time()
    for step in range(1, steps + 1):
        a = rng.uniform(-1, 1, 2) if step < warmup else ag.act(s)
        p_prev = pl.p.copy()
        status, d, dw = pl.step(X.action_to_u(a, pl.v, pl.p, sc['goal']))
        r = X.sac_reward(p_prev, pl.p, pl.v, sc, pl.t, a, a_prev, status, d, dw)
        s2 = X.observe(pl.p, pl.v, sc, pl.t, a)
        ag.store(s, a, r, s2, 1.0 if status in ('collision', 'success') else 0.0)
        ep_ret += r; s = s2; a_prev = np.asarray(a)
        if status is not None:
            ep_rets.append(ep_ret); ep_ret = 0.0
            sc = X.training_scenario(rng); pl = X.Plant(sc); a_prev = np.zeros(2); s = X.observe(pl.p, pl.v, sc, pl.t, a_prev)
        if step >= warmup:
            ql, alpha, ent = ag.update()
        if step % val_every == 0:
            v = validate(ag, val_scenes)
            row = dict(seed=seed, step=step, ret=float(np.mean(ep_rets[-20:])) if ep_rets else np.nan, val_success=v['success'] / 30,
                       val_collision=v['collision'] / 30, val_timeout=v['timeout'] / 30, qloss=float(ql), alpha=float(alpha), entropy=float(ent), wall_s=time.time() - t0)
            log.append(row); print(json.dumps(row), flush=True)
            if v['success'] > best[0]:
                best = (v['success'], [w.copy() for w in ag.get_weights()], step)
    np.savez(os.path.join(outdir, f'actor_seed{seed}_final.npz'), *ag.get_weights())
    np.savez(os.path.join(outdir, f'actor_seed{seed}_best.npz'), *best[1])
    json.dump(dict(log=log, best_step=best[2], best_val_success=best[0] / 30), open(os.path.join(outdir, f'trainlog_seed{seed}.json'), 'w'))

if __name__ == '__main__':
    train(int(sys.argv[1]), int(sys.argv[2]), sys.argv[3])
