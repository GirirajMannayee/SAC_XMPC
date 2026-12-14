"""Reduced-order planar simulation of the SAC–X-MPC workcell study.

TCP motion in the horizontal plane of a 1500 x 1200 mm cell, double-integrator
kinematics with optional first-order actuator lag (payload effect), circular
static and moving obstacles, five controllers (M1 taught path, M2 RRT*,
M3 MPC-only, M4 SAC-only, M5 SAC + X-MPC + supervisor) and a NumPy SAC.
"""
import numpy as np, time
from scipy.optimize import minimize

DT = 0.1; T_END = 8.0; VMAX = 0.6; UMAX = 3.0; RBODY = 0.06
XLIM = (0.0, 1.5); YLIM = (0.0, 1.2); WALL = 0.03
START = np.array([0.25, 0.30]); GOAL = np.array([1.25, 0.90])
START_B = np.array([0.25, 0.90]); GOAL_B = np.array([1.25, 0.30])   # held-out arrangement (S8)
GOAL_TOL = 0.02; VEL_TOL = 0.05; TAU_U = 0.2
SCEN = ['S1', 'S2', 'S3', 'S4', 'S5', 'S6', 'S7', 'S8']

# ------------------------------------------------------------------ scenarios
def _crosser(rng, start, goal, frac=None, tc=None, r=0.08):
    """Moving obstacle whose path crosses the start-goal line near a fraction of it."""
    frac = rng.uniform(0.35, 0.65) if frac is None else frac
    c = start + frac * (goal - start) + rng.normal(0, 0.03, 2)
    path_dir = (goal - start) / np.linalg.norm(goal - start)
    perp = np.array([-path_dir[1], path_dir[0]])
    ang = rng.uniform(-np.pi / 6, np.pi / 6)
    d = np.cos(ang) * perp + np.sin(ang) * path_dir
    d *= rng.choice([-1, 1])
    sp = rng.uniform(0.10, 0.25)
    tc = rng.uniform(1.0, 2.6) if tc is None else tc
    return dict(p0=c - d * sp * tc, v=d * sp, r=r)

def _static(rng, start, goal, frac, r=0.10, jit=0.04, lat=0.0):
    path_dir = (goal - start) / np.linalg.norm(goal - start)
    perp = np.array([-path_dir[1], path_dir[0]])
    c = start + frac * (goal - start) + perp * lat + rng.normal(0, jit, 2)
    return dict(p0=c, v=np.zeros(2), r=r)

def make_scenario(sid, rng):
    s, g, obs, m = START.copy(), GOAL.copy(), [], 1.0
    if sid == 'S2':
        obs = [_static(rng, s, g, 0.47)]
    elif sid == 'S3':
        obs = [_static(rng, s, g, 0.37, r=0.09, jit=0.03, lat=0.03), _static(rng, s, g, 0.67, r=0.09, jit=0.03, lat=-0.03)]
    elif sid == 'S4':
        obs = [_crosser(rng, s, g)]
    elif sid == 'S5':
        obs = [_crosser(rng, s, g, frac=rng.uniform(0.3, 0.45)), _crosser(rng, s, g, frac=rng.uniform(0.55, 0.7))]
    elif sid == 'S6':
        g = g + rng.uniform(-0.05, 0.05, 2)
        obs = [_static(rng, s, g, 0.47), _crosser(rng, s, g, frac=rng.uniform(0.6, 0.75))]
    elif sid == 'S7':
        m = rng.uniform(0.5, 3.0)
        obs = [_static(rng, s, g, 0.47), _crosser(rng, s, g, frac=rng.uniform(0.6, 0.75))]
    elif sid == 'S8':
        s, g = START_B.copy(), GOAL_B.copy()
        obs = [_static(rng, s, g, 0.45), _crosser(rng, s, g, frac=rng.uniform(0.6, 0.75))]
    return dict(sid=sid, start=s, goal=g, obs=obs, payload=m)

def training_scenario(rng):
    """Curriculum-style random scene: nominal start/goal +/- 50 mm, 0-2 static, 0-2 moving."""
    s = START + rng.uniform(-0.05, 0.05, 2); g = GOAL + rng.uniform(-0.05, 0.05, 2)
    obs = []
    for _ in range(rng.integers(0, 3)):
        obs.append(_static(rng, s, g, rng.uniform(0.3, 0.7), r=rng.uniform(0.07, 0.11), lat=rng.uniform(-0.08, 0.08)))
    for _ in range(rng.integers(0, 3)):
        obs.append(_crosser(rng, s, g))
    return dict(sid='train', start=s, goal=g, obs=obs, payload=1.0)

def payload_params(m):
    """Plant effect of payload m (kg): actuator lag and acceleration derating (model mismatch)."""
    tau = 0.03 * m
    scale = 1.0 / (1.0 + 0.25 * max(m - 1.0, 0.0))
    return tau, scale

def obs_at(sc, t):
    return [(o['p0'] + o['v'] * t, o['r'], o['v']) for o in sc['obs']]

def clearance(p, sc, t):
    d = 9.9
    for c, r, _ in obs_at(sc, t):
        d = min(d, np.linalg.norm(p - c) - r - RBODY)
    dw = min(p[0] - XLIM[0], XLIM[1] - p[0], p[1] - YLIM[0], YLIM[1] - p[1]) - RBODY
    return d, dw

# ------------------------------------------------------------------ plant
class Plant:
    def __init__(self, sc):
        self.sc = sc; self.p = sc['start'].copy(); self.v = np.zeros(2); self.a = np.zeros(2); self.t = 0.0
        self.tau, self.scale = payload_params(sc['payload'])
    def step(self, u_cmd):
        u = np.clip(u_cmd, -UMAX * self.scale, UMAX * self.scale)
        self.a = u if self.tau <= 0 else self.a + (u - self.a) * DT / (self.tau + DT)
        self.p = self.p + DT * self.v + 0.5 * DT ** 2 * self.a
        self.v = self.v + DT * self.a
        sp = np.linalg.norm(self.v)
        if sp > VMAX * 1.05: self.v *= VMAX * 1.05 / sp            # drive speed saturation
        self.t += DT
        d, dw = clearance(self.p, self.sc, self.t)
        if d < 0 or dw < 0: return 'collision', d, dw
        if np.linalg.norm(self.p - self.sc['goal']) < GOAL_TOL and np.linalg.norm(self.v) < VEL_TOL: return 'success', d, dw
        if self.t >= T_END - 1e-9: return 'timeout', d, dw
        return None, d, dw

# ------------------------------------------------------------------ SAC observation
def observe(p, v, sc, t, a_prev):
    goal = sc['goal']
    feats = []
    ol = []
    for c, r, ov in obs_at(sc, t):
        d = np.linalg.norm(p - c) - r - RBODY
        ol.append((d, c, ov))
    ol.sort(key=lambda z: z[0])
    for k in range(2):
        if k < len(ol):
            d, c, ov = ol[k]
            feats += [*(c - p), *((ov - v) / VMAX), min(d, 1.0), 1.0]
        else:
            feats += [0, 0, 0, 0, 1.0, 0.0]
    walls = [p[0] - XLIM[0], XLIM[1] - p[0], p[1] - YLIM[0], YLIM[1] - p[1]]
    return np.array([*(goal - p), *(v / VMAX), *feats, *a_prev, *np.minimum(walls, 0.5)], dtype=np.float64)

OBS_DIM = 2 + 2 + 12 + 2 + 4; ACT_DIM = 2

K_PRIOR = 1.5; RES_GAIN = 0.6

def action_to_u(a, v, p, goal):
    """Residual policy: goal-directed velocity prior plus a learned residual (fraction RES_GAIN of VMAX)."""
    vp = K_PRIOR * (goal - p); n = np.linalg.norm(vp)
    if n > VMAX: vp *= VMAX / n
    vref = vp + RES_GAIN * VMAX * np.asarray(a); n = np.linalg.norm(vref)
    if n > VMAX: vref *= VMAX / n
    return np.clip((vref - v) / TAU_U, -UMAX, UMAX)

def sac_reward(p_prev, p, v, sc, t, a, a_prev, status, d, dw):
    """Shaped reward of Eq. (13) adapted to the planar task (progress, time, risk, smoothness, terminal terms)."""
    g = sc['goal']
    e_prev, e = np.linalg.norm(p_prev - g), np.linalg.norm(p - g)
    r = 20.0 * (e_prev - e) - 0.05
    r -= 0.5 * np.exp(-max(min(d, dw), 0) / 0.04)
    r -= 0.05 * float(np.sum((np.asarray(a) - a_prev) ** 2))
    if e < 0.08: r += 0.5 - 2.0 * np.linalg.norm(v) - 8.0 * e   # dwell bonus that rewards stopping on the target
    if status == 'collision': r -= 30.0
    if status == 'success': r += 30.0
    return r

# ------------------------------------------------------------------ NumPy SAC
class MLP:
    def __init__(self, sizes, rng, out_scale=1.0):
        self.W = []; self.b = []
        for i, (a, b) in enumerate(zip(sizes[:-1], sizes[1:])):
            lim = np.sqrt(6 / (a + b)) * (out_scale if i == len(sizes) - 2 else 1.0)
            self.W.append(rng.uniform(-lim, lim, (a, b))); self.b.append(np.zeros(b))
    def params(self): return self.W + self.b
    def set(self, ps):
        n = len(self.W); self.W = [p.copy() for p in ps[:n]]; self.b = [p.copy() for p in ps[n:]]
    def forward(self, x):
        cache = [x]; h = x
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            z = h @ W + b
            h = np.maximum(z, 0) if i < len(self.W) - 1 else z
            cache.append(h)
        return h, cache
    def backward(self, cache, dout):
        gW = [None] * len(self.W); gb = [None] * len(self.b); d = dout
        for i in reversed(range(len(self.W))):
            h_in = cache[i]
            gW[i] = h_in.T @ d; gb[i] = d.sum(0)
            d = d @ self.W[i].T
            if i > 0: d = d * (cache[i] > 0)
        return gW + gb, d

class Adam:
    def __init__(self, params, lr=3e-4, b1=0.9, b2=0.999, eps=1e-8):
        self.lr, self.b1, self.b2, self.eps = lr, b1, b2, eps
        self.m = [np.zeros_like(p) for p in params]; self.v = [np.zeros_like(p) for p in params]; self.t = 0
    def step(self, params, grads):
        self.t += 1
        out = []
        for i, (p, g) in enumerate(zip(params, grads)):
            self.m[i] = self.b1 * self.m[i] + (1 - self.b1) * g
            self.v[i] = self.b2 * self.v[i] + (1 - self.b2) * g * g
            mh = self.m[i] / (1 - self.b1 ** self.t); vh = self.v[i] / (1 - self.b2 ** self.t)
            out.append(p - self.lr * mh / (np.sqrt(vh) + self.eps))
        return out

class SAC:
    def __init__(self, seed, hidden=128, gamma=0.98, tau=0.005, lr=1e-3, batch=256, buffer=200_000):
        self.rng = np.random.default_rng(seed)
        self.actor = MLP([OBS_DIM, hidden, hidden, 2 * ACT_DIM], self.rng, 0.1)
        self.q = [MLP([OBS_DIM + ACT_DIM, hidden, hidden, 1], self.rng) for _ in range(2)]
        self.qt = [MLP([OBS_DIM + ACT_DIM, hidden, hidden, 1], self.rng) for _ in range(2)]
        for a, b in zip(self.qt, self.q): a.set(b.params())
        self.oa = Adam(self.actor.params(), lr); self.oq = [Adam(q.params(), lr) for q in self.q]
        self.log_alpha = np.log(0.2); self.ma = 0.0; self.va = 0.0; self.ta = 0; self.lr = lr
        self.target_ent = -float(ACT_DIM); self.gamma = gamma; self.tau = tau; self.batch = batch
        self.B = dict(s=np.zeros((buffer, OBS_DIM)), a=np.zeros((buffer, ACT_DIM)), r=np.zeros(buffer), s2=np.zeros((buffer, OBS_DIM)), d=np.zeros(buffer))
        self.n = 0; self.cap = buffer; self.ptr = 0
    def _pi(self, s, deterministic=False):
        out, cache = self.actor.forward(s)
        mu, ls = out[:, :ACT_DIM], np.clip(out[:, ACT_DIM:], -5, 2)
        sd = np.exp(ls); eps = np.zeros_like(mu) if deterministic else self.rng.standard_normal(mu.shape)
        u = mu + sd * eps; a = np.tanh(u)
        logp = np.sum(-0.5 * eps ** 2 - ls - 0.5 * np.log(2 * np.pi), 1) - np.sum(np.log(1 - a ** 2 + 1e-6), 1)
        return a, logp, (cache, mu, ls, sd, eps, u, a, out)
    def act(self, s, deterministic=False):
        a, _, _ = self._pi(np.asarray(s)[None], deterministic); return a[0]
    def store(self, s, a, r, s2, d):
        i = self.ptr; self.B['s'][i] = s; self.B['a'][i] = a; self.B['r'][i] = r; self.B['s2'][i] = s2; self.B['d'][i] = d
        self.ptr = (self.ptr + 1) % self.cap; self.n = min(self.n + 1, self.cap)
    def update(self):
        idx = self.rng.integers(0, self.n, self.batch)
        s, a, r, s2, d = (self.B[k][idx] for k in ('s', 'a', 'r', 's2', 'd'))
        alpha = np.exp(self.log_alpha)
        a2, lp2, _ = self._pi(s2)
        qt = np.minimum(*(q.forward(np.hstack([s2, a2]))[0][:, 0] for q in self.qt))
        y = r + self.gamma * (1 - d) * (qt - alpha * lp2)
        ql = []
        for j in range(2):
            qv, cache = self.q[j].forward(np.hstack([s, a]))
            err = qv[:, 0] - y; ql.append(float(np.mean(err ** 2)))
            g, _ = self.q[j].backward(cache, (2 * err / len(err))[:, None])
            self.q[j].set(self.oq[j].step(self.q[j].params(), g))
        # actor
        an, lp, (cache, mu, ls, sd, eps, u, ap, out) = self._pi(s)
        qs = []; grads_a = []
        for j in range(2):
            qv, c = self.q[j].forward(np.hstack([s, an])); qs.append(qv[:, 0])
            _, dx = self.q[j].backward(c, np.ones((len(s), 1)))
            grads_a.append(dx[:, OBS_DIM:])
        pick = (qs[0] <= qs[1])[:, None]
        gQ = np.where(pick, grads_a[0], grads_a[1])
        n = len(s)
        dJdu = (alpha * 2 * ap - gQ * (1 - ap ** 2)) / n
        dmu = dJdu; dls = dJdu * sd * eps - alpha / n
        dls = dls * ((out[:, ACT_DIM:] > -5) & (out[:, ACT_DIM:] < 2))
        g, _ = self.actor.backward(cache, np.hstack([dmu, dls]))
        self.actor.set(self.oa.step(self.actor.params(), g))
        # temperature
        ga = float(np.mean(-alpha * (lp + self.target_ent)))
        self.ta += 1; self.ma = 0.9 * self.ma + 0.1 * ga; self.va = 0.999 * self.va + 0.001 * ga * ga
        self.log_alpha -= self.lr * (self.ma / (1 - 0.9 ** self.ta)) / (np.sqrt(self.va / (1 - 0.999 ** self.ta)) + 1e-8)
        for qt_, q_ in zip(self.qt, self.q):
            qt_.set([(1 - self.tau) * pt + self.tau * p for pt, p in zip(qt_.params(), q_.params())])
        return np.mean(ql), float(np.exp(self.log_alpha)), float(-np.mean(lp))
    def get_weights(self): return [p.copy() for p in self.actor.params()]
    def load_actor(self, ps): self.actor.set(ps)

# ------------------------------------------------------------------ X-MPC
W = dict(e=4.0, u=0.01, s=0.02, r=0.6, a=0.08, f=20.0)

def rollout(x, v, U):
    P = np.empty((len(U), 2)); V = np.empty((len(U), 2))
    for k, u in enumerate(U):
        x = x + DT * v + 0.5 * DT ** 2 * u; v = v + DT * u; P[k] = x; V[k] = v
    return P, V

def risk_and_dist(P, V, sc, t0, sd=0.08, sT=1.0, kap=0.5):
    R = np.zeros(len(P)); D = np.full(len(P), 9.9)
    for o in sc['obs']:
        tk = t0 + DT * np.arange(1, len(P) + 1)
        C = o['p0'][None] + o['v'][None] * tk[:, None]
        diff = C - P; nrm = np.linalg.norm(diff, axis=1)
        d = nrm - o['r'] - RBODY; D = np.minimum(D, d)
        n = diff / np.maximum(nrm, 1e-6)[:, None]
        vc = np.sum((V - o['v'][None]) * n, 1)
        ttc = np.where((vc > 1e-6) & (d > 0), d / np.maximum(vc, 1e-6), np.inf)
        R += np.exp(-np.maximum(d, 0) / sd) + kap * np.exp(-ttc / sT)
    return R, D

def mpc(x, v, sc, t, uprop, uprev, warm, N=8, dreq=0.03, wa=0.08, wr=None, maxiter=60):
    goal = sc['goal']; wr = W['r'] if wr is None else wr
    def terms(z):
        U = z.reshape(N, 2); P, V = rollout(x, v, U); R, _ = risk_and_dist(P, V, sc, t)
        dU = np.diff(np.vstack([uprev, U]), axis=0)
        return dict(track=W['e'] * np.sum((P[:-1] - goal) ** 2), effort=W['u'] * np.sum(U ** 2), smooth=W['s'] * np.sum(dU ** 2),
                    risk=wr * np.sum(R), policy=wa * np.sum((U - uprop) ** 2), terminal=W['f'] * np.sum((P[-1] - goal) ** 2))
    f = lambda z: sum(terms(z).values())
    def cons_all(z):
        U = z.reshape(N, 2); P, V = rollout(x, v, U)
        out = [VMAX ** 2 - np.sum(V ** 2, 1),
               P[:, 0] - XLIM[0] - RBODY - WALL, XLIM[1] - P[:, 0] - RBODY - WALL, P[:, 1] - YLIM[0] - RBODY - WALL, YLIM[1] - P[:, 1] - RBODY - WALL]
        if sc['obs']:
            _, D = risk_and_dist(P, V, sc, t); out.append(D - dreq)
        return np.concatenate(out)
    t0 = time.perf_counter()
    res = minimize(f, warm.ravel(), method='SLSQP', bounds=[(-UMAX, UMAX)] * (2 * N),
                   constraints=[{'type': 'ineq', 'fun': cons_all}], options={'maxiter': maxiter, 'ftol': 1e-5})
    st = (time.perf_counter() - t0) * 1e3
    U = res.x.reshape(N, 2)
    return U, res, st, terms(res.x), cons_all(res.x)

# ------------------------------------------------------------------ controllers
def taught_path(sc):
    """Via points taught for the nominal cell (fixture at its nominal place), shifted by the vision target offset."""
    s, g = sc['start'], sc['goal']
    if sc['sid'] == 'S8':
        via = [START_B, np.array([0.55, 0.55]), np.array([0.95, 0.20]), GOAL_B]   # taught for the S8 nominal layout
    else:
        via = [START, np.array([0.42, 0.72]), np.array([0.95, 0.92]), GOAL]
    via = [p.copy() for p in via]; via[-1] = g.copy()            # user-frame offset applied to the place point
    return via

def path_reference(via, t, vmax=VMAX * 0.9, amax=1.5):
    seg = [np.linalg.norm(b - a) for a, b in zip(via[:-1], via[1:])]; L = sum(seg)
    ta = vmax / amax; da = 0.5 * amax * ta ** 2
    if 2 * da > L:
        ta = np.sqrt(L / amax); vpk = amax * ta; tc = 0.0
    else:
        vpk = vmax; tc = (L - 2 * da) / vmax
    T = 2 * ta + tc
    if t <= ta: sdist, sv = 0.5 * amax * t ** 2, amax * t
    elif t <= ta + tc: sdist, sv = 0.5 * amax * ta ** 2 + vpk * (t - ta), vpk
    elif t <= T: tt = T - t; sdist, sv = L - 0.5 * amax * tt ** 2, amax * tt
    else: sdist, sv = L, 0.0
    acc = 0
    for a, b, l in zip(via[:-1], via[1:], seg):
        if sdist <= acc + l or l == seg[-1] and b is via[-1]:
            f = (sdist - acc) / max(l, 1e-9); dirn = (b - a) / max(l, 1e-9)
            return a + min(max(f, 0), 1) * (b - a), dirn * sv
        acc += l
    return via[-1], np.zeros(2)

def tracking_u(p, v, pr, vr, kp=12.0, kd=6.0):
    return np.clip(kp * (pr - p) + kd * (vr - v), -UMAX, UMAX)

def rrt_star(start, goal, circles, rng, iters=500, step=0.12, rad=0.3, margin=0.02):
    def free(a, b):
        for c, r in circles:
            ab = b - a; L = np.dot(ab, ab)
            tt = 0 if L == 0 else np.clip(np.dot(c - a, ab) / L, 0, 1)
            if np.linalg.norm(a + tt * ab - c) < r + RBODY + margin: return False
        for q in (a, b):
            if not (XLIM[0] + RBODY + WALL <= q[0] <= XLIM[1] - RBODY - WALL and YLIM[0] + RBODY + WALL <= q[1] <= YLIM[1] - RBODY - WALL): return False
        return True
    nodes = [start.copy()]; parent = [-1]; cost = [0.0]
    best = None
    for _ in range(iters):
        q = goal.copy() if rng.uniform() < 0.1 else np.array([rng.uniform(*XLIM), rng.uniform(*YLIM)])
        Nn = np.array(nodes); i = int(np.argmin(np.linalg.norm(Nn - q, axis=1)))
        d = q - nodes[i]; L = np.linalg.norm(d)
        new = q if L <= step else nodes[i] + d / L * step
        if not free(nodes[i], new): continue
        near = np.where(np.linalg.norm(Nn - new, axis=1) < rad)[0]
        bi, bc = i, cost[i] + np.linalg.norm(new - nodes[i])
        for j in near:
            cj = cost[j] + np.linalg.norm(new - nodes[j])
            if cj < bc and free(nodes[j], new): bi, bc = j, cj
        nodes.append(new); parent.append(bi); cost.append(bc); k = len(nodes) - 1
        for j in near:
            cj = bc + np.linalg.norm(nodes[j] - new)
            if cj < cost[j] and free(new, nodes[j]): parent[j] = k; cost[j] = cj
        if np.linalg.norm(new - goal) < 1e-9 or (np.linalg.norm(new - goal) < step and free(new, goal)):
            c_tot = bc + np.linalg.norm(goal - new)
            if best is None or c_tot < best[1]: best = (k, c_tot)
    if best is None: return None
    path = [goal.copy()]; k = best[0]
    while k != -1: path.append(nodes[k]); k = parent[k]
    path = path[::-1]
    # shortcut smoothing
    for _ in range(60):
        if len(path) <= 2: break
        i, j = sorted(rng.choice(len(path), 2, replace=False))
        if j - i > 1 and free(path[i], path[j]): path = path[:i + 1] + path[j:]
    return path

# ------------------------------------------------------------------ episode runner
def run_episode(sc, ctrl, policy=None, rng=None, N=8, dreq=0.03, deadline=80.0, wa=W['a'], wr=None,
                supervisor=True, log=False, keep_warm_on_reject=True):
    rng = np.random.default_rng(0) if rng is None else rng
    pl = Plant(sc); a_prev = np.zeros(2); uprev = np.zeros(2); warm = np.zeros((N, 2))
    rec = []; st_list = []; sac_ms = []; sup_ms = []; plan_ms = []; rej = 0; status = None
    dmin = 9.9; path = 0.0; jerk = 0.0; a_hist = []
    via = taught_path(sc) if ctrl == 'M1' else None
    rrt_path = None; t_plan = -9.0
    while status is None:
        p, v, t = pl.p.copy(), pl.v.copy(), pl.t
        info = {}
        if ctrl == 'M1':
            pr, vr = path_reference(via, t + DT); u = tracking_u(p, v, pr, vr)
        elif ctrl == 'M2':
            need = rrt_path is None or (t - t_plan) >= 0.5
            if rrt_path is not None and not need:
                circles = [(c + ov * 0.4, r + np.linalg.norm(ov) * 0.4) for c, r, ov in obs_at(sc, t)]
                for a_, b_ in zip(rrt_path[:-1], rrt_path[1:]):
                    for c, r in circles:
                        ab = b_ - a_; L = np.dot(ab, ab); tt = 0 if L == 0 else np.clip(np.dot(c - a_, ab) / L, 0, 1)
                        if np.linalg.norm(a_ + tt * ab - c) < r + RBODY: need = True
            if need:
                circles = [(c + ov * 0.25, r + np.linalg.norm(ov) * 0.5) for c, r, ov in obs_at(sc, t)]
                t0 = time.perf_counter(); newp = rrt_star(p, sc['goal'], circles, rng); plan_ms.append((time.perf_counter() - t0) * 1e3)
                t_plan = t
                if newp is not None: rrt_path = newp
            if rrt_path is None:
                u = np.clip(-v / DT, -UMAX, UMAX)
            else:
                # pure pursuit along the remaining path
                P_ = np.array(rrt_path); k = int(np.argmin(np.linalg.norm(P_ - p, axis=1)))
                tgt = P_[min(k + 1, len(P_) - 1)]
                if np.linalg.norm(tgt - p) < 0.06 and k + 2 < len(P_): tgt = P_[k + 2]
                e = sc['goal'] - p; dist_goal = np.linalg.norm(e)
                dirn = (tgt - p) / max(np.linalg.norm(tgt - p), 1e-9)
                spd = min(VMAX * 0.9, 1.5 * dist_goal)
                u = tracking_u(p, v, p, dirn * spd, kp=0.0, kd=1.0 / TAU_U)
        else:
            if ctrl in ('M4', 'M5'):
                s = observe(p, v, sc, t, a_prev); t0 = time.perf_counter()
                a = policy.act(s, deterministic=True); sac_ms.append((time.perf_counter() - t0) * 1e3)
                uprop = action_to_u(a, v, p, sc['goal']); a_prev = np.asarray(a)
            else:
                uprop = np.zeros(2)
            if ctrl == 'M4':
                u = uprop
            else:
                U, res, st, tm, cv = mpc(p, v, sc, t, uprop, uprev, warm, N=N, dreq=dreq, wa=(0.0 if ctrl == 'M3' else wa), wr=wr)
                st_list.append(st); u = U[0]; reason = 'accept'
                if supervisor:
                    t1 = time.perf_counter()
                    Pp, Vp = rollout(p, v, U); _, Dp = risk_and_dist(Pp, Vp, sc, t)
                    if (not res.success) and (sc['obs'] and Dp.min() < dreq - 2e-3): reason = 'infeasible'
                    elif sc['obs'] and Dp.min() < dreq - 2e-3: reason = 'residual'
                    elif np.any(np.abs(U[0]) > UMAX + 1e-6) or np.linalg.norm(v + DT * U[0]) > VMAX + 1e-3: reason = 'bound'
                    elif st > deadline: reason = 'deadline'
                    sup_ms.append((time.perf_counter() - t1) * 1e3)
                if reason != 'accept':
                    rej += 1; u = np.clip(-v / DT * 0.5, -UMAX, UMAX)
                    warm = np.vstack([U[1:], U[-1:]]) if keep_warm_on_reject else np.zeros((N, 2))
                else:
                    warm = np.vstack([U[1:], U[-1:]])
                info = dict(reason=reason, st=st, **{'J_' + k: val for k, val in tm.items()})
        a_hist.append(np.asarray(u).copy())
        status, d, dw = pl.step(u); uprev = np.asarray(u)
        path += np.linalg.norm(pl.p - p); dmin = min(dmin, d)
        if log: rec.append(dict(t=pl.t, x=pl.p[0], y=pl.p[1], vx=pl.v[0], vy=pl.v[1], ux=u[0], uy=u[1], dmin=d, **info))
    A = np.array(a_hist)
    if len(A) > 1: jerk = float(np.sum(np.sum((np.diff(A, axis=0) / DT) ** 2, 1)) * DT)
    out = dict(status=status, T=pl.t, dmin=dmin, path=path, jerk=jerk, rej=rej, final_err=float(np.linalg.norm(pl.p - sc['goal'])),
               mpc_ms=st_list, sac_ms=sac_ms, sup_ms=sup_ms, plan_ms=plan_ms, effort=float(np.sum(A ** 2) * DT))
    return (out, rec) if log else out
