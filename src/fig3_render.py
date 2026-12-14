"""3-D rendering of the conceptual workcell from the manuscript dimensions.

A small painter's-algorithm renderer (orthographic projection, Lambert shading)
drawn with Matplotlib. This is a rendering, not a ROBOGUIDE screenshot.
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon

class Scene:
    def __init__(self, azim=-55, elev=30):
        a, e = np.radians(azim), np.radians(elev)
        self.fwd = -np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])   # camera looks along fwd
        self.right = np.array([-np.sin(a), np.cos(a), 0.0])
        self.up = np.cross(self.right, self.fwd)
        self.light = np.array([-0.35, -0.55, 0.76]); self.light /= np.linalg.norm(self.light)
        self.faces = []; self.lines = []; self.labels = []; self.under = []
    def proj(self, P):
        P = np.atleast_2d(P); return np.c_[P @ self.right, P @ self.up], P @ self.fwd
    def face(self, V, color, alpha=1.0, edge=None, lw=0.3, cull=True, shade=True):
        V = np.asarray(V, float); n = np.cross(V[1] - V[0], V[2] - V[0]); nn = np.linalg.norm(n)
        if nn < 1e-12: return
        n /= nn
        if cull and np.dot(n, self.fwd) > 0: return
        c = np.array(plt.matplotlib.colors.to_rgb(color))
        if shade: c = np.clip(c * (0.55 + 0.5 * abs(np.dot(n, self.light))), 0, 1)
        self.faces.append((V, c, alpha, edge, lw))
    def cuboid(self, x0, y0, z0, dx, dy, dz, color, alpha=1.0, edge='#3a3a3a'):
        X = [x0, x0 + dx]; Y = [y0, y0 + dy]; Z = [z0, z0 + dz]
        v = lambda i, j, k: [X[i], Y[j], Z[k]]
        for f in ([v(0,0,0), v(0,1,0), v(1,1,0), v(1,0,0)], [v(0,0,1), v(1,0,1), v(1,1,1), v(0,1,1)],
                  [v(0,0,0), v(1,0,0), v(1,0,1), v(0,0,1)], [v(0,1,0), v(0,1,1), v(1,1,1), v(1,1,0)],
                  [v(0,0,0), v(0,0,1), v(0,1,1), v(0,1,0)], [v(1,0,0), v(1,1,0), v(1,1,1), v(1,0,1)]):
            self.face(f, color, alpha, edge)
    def cylinder(self, p, q, r, color, n=28, caps=True, alpha=1.0):
        p, q = np.asarray(p, float), np.asarray(q, float); d = q - p; L = np.linalg.norm(d); d /= L
        a = np.array([1.0, 0, 0]) if abs(d[0]) < 0.9 else np.array([0, 1.0, 0])
        e1 = np.cross(d, a); e1 /= np.linalg.norm(e1); e2 = np.cross(d, e1)
        th = np.linspace(0, 2 * np.pi, n + 1)
        ring = lambda c: [c + r * (np.cos(t) * e1 + np.sin(t) * e2) for t in th]
        R0, R1 = ring(p), ring(q)
        for i in range(n):
            self.face([R0[i], R0[i + 1], R1[i + 1], R1[i]], color, alpha, None)
        if caps:
            self.face(R1[:-1][::-1], color, alpha, '#3a3a3a', 0.3); self.face(R0[:-1], color, alpha, '#3a3a3a', 0.3)
    def sphere(self, c, r, color, n=14):
        c = np.asarray(c, float)
        for i in range(n):
            for j in range(2 * n):
                t0, t1 = np.pi * i / n, np.pi * (i + 1) / n; p0, p1 = 2 * np.pi * j / (2 * n), 2 * np.pi * (j + 1) / (2 * n)
                pt = lambda t, p: c + r * np.array([np.sin(t) * np.cos(p), np.sin(t) * np.sin(p), np.cos(t)])
                self.face([pt(t0, p0), pt(t1, p0), pt(t1, p1), pt(t0, p1)], color)
    def line(self, P, color, lw=1.0, ls='-', under=False):
        (self.under if under else self.lines).append((np.asarray(P, float), color, lw, ls))
    def text(self, P, s, **kw): self.labels.append((np.asarray(P, float), s, kw))
    def draw(self, ax, floor=None):
        if floor is not None:
            V, c = floor; xy, _ = self.proj(V); ax.add_patch(Polygon(xy, closed=True, fc=c, ec='#555555', lw=0.6, zorder=0))
        for P, c, lw, ls in self.under:
            xy, _ = self.proj(P); ax.plot(xy[:, 0], xy[:, 1], color=c, lw=lw, ls=ls, zorder=0.5)
        order = sorted(self.faces, key=lambda f: -np.mean(f[0] @ self.fwd))
        for z, (V, c, al, ec, lw) in enumerate(order):
            xy, _ = self.proj(V)
            ax.add_patch(Polygon(xy, closed=True, fc=(*c, al), ec=ec if ec else (*c, al), lw=lw if ec else 0.25, zorder=1 + z * 1e-6))
        for P, c, lw, ls in self.lines:
            xy, _ = self.proj(P); ax.plot(xy[:, 0], xy[:, 1], color=c, lw=lw, ls=ls, zorder=3, solid_capstyle='round')
        for P, s, kw in self.labels:
            xy, _ = self.proj(P); ax.text(xy[0, 0], xy[0, 1], s, zorder=4, **kw)

def ik(base, target, h0=330.0, l1=260.0, l2=360.0):
    """Yaw–shoulder–elbow IK for approximate small-arm proportions (not vendor data)."""
    dx, dy = target[0] - base[0], target[1] - base[1]; yaw = np.arctan2(dy, dx)
    rr = np.hypot(dx, dy); zz = target[2] - h0
    D = np.clip((rr ** 2 + zz ** 2 - l1 ** 2 - l2 ** 2) / (2 * l1 * l2), -1, 1); el = -np.arccos(D)
    sh = np.arctan2(zz, rr) - np.arctan2(l2 * np.sin(el), l1 + l2 * np.cos(el))
    J1 = np.array([base[0], base[1], h0])
    J2 = J1 + l1 * np.array([np.cos(sh) * np.cos(yaw), np.cos(sh) * np.sin(yaw), np.sin(sh)])
    J3 = J2 + l2 * np.array([np.cos(sh + el) * np.cos(yaw), np.cos(sh + el) * np.sin(yaw), np.sin(sh + el)])
    return J1, J2, J3

def render(path_xy, out, obstacles, cart_xy=(400, 775), tcp_pick=None):
    S = Scene(azim=-62, elev=34)
    floor = (np.array([[0, 0, 0], [1500, 0, 0], [1500, 1200, 0], [0, 1200, 0]]), '#ececec')
    # floor grid (100 mm)
    for x in range(100, 1500, 100): S.line([[x, 0, 0], [x, 1200, 0]], '#d4d4d4', 0.4, under=True)
    for y in range(100, 1200, 100): S.line([[0, y, 0], [1500, y, 0]], '#d4d4d4', 0.4, under=True)
    S.cuboid(150, 250, 0, 220, 160, 180, '#8fbf9f')                     # source station
    S.cuboid(1130, 880, 0, 240, 160, 180, '#8fbf9f')                    # destination station
    S.cuboid(235, 305, 180, 50, 50, 45, '#d9822b')                      # workpiece
    for (cx, cy, h) in obstacles:
        S.cuboid(cx - h, cy - h, 0, 2 * h, 2 * h, 320, '#808080')        # fixtures
        th = np.linspace(0, 2 * np.pi, 80); r = h * 1.414 + 60
        S.line(np.c_[cx + r * np.cos(th), cy + r * np.sin(th), np.full(80, 2)], '#b2182b', 0.9, ':', under=True)
    cx, cy = cart_xy
    S.cuboid(cx - 65, cy - 55, 30, 130, 110, 220, '#3b7fc4')              # mobile cart body
    for (wx, wy) in [(-45, -55), (45, -55), (-45, 55), (45, 55)]:
        S.cylinder([cx + wx, cy + wy - 8, 20], [cx + wx, cy + wy + 8, 20], 20, '#2b2b2b', n=14)
    S.line([[150, 700, 1], [1350, 650, 1]], '#1f6fb2', 0.8, '--', under=True); S.line([[150, 840, 1], [1350, 790, 1]], '#1f6fb2', 0.8, '--', under=True)
    # robot
    base = np.array([750.0, 120.0])
    S.cylinder([*base, 0], [*base, 90], 100, '#3c3c3c'); S.cylinder([*base, 90], [*base, 330], 78, '#f2c200')
    tgt = np.array([*path_xy[len(path_xy) // 2], 300.0]) if tcp_pick is None else tcp_pick
    J1, J2, J3 = ik(base, tgt)
    S.sphere(J1, 70, '#f2c200'); S.cylinder(J1, J2, 58, '#f2c200'); S.sphere(J2, 55, '#e0b000'); S.cylinder(J2, J3, 45, '#f2c200')
    S.cylinder(J3, J3 + np.array([0, 0, -80]), 28, '#5a5a5a'); S.cuboid(J3[0] - 35, J3[1] - 12, J3[2] - 125, 70, 24, 45, '#5a5a5a')
    # reach envelope and TCP path
    th = np.linspace(-0.2, np.pi + 0.2, 120); S.line(np.c_[base[0] + 717 * np.cos(th), base[1] + 717 * np.sin(th), np.full(120, 1)], '#3d5a6c', 0.9, '--', under=True)
    P = np.asarray(path_xy); S.line(np.c_[P, np.full(len(P), 300.0)], '#6a3d9a', 2.0)
    S.line(np.c_[P, np.full(len(P), 1.5)], '#6a3d9a', 0.8, ':', under=True)
    for k in (0, len(P) - 1):
        S.line([[*P[k], 1.5], [*P[k], 300.0]], '#6a3d9a', 0.6, ':')
    kw = dict(fontsize=7, ha='center')
    S.text([260, 250, 330], 'source station', **kw); S.text([1250, 880, 330], 'destination station', **kw)
    for (cx_, cy_, h) in obstacles: S.text([cx_, cy_ - h, 420], 'fixture', **kw)
    S.text([cx, cy, 330], 'mobile cart\n(moving obstacle)', color='#1f4f8a', **kw)
    S.text([base[0] - 420, base[1] + 40, 0], '6-axis arm\n(approximate proportions)', **kw)
    S.text([P[-1][0] - 120, P[-1][1] + 60, 420], 'simulated TCP path\nat 300 mm (M5)', color='#4b2a7a', **kw)
    S.text([1500, -60, 0], 'nominal reach\n717 mm (verify)', color='#3d5a6c', **kw)
    
    fig, ax = plt.subplots(figsize=(7.2, 4.9)); ax.set_aspect('equal'); ax.axis('off')
    S.draw(ax, floor)
    # axis triad and scale bar
    o = np.array([-120.0, -120.0, 0.0])
    for v, lab in [([250, 0, 0], 'x'), ([0, 250, 0], 'y'), ([0, 0, 250], 'z')]:
        xy, _ = S.proj(np.vstack([o, o + v])); ax.annotate('', xy=xy[1], xytext=xy[0], arrowprops=dict(arrowstyle='-|>', lw=1.0, color='#333333'))
        ax.plot(*xy.T, alpha=0)
        ax.text(*(xy[1] + (xy[1] - xy[0]) * 0.18), lab, fontsize=7.5, ha='center', va='center')
    xy, _ = S.proj(np.array([[200, -230, 0], [700, -230, 0]])); ax.plot(xy[:, 0], xy[:, 1], color='#333333', lw=1.5)
    ax.text(*xy.mean(0), '500 mm', fontsize=7, ha='center', va='top')
    ax.autoscale_view(); ax.margins(0.02)
    fig.savefig(out, dpi=600, pil_kwargs={'quality': 95}, bbox_inches='tight'); plt.close(fig)
