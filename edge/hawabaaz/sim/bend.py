"""Smoke bending in a 60 x 40 cm box. 8 small fans on the walls, a camera's-eye view, a tiny trained brain."""
import numpy as np
from scipy.fft import dctn, idctn
from scipy.ndimage import map_coordinates
LX, LY = 0.6, 0.4; FX = np.array([.17, .25, .33, .41]); SCHOOL = np.array([.50, .20]); RS = .035; MOUTH = .05; TAU = .25   # fan spin-up, s
class Box:
    def __init__(s, seed, nx=60, ny=40, dt=.05, T=12., gust=1.0):
        s.nx, s.ny, s.dt, s.N = nx, ny, dt, int(T / dt); s.h = LX / nx; r = s.r = np.random.default_rng(seed)
        s.X, s.Y = np.meshgrid((np.arange(nx) + .5) * s.h, (np.arange(ny) + .5) * s.h); s.J, s.I = np.meshgrid(np.arange(nx), np.arange(ny))
        s.u = np.zeros((ny, nx)); s.v = np.zeros((ny, nx)); s.c = np.zeros((ny, nx)); s.f = np.zeros(8); s.now = .2
        kx, ky = np.pi * np.arange(nx) / nx, np.pi * np.arange(ny) / ny; s.L = (2 * np.cos(kx)[None] - 2 + 2 * np.cos(ky)[:, None] - 2) / s.h**2; s.L[0, 0] = 1
        col = np.array([np.exp(-((s.X - x) / .022)**2) for x in FX]); reach = lambda d: np.exp(-(d / .20)**2)
        s.P = np.concatenate([col * reach(s.Y), -col * reach(LY - s.Y)])              # 0-3 blow up from the floor, 4-7 down from the ceiling
        a = np.zeros(s.N); w = np.zeros(s.N); k = dt / 1.6                            # wandering wind direction and speed
        for i in range(1, s.N): a[i] = a[i-1] * (1 - k) + np.sqrt(2 * k) * r.normal(); w[i] = w[i-1] * (1 - k) + np.sqrt(2 * k) * r.normal()
        s.ang = gust * np.radians(9) * a; s.spd = .22 * (1 + .18 * np.clip(w, -2, 2)); s.ph = r.uniform(0, 6.28, (6, 3)); s.straw = 1 / (1 + np.exp((.085 - s.X) / .006)); s.src = np.exp(-(((s.X - .05) / .014)**2 + ((s.Y - .20) / .012)**2)); 
        side = np.array([1, -1, 1, -1]) * r.choice([-1, 1]); y = .20 + side * r.uniform(.07, .115, 4); tt = np.arange(s.N) * dt
        s.sy = np.interp(tt, [0, 3.4, 4.0, 6.6, 7.2, 9.8, 10.4, 99], [y[0], y[0], y[1], y[1], y[2], y[2], y[3], y[3]])   # the filter; the school sits on the opposite side
    def adv(s, q, U, V, order=1, mode="nearest"): return map_coordinates(q, [s.I - V * s.dt / s.h, s.J - U * s.dt / s.h], order=order, mode=mode)
    def step(s, i, cmd):
        s.f += s.dt / TAU * (np.clip(cmd, 0, 1) - s.f); U, V = s.spd[i] * np.cos(s.ang[i]), s.spd[i] * np.sin(s.ang[i]); t = i * s.dt
        u, v = s.adv(s.u, s.u + U, s.v + V), s.adv(s.v, s.u + U, s.v + V)
        v = v + s.dt * 1.9 * np.tensordot(s.f, s.P, 1)
        for k, (p1, p2, p3) in enumerate(s.ph):                                       # room turbulence
            q = 14 + 9 * k; v = v + s.dt * .035 * np.sin(q * (s.X - .2 * t) + p1) * np.cos(q * s.Y + p2 + t); u = u + s.dt * .025 * np.cos(q * (s.Y) + p3) * np.sin(q * (s.X - .2 * t) + p2)
        u, v = u * (1 - .5 * s.dt), v * (1 - .5 * s.dt)
        v[0] = np.maximum(v[0], 0); v[-1] = np.minimum(v[-1], 0)
        dv = np.zeros_like(u); dv[:, 1:-1] = (u[:, 2:] - u[:, :-2]) / (2 * s.h); dv[1:-1] += (v[2:] - v[:-2]) / (2 * s.h)
        p = dctn(dv, type=2) / s.L; p[0, 0] = 0; p = idctn(p, type=2); gy, gx = np.gradient(p, s.h); s.u, s.v = (u - gx) * s.straw, (v - gy) * s.straw
        m0 = s.c.sum() - (s.c[:, -1] * np.clip(s.u[:, -1] + U, 0, None)).sum() * s.dt / s.h                     # smoke can leave, never vanish
        n = np.clip(s.adv(s.c, s.u + U, s.v + V, 3, "constant"), 0, None); s.c = n * np.clip(m0 / (n.sum() + 1e-9), .7, 1.4) * (1 - .05 * s.dt) + s.dt * 14 * s.src; s.c[:, -2:] *= .5
        s.now = s.sy[i]; gx = int(SCHOOL[0] / s.h); ys = s.Y[:, 0]; flux = s.c[:, gx] * np.clip(s.u[:, gx] + U, 0, None); inn = np.abs(ys - s.now) < MOUTH
        s.c[inn, gx + 1:gx + 4] *= .25                                                # the filter swallows what reaches it
        s.sm = ((s.X - SCHOOL[0])**2 + (s.Y - (LY - s.now))**2) < RS**2; return flux[inn].sum() * s.h, 14 * s.src.sum() * s.h**2, s.c[s.sm].mean()
    def see(s):
        """What a cheap camera gives: for 6 vertical strips, how much smoke, where its middle is, how wide."""
        out = []
        for k in range(6):
            b = s.c[:, int((.06 + .075 * k) / s.h):int((.06 + .075 * (k + 1)) / s.h)].sum(1); m = b.sum() + 1e-6; y = (b * s.Y[:, 0]).sum() / m; out += [min(m * s.h * s.h * 3e2, 2), (y - s.now) * 8, np.sqrt((b * (s.Y[:, 0] - y)**2).sum() / m) * 12]
        return np.array(out + [(s.now - .2) * 10, 1.0])
NF = 20; NP = NF * 4
FLIP = np.array([1., -1, 1] * 6 + [-1, 1])                                        # seen in a mirror, "above" becomes "below"
def brain(th, o, f): w = th.reshape(4, NF); return 1 / (1 + np.exp(-np.concatenate([w @ (o * FLIP), w @ o])))   # floor fans are the ceiling fans' mirror image
def hunch():
    m = np.zeros(NP); m[NF - 1::NF] = -1.2
    for k in range(4):
        for q in (3, 4, 5): m[NF * k + 3 * q + 1] = .7
    return m
def play(policy, seed, delay=.06, drop=0., gust=1.0, **kw):
    """Returns: share of ALL smoke released that the filter caught, smoke at the school, fan effort."""
    b = Box(seed, gust=gust, **kw); lag = int(round(delay / b.dt)); H = []; got = tot = sch = use = 0.; n = 0; cmd = np.zeros(8); off = -1; r = np.random.default_rng(seed + 999)
    for i in range(b.N):
        H.append(b.see())
        if drop and r.random() < drop * b.dt: off = i + int(r.uniform(1, 3) / b.dt)
        if i > off and i >= lag: cmd = policy(H[i - lag], b.f)
        g, f, c = b.step(i, cmd)
        if i * b.dt > 2.5: got += g; tot += f; sch += c; use += b.f.mean(); n += 1
    return got / tot, sch / n, use / n
