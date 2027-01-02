import numpy as np, time, json
from multiprocessing import Pool
from bend import *
def cost(a):
    th, seeds, kind = a; pol = (lambda o, f: brain(th, o, f)) if kind == "ai" else (lambda o, f: 1 / (1 + np.exp(-th[:8])))
    z = np.array([play(pol, int(s)) for s in seeds]); return -z[:, 0].mean() + 1.0 * z[:, 1].mean() + .03 * z[:, 2].mean()
def es(kind, P, iters, pop, rng):
    m = np.zeros(NP if kind == "ai" else 8); m[:] = 0
    sg = .35
    if kind == 'ai': m = hunch()
    tail = []
    for it in range(iters):
        sd = rng.integers(0, 10**6, 2); E = rng.normal(size=(pop // 2, len(m))); E = np.r_[E, -E]; c = np.array(P.map(cost, [(m + sg * e, sd, kind) for e in E], chunksize=1)); o = np.argsort(c)[:pop // 4]; w = np.log(len(o) + 1) - np.log(np.arange(1, len(o) + 1)); w /= w.sum()
        m = m + sg * (w[:, None] * E[o]).sum(0) * 1.5; sg *= .965; tail.append(m.copy())
        if it % 6 == 0 or it == iters - 1: print(kind, it, round(c.mean(), 3), round(c.min(), 3), flush=True)
    return np.mean(tail[-10:], 0)
if __name__ == "__main__":
    t = time.time(); rng = np.random.default_rng(0)
    with Pool(12) as P: fx = es("fixed", P, 5, 24, rng); ai = es("ai", P, 42, 60, rng)
    np.savez("brains.npz", ai=ai, fixed=fx, hunch=hunch()); print("trained in %.0f s, %d numbers in the brain" % (time.time() - t, NP))
