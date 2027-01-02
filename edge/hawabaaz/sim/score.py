import numpy as np
from multiprocessing import Pool
from bend import *
z = np.load(__import__("os").environ.get("BRAIN", "brains.npz")); th, fx, hu = z["ai"], z["fixed"], z["hunch"]; AI = lambda o, f: brain(th, o, f); FIX = lambda o, f: 1 / (1 + np.exp(-fx[:8]))
MODES = {"fans off": (lambda o, f: np.zeros(8), dict()), "best fixed fan setting": (FIX, dict()), "simple hand-written rule, 0.05 s": ((lambda o, f: brain(hu, o, f)), dict(delay=.05)), "AI on the box, 0.05 s": (AI, dict(delay=.05)), "AI over good internet, 0.25 s": (AI, dict(delay=.25)), "AI over poor internet, 0.6 s + dropouts": (AI, dict(delay=.6, drop=.25))}
def one(a): n, s = a; p, k = MODES[n]; return n, *play(p, 50000 + s, **k)
if __name__ == "__main__":
    with Pool(12) as P: R = P.map(one, [(n, s) for n in MODES for s in range(30)], chunksize=5)
    off = np.mean([r[2] for r in R if r[0] == "fans off"])
    for n in MODES: q = np.array([r[1:] for r in R if r[0] == n]); print(f"{n:42s} smoke caught by the filter {100*q[:,0].mean():3.0f}% (worst run {100*q[:,0].min():3.0f}%) | smoke at the school {100*q[:,1].mean()/off:4.0f}% | fan effort {100*q[:,2].mean():3.0f}%")
