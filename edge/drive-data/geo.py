"""Location analysis of the drive: road matching and NO2 by road section. Imported by report.py."""
import json, math, os, sqlite3
from collections import Counter, defaultdict
from datetime import datetime, timedelta
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
SION, M = (19.047, 72.8746), 111000
C = math.cos(math.radians(SION[0]))
TRIPS = {"Trip 1": ("19:24", "19:55"), "Trip 2": ("19:57", "20:15"), "Trip 3": ("20:20", "20:37")}
SEC = 200  # metres
xy = lambda la, lo: ((lo - SION[1]) * M * C, (la - SION[0]) * M)
OSM = json.load(open(os.path.join(HERE, "osm_corridor.json")))["elements"]
db = sqlite3.connect(os.path.join(HERE, "airq_2027-01-01.db")); db.row_factory = sqlite3.Row
S = [dict(r) for r in db.execute("SELECT * FROM readings WHERE utc>'2027-01-01T13:31' ORDER BY id")]
for r in S:
    r["ist"] = datetime.fromisoformat(r["utc"]).replace(tzinfo=None) + timedelta(hours=5.5)
    hm = r["ist"].strftime("%H:%M")
    r["trip"] = next((k for k, (a, b) in TRIPS.items() if a <= hm < b), None)
    r["kmh"] = (r["speed_mps"] or 0) * 3.6
    r["x"], r["y"] = xy(r["lat"], r["lon"]) if r["lat"] is not None else (None, None)
    r["rs"] = r["no2_v"] / (3.3 - r["no2_v"])
DRIVE = [r for r in S if r["trip"]]
W = [r for r in DRIVE if r["lat"] is not None and r["x"] > -900]  # main road only: never shows the parking area
# nearest mapped road
seg, tag = [], []
for e in OSM:
    t = e.get("tags", {})
    if e["type"] == "way" and "highway" in t:
        p = [xy(g["lat"], g["lon"]) for g in e["geometry"]]
        for a, b in zip(p, p[1:]):
            seg.append((*a, *b)); tag.append((t.get("name:en") or t.get("name") or "unnamed link", t["highway"], t.get("bridge") == "yes"))
seg = np.array(seg); D = seg[:, 2:] - seg[:, :2]
def snap(r):
    p = np.array([r["x"], r["y"]]) - seg[:, :2]
    u = np.clip((p * D).sum(1) / ((D ** 2).sum(1) + 1e-9), 0, 1)
    q = np.hypot(*(p - u[:, None] * D).T); i = q.argmin()
    return float(q[i]), tag[i]
for r in W: r["off"], r["road"] = snap(r)
# distance along the road: length of the median line through all trips, from its west end
gx = np.arange(-900, 1551, 50); bx = np.array([r["x"] for r in W]); by = np.array([r["y"] for r in W])
gy = np.array([np.median(by[np.abs(bx - g) < 60]) if (np.abs(bx - g) < 60).any() else np.nan for g in gx])
ok = ~np.isnan(gy); gx, gy = gx[ok], gy[ok]; gs = np.r_[0, np.cumsum(np.hypot(np.diff(gx), np.diff(gy)))]
for r in W: r["s"] = float(np.interp(r["x"], gx, gs)); r["sec"] = int(r["s"] // SEC)
# NO2 relative to the same trip, with the straight-line effect of speed and time removed
for k in TRIPS:
    q = [r for r in W if r["trip"] == k]
    L = np.log([r["rs"] for r in q]); med = np.median(L)
    t = np.array([(r["ist"] - q[0]["ist"]).total_seconds() for r in q]); v = np.array([r["kmh"] for r in q])
    A = np.c_[np.ones(len(q)), v, t]; res = L - A @ np.linalg.lstsq(A, L, rcond=None)[0]
    for r, a, b in zip(q, L - med, res): r["rel"], r["adj"] = 100 * (math.exp(a) - 1), 100 * (math.exp(b) - 1)
    d = np.r_[0, np.diff([r["s"] for r in q])]; d = np.convolve(d, np.ones(7) / 7, "same")
    for r, z in zip(q, d): r["dir"] = "E" if z > 0 else "W"
SECT = {}
for n in sorted({r["sec"] for r in W}):
    q = [r for r in W if r["sec"] == n]
    by_trip = {k: [r for r in q if r["trip"] == k] for k in TRIPS}
    SECT[n] = dict(n=len(q), road=Counter(r["road"][0] for r in q if r["road"][0] != "unnamed link").most_common(1), bridge=np.mean([r["road"][2] for r in q]),
        kmh=float(np.median([r["kmh"] for r in q])), v=float(np.median([r["no2_v"] for r in q])),
        rel={k: float(np.median([r["rel"] for r in z])) for k, z in by_trip.items() if len(z) >= 3},
        adj={k: float(np.median([r["adj"] for r in z])) for k, z in by_trip.items() if len(z) >= 3})
# stops of 15 s or more
STOPS, cur = [], []
for r in W + [dict(kmh=99, trip=None)]:
    if r["kmh"] < 3.6 and (not cur or r["trip"] == cur[-1]["trip"]): cur.append(r)
    else:
        if len(cur) >= 8: STOPS.append(cur)
        cur = []
if __name__ == "__main__":
    print("length m", round(gs[-1]), "rows", len(W), "off", np.percentile([r["off"] for r in W], [50, 95]).round(1))
    for n, z in SECT.items(): print(n * SEC, z["n"], z["road"], "br %.1f" % z["bridge"], "km/h %.0f V %.3f" % (z["kmh"], z["v"]), "rel", {k[-1]: round(a, 1) for k, a in z["rel"].items()}, "adj", {k[-1]: round(a, 1) for k, a in z["adj"].items()})
    for k in TRIPS:
        q = [r for r in W if r["trip"] == k]
        print(k, len(q), {d: (sum(r["dir"] == d for r in q), round(float(np.median([r["no2_v"] for r in q if r["dir"] == d])), 3), round(float(np.median([r["kmh"] for r in q if r["dir"] == d])))) for d in "EW"}, "speed corr %.2f" % np.corrcoef([r["kmh"] for r in q], [r["rs"] for r in q])[0, 1])
    m = np.array([r["kmh"] for r in W]); print("speed med/p95/max", np.percentile(m, [50, 95, 100]).round(), "spacing m at median", round(np.median(m) / 3.6 * 2), "stops", [(c[0]["trip"], str(c[0]["ist"])[11:19], len(c) * 2, round(c[0]["s"])) for c in STOPS])
    for lo, hi in ((0, 10), (10, 25), (25, 40), (40, 90)): q = [r["no2_v"] for r in W if lo <= r["kmh"] < hi]; print(lo, hi, len(q), round(float(np.median(q)), 3))
