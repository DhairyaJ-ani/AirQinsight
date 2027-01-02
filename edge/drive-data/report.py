"""Geotagged drive survey report (PDF). Run with the AirQ backend's Python: it has reportlab and matplotlib."""
import io, json, os
from datetime import datetime, timedelta
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.collections import LineCollection, PolyCollection
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
from geo import DRIVE, HERE, OSM, S, SEC, SECT, STOPS, TRIPS, W, gs, gx, gy, xy

# from: cd backend && python -m ml_engine.mobile.drive 2027-01-01
CHECKS = json.load(open(os.path.join(HERE, "..", "..", "backend", "data", "drives", "2027-01-01_checks.json")))
OUT = os.path.join(HERE, "..", "AirQ_Drive_Survey_2027-01-01.pdf")
INK, MUTED, ACCENT, RULE = "#1b2430", "#5b6675", "#1f4e79", "#d5dbe3"
TC = {"Trip 1": "#1f4e79", "Trip 2": "#c0622b", "Trip 3": "#5b8a3a"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED,
                     "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED})
halo = [pe.withStroke(linewidth=2.5, foreground="white")]
XL, YL = (-1000, 1700), (-220, 1180)
at = lambda s: (float(np.interp(s, gs, gx)), float(np.interp(s, gs, gy)))

# ---------- map drawing ----------
WIDTH = {"motorway": 3.4, "trunk": 3.4, "primary": 2.8, "secondary": 2.2, "tertiary": 1.7}
def basemap(a, labels=True):
    polys, parks, water, rail, roads = [], [], [], [], {}
    for e in OSM:
        if e["type"] != "way": continue
        t, p = e.get("tags", {}), [xy(g["lat"], g["lon"]) for g in e["geometry"]]
        if "building" in t: polys.append(p)
        elif t.get("leisure") == "park": parks.append(p)
        elif t.get("natural") == "water": water.append(p)
        elif "waterway" in t: a.plot(*zip(*p), color="#b9d3e6", lw=2, zorder=1)
        elif "railway" in t: rail.append(p)
        elif "highway" in t: roads.setdefault(WIDTH.get(t["highway"].replace("_link", ""), 1.0), []).append(p)
    a.set_facecolor("#f3f2ee")
    a.add_collection(PolyCollection(parks, facecolor="#d6e6cd", lw=0, zorder=0.5)); a.add_collection(PolyCollection(water, facecolor="#b9d3e6", lw=0, zorder=0.6))
    a.add_collection(PolyCollection(polys, facecolor="#e1ded6", lw=0, zorder=1))
    for w, z in sorted(roads.items()):
        a.add_collection(LineCollection(z, colors="#c9c5bb", linewidths=w + 0.9, zorder=2)); a.add_collection(LineCollection(z, colors="white", linewidths=w, zorder=2.1))
    a.add_collection(LineCollection(rail, colors="#8d8f94", linewidths=0.9, linestyles=(0, (5, 2)), zorder=2.3))
    a.plot(0, 0, "^", color=INK, ms=7, zorder=9); a.annotate("Sion station (MPCB)", (0, 0), xytext=(7, -3), textcoords="offset points", path_effects=halo, zorder=9, fontsize=7.5)
    if labels:
        for name, x, y, r in (("Sion Panvel Highway", 560, 455, 20), ):
            a.text(x, y, name, rotation=r, color=MUTED, fontsize=7.5, ha="center", path_effects=halo, zorder=8)
        for e in OSM:
            n = e.get("tags", {}).get("name")
            if e["type"] == "node" and n in ("Chuna Bhatti", "Suman Nagar", "Swastik Park", "Siddharth Colony", "Vijay Nagar"):
                x, y = xy(e["lat"], e["lon"])
                if XL[0] + 150 < x < XL[1] - 150 and YL[0] + 60 < y < YL[1] - 60: a.text(x, y, n, color=MUTED, fontsize=7, style="italic", ha="center", path_effects=halo, zorder=8)
    a.plot([1150, 1650], [-150, -150], color=INK, lw=1.6, zorder=9); a.text(1400, -125, "500 m", ha="center", fontsize=7, path_effects=halo, zorder=9)
    a.set(xlim=XL, ylim=YL, aspect="equal", xticks=[], yticks=[])
    for s in a.spines.values(): s.set_visible(False)
def png(fig, width):
    b = io.BytesIO(); fig.savefig(b, dpi=220); plt.close(fig); b.seek(0); w, h = fig.get_size_inches()
    return Image(b, width=width, height=width * h / w)
def marks(a):
    for s in range(0, int(gs[-1]), 500):
        x, y = at(s); a.plot(x, y, "o", color="white", mec=INK, ms=4.5, zorder=7); a.annotate(f"{s / 1000:.1f} km", (x, y), xytext=(-4, 9), textcoords="offset points", fontsize=7.5, ha="right", path_effects=halo, zorder=9)

def map_overview(w):
    fig, a = plt.subplots(figsize=(7.2, 3.8), layout="constrained"); basemap(a)
    a.plot([r["x"] for r in W], [r["y"] for r in W], ".", color=ACCENT, ms=2.6, zorder=5, label="Reading, every 2 s")
    ph = [r for r in W if r["photo"]]; a.plot([r["x"] for r in ph], [r["y"] for r in ph], "o", mfc="none", mec="#c0622b", mew=0.9, ms=5, zorder=6, label="Geotagged photo, every 10 s")
    marks(a); a.legend(loc="upper left", frameon=True, framealpha=0.9, edgecolor=RULE, fontsize=7.5); return png(fig, w)
def map_trips(w):
    fig, ax = plt.subplots(3, 1, figsize=(7.2, 10.2), layout="constrained")
    for a, k in zip(ax, TRIPS):
        basemap(a, False); q = [r for r in W if r["trip"] == k]
        m = a.scatter([r["x"] for r in q], [r["y"] + (28 if r["dir"] == "E" else -28) for r in q], c=[r["no2_v"] for r in q], cmap="plasma", s=12, vmin=1.0, vmax=1.25, lw=0, zorder=5)
        a.set_title(f"{k}, {TRIPS[k][0]} to {TRIPS[k][1]}", loc="left", fontsize=9, fontweight="bold")
    fig.colorbar(m, ax=ax, orientation="horizontal", label="NO₂ channel (V), uncalibrated", shrink=0.5, aspect=35, pad=0.01); return png(fig, w)
def map_sections(w):
    fig, a = plt.subplots(figsize=(7.2, 4.2), layout="constrained"); basemap(a); lines, val = [], []
    for n, z in SECT.items():
        s = np.linspace(n * SEC, min((n + 1) * SEC, gs[-1]), 12); lines.append([at(v) for v in s]); val.append(np.mean(list(z["rel"].values())))
    a.add_collection(LineCollection(lines, colors="white", linewidths=10, zorder=4, capstyle="butt"))
    m = LineCollection(lines, array=np.array(val), cmap="RdYlBu_r", linewidths=7.5, zorder=5, capstyle="butt"); m.set_clim(-5, 5); a.add_collection(m)
    for n in HIGH:
        x, y = at((n + 0.5) * SEC); a.plot(x, y, "o", color=INK, ms=4.5, zorder=7)
    marks(a); a.plot([], [], "o", color=INK, ms=4.5, label="Above typical on all three trips, before correction"); a.legend(loc="upper left", framealpha=0.9, edgecolor=RULE, fontsize=7.5)
    fig.colorbar(m, ax=a, orientation="horizontal", label="NO₂ signal compared with the typical level of the same trip (%)", shrink=0.55, aspect=35, pad=0.02); return png(fig, w)
def map_speed(w):
    fig, a = plt.subplots(figsize=(7.2, 4.2), layout="constrained"); basemap(a)
    m = a.scatter([r["x"] for r in W], [r["y"] + (26 if r["dir"] == "E" else -26) for r in W], c=[r["kmh"] for r in W], cmap="viridis", s=9, vmin=0, vmax=45, lw=0, zorder=5)
    for c in STOPS:
        q = c[len(c) // 2]; a.plot(q["x"], q["y"], "o", mfc="none", mec="#b3261e", mew=1.8, ms=13, zorder=7)
    a.plot([], [], "o", mfc="none", mec="#b3261e", mew=1.8, ms=9, label="Stop of 15 s or more"); a.legend(loc="upper left", framealpha=0.9, edgecolor=RULE, fontsize=7.5)
    fig.colorbar(m, ax=a, orientation="horizontal", label="Speed (km/h)", shrink=0.5, aspect=35, pad=0.02); return png(fig, w)
def profile(w):
    fig, a = plt.subplots(figsize=(7.2, 2.7), layout="constrained")
    for n in HIGH: a.axvspan(n * SEC / 1000, (n + 1) * SEC / 1000, color="#f6e3d6", lw=0)
    a.axhline(0, color=MUTED, lw=0.8)
    for k in TRIPS:
        q = [(n, z["rel"][k]) for n, z in SECT.items() if k in z["rel"]]; a.plot([(n + 0.5) * SEC / 1000 for n, _ in q], [v for _, v in q], "-o", color=TC[k], ms=3.5, lw=1.5, label=k)
    a.set(xlabel="Distance along the road from the west end (km)", ylabel="NO₂ signal vs trip typical (%)", xlim=(0, gs[-1] / 1000)); a.legend(frameon=False, ncol=3, loc="lower left", fontsize=7.5); return png(fig, w)
def evening(w):
    t0 = datetime(2027, 1, 1); k = np.array([int((r["ist"] - t0).total_seconds() // 60) for r in S]); u = np.unique(k)
    fig, ax = plt.subplots(4, 1, figsize=(7.2, 4.7), sharex=True, layout="constrained")
    for a, (g, lab, c) in zip(ax, (("no2_v", "NO₂ channel (V)", "#1f4e79"), ("co_v", "CO channel (V)", "#c0622b"), ("nh3_v", "NH₃ channel (V)", "#5b8a3a"), ("temp_c", "Air temperature (°C)", "#7a5195"))):
        v = np.array([r[g] for r in S], float); a.plot([t0 + timedelta(minutes=int(z)) for z in u], [np.nanmedian(v[k == z]) for z in u], color=c, lw=1.4); a.set_title(lab, loc="left", fontsize=8)
        for n, z in TRIPS.items():
            p, q = (datetime.strptime("2027-01-01 " + i, "%Y-%m-%d %H:%M") for i in z); a.axvspan(p, q, color=RULE, alpha=0.5, lw=0)
            if g == "no2_v": a.text(p, 0.04, " " + n, transform=a.get_xaxis_transform(), va="bottom", fontsize=7.5, color=MUTED)
    ax[-1].xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%H:%M")); return png(fig, w)

# ---------- numbers ----------
full = {n: z for n, z in SECT.items() if len(z["rel"]) == 3}
HIGH = [n for n, z in full.items() if min(z["rel"].values()) > 0]
C, AFTER = CHECKS["removals"], CHECKS["chance"]["after"]
SP = CHECKS["speed"]; V1, V2 = SP["straight_line_per_trip"]["volts"], SP["mean_of_every_5_min"]["volts"]
AG, R2, WU = CHECKS["trip_agreement"], CHECKS["temperature_humidity_r2"], CHECKS["warm_up"]
med = lambda q, g: float(np.median([r[g] for r in q]))
pct = lambda q, g, p: float(np.percentile([r[g] for r in q], p))
tagged = sum(r["lat"] is not None for r in DRIVE); photos = [r for r in DRIVE if r["photo"]]
km = {k: sum(r["kmh"] / 3.6 * 2 for r in DRIVE if r["trip"] == k) / 1000 for k in TRIPS}
fast, slowr = [r for r in W if r["kmh"] >= 25], [r for r in W if r["kmh"] < 25]
spacing = med(W, "kmh") / 3.6 * 2
parked = [r for r in S if r["ist"].strftime("%H:%M") >= "20:45"]
span = lambda ns: f"{min(ns) * SEC / 1000:.1f} to {(max(ns) + 1) * SEC / 1000:.1f} km"
print("HIGH", HIGH, "tagged", tagged, len(DRIVE), "photos", len(photos), sum(r["lat"] is not None for r in photos), "fast/slow", med(fast, "no2_v"), med(slowr, "no2_v"), "max s", gs[-1])
assert tagged == len(DRIVE) and HIGH == list(range(min(HIGH), max(HIGH) + 1)) and not CHECKS["chance"]["repeatedly_higher"] and not AFTER["run_possible"]

# ---------- document ----------
P = lambda n, **k: ParagraphStyle(n, **{"fontName": "Helvetica", "fontSize": 10, "leading": 14.5, "textColor": INK, "spaceAfter": 6, **k})
B = "Helvetica-Bold"
body, small = P("b"), P("s", fontSize=8.5, leading=12, textColor=MUTED)
h1, h2 = P("h1", fontName=B, fontSize=20, leading=25, textColor=ACCENT, spaceAfter=3), P("h2", fontName=B, fontSize=12.5, leading=16, textColor=ACCENT, spaceBefore=10, spaceAfter=5)
cell, head = P("c", fontSize=8.8, leading=11.5, spaceAfter=0), P("hd", fontSize=8.8, leading=11.5, spaceAfter=0, fontName=B)
FW = A4[0] - 4 * cm - 12  # the frame pads 6 pt each side
N = lambda s: str(s).replace("NO2", "NO<sub>2</sub>").replace("NH3", "NH<sub>3</sub>")
X, H, Q = (lambda s: Paragraph(N(s), body)), (lambda s: Paragraph(N(s), h2)), (lambda s: Paragraph(N(s), small))
def table(rows, widths, pad=4):
    t = Table([[Paragraph(N(x), head if i == 0 else cell) for x in r] for i, r in enumerate(rows)], colWidths=[FW * w for w in widths], repeatRows=1)
    t.setStyle(TableStyle([("LINEBELOW", (0, 0), (-1, 0), 0.9, colors.HexColor(ACCENT)), ("LINEBELOW", (0, 1), (-1, -1), 0.4, colors.HexColor(RULE)), ("VALIGN", (0, 0), (-1, -1), "TOP"),
                           ("LEFTPADDING", (0, 0), (-1, -1), 0), ("TOPPADDING", (0, 0), (-1, -1), pad), ("BOTTOMPADDING", (0, 0), (-1, -1), pad + 1)]))
    return t
sg = lambda v: f"{v:+.1f}%"
rows = [["Distance", "Mapped road", "Speed", "Trip 1", "Trip 2", "Trip 3", "All three above, before correction"]]
for n, z in SECT.items():
    rows.append([f"{n * SEC / 1000:.1f} to {min((n + 1) * SEC, gs[-1]) / 1000:.1f} km", (z["road"][0][0] if z["road"] else ""), f"{z['kmh']:.0f} km/h",
                 *(sg(z["rel"][k]) if k in z["rel"] else "no data" for k in TRIPS), "Yes" if n in HIGH else ""])
story = [
    Paragraph("Geotagged air-quality survey, Sion to Chembur", h1), Q("AirQ Insight mobile unit. Mumbai, 1 January 2027, 19:01 to 20:51 IST"), Spacer(1, 4),
    X(f"The AirQ Insight mobile unit mapped the Sion to Chembur corridor at street level in one evening. Across three trips and about {sum(km.values()):.0f} km, <b>every one of the {len(DRIVE):,} readings and "
      f"{len(photos)} photos taken while driving carries a location</b>. On the main road, readings lie a median of {med(W, 'off'):.1f} m from the mapped road."),
    X(f"The gas channels are uncalibrated, so this report shows relative change only. <b>No stretch of road was repeatedly higher once vehicle speed and sensor drift were removed.</b> The stretch from {span(HIGH)} was above typical on all three trips before that correction and is worth checking again. The next step is calibration beside an official station."),
    map_overview(FW), Q("Main road section of the survey. Distances are measured from the west end. Map data: OpenStreetMap contributors (ODbL)."),
    H("Quality of the location data"),
    table([["Measure", "Result"], ["Driving readings with a location", f"{tagged:,} of {len(DRIVE):,} (100%)"], ["Driving photos with a location", f"{sum(r['lat'] is not None for r in photos)} of {len(photos)}"],
           ["Accuracy reported by the phone", f"{med(W, 'gps_acc_m'):.0f} m median, {pct(W, 'gps_acc_m', 100):.0f} m at worst"], ["Distance from the nearest mapped road", f"{med(W, 'off'):.1f} m median, within {pct(W, 'off', 95):.0f} m for 95% of readings"],
           ["Age of the location when used", f"{med(W, 'gps_age_s'):.1f} s median, {pct(W, 'gps_age_s', 100):.1f} s at most"], ["Typical spacing between readings", f"{spacing:.0f} m at {med(W, 'kmh'):.0f} km/h"]], (0.42, 0.58), 3),
    PageBreak(), H("NO2 along each trip"),
    X("Each dot is one reading. The upper line is the eastbound direction and the lower line is westbound, drawn slightly apart for clarity."), map_trips(FW * 0.93), PageBreak(),
    H("A stretch to check again"),
    X(f"The road was divided into {SEC} m sections. Each section is compared with the typical level of the same trip, which removes the slow drift of the sensor between trips."), map_sections(FW),
    X(f"<b>{span(HIGH)}</b> was above typical on all three trips, by {min(min(SECT[n]['rel'].values()) for n in HIGH):.1f}% to {max(max(SECT[n]['rel'].values()) for n in HIGH):.1f}%. "
      f"After removing the effect of vehicle speed and drift, the three sections in a row no longer hold: the longest run is {AFTER['observed_longest_run']} section. This is a place to check again, not a hotspot."),
    profile(FW), Q("Shaded sections were above typical on all three trips before speed and drift were removed."), PageBreak(),
    H("Section by section"), table(rows, (0.16, 0.30, 0.11, 0.10, 0.10, 0.10, 0.13), 2.5),
    Spacer(1, 4), Q("NO2 signal compared with the typical level of the same trip. Trip 2 took a different road after about 2.4 km."),
    KeepTogether([H("Traffic speed and stops"), map_speed(FW),
      X(f"Location data also gives traffic conditions. Median speed was {med(W, 'kmh'):.0f} km/h, with {len(STOPS)} stops of 15 seconds or more, all near the two ends of the route. The NO2 channel read {med(fast, 'no2_v'):.2f} V at 25 km/h or more and {med(slowr, 'no2_v'):.2f} V below that.")]),
    PageBreak(),
    H("How far the signal can be trusted"),
    table([["Question", "Result"],
      ["Does speed change the NO2 channel?", f"Yes. {V1['per_10_kmh']:+.3f} V per 10 km/h (95% range {V1['low']:+.3f} to {V1['high']:+.3f}), or {V2['per_10_kmh']:+.3f} V ({V2['low']:+.3f} to {V2['high']:+.3f}) with a second way of removing drift. This may be airflow, traffic or both; this drive cannot tell them apart."],
      ["How much do temperature and humidity explain?", f"Together {R2['no2_v']['both']:.0%} of the variation in NO2, {R2['co_v']['both']:.0%} in CO and {R2['nh3_v']['both']:.0%} in NH3. Temperature rose steadily through the evening, so this cannot be separated from sensor drift."],
      ["Do the trips agree?", "Weakly. Correlation of the 200 m sections: " + ", ".join(f"trips {k.replace('-', ' and ')} {v:.2f}" for k, v in AG["before"].items()) + ". After removing speed and drift: " + ", ".join(f"{abs(v) if abs(v) < 0.005 else v:.2f}" for v in AG["after"].values()) + "."],
      ["Could the higher stretch be chance?", f"Yes. Shifting the trips along the road at random gave three such sections in a row in {CHECKS['chance']['before']['share_of_shifts_with_run']:.0%} of {10000:,} tries; the limit set beforehand was 5%. After removing speed and drift there is no such run to test."],
      ["Was the sensor still warming up?", f"Not settled. {WU['share_of_rise_while_parked']:.0%} of the early rise came while parked and {WU['share_of_rise_left_after_parking']:.0%} remained after parking again. The first 25 minutes are left out of these checks."]], (0.30, 0.70), 3),
    H("Readings removed before these checks"),
    table([["Reason", "Readings"], ["Time repeats or goes back", C["removed"]["time_repeats_or_goes_back"]], ["Position outside Mumbai", C["removed"]["outside_mumbai"]],
      ["Location less accurate than 25 m or older than 5 s", C["removed"]["gps_worse_than_25_m_or_older_than_5_s"]], ["NO2 voltage missing, impossible or stuck", C["removed"]["no2_v_broken_or_missing"]],
      ["First 25 minutes", C["removed"]["warm_up_first_25_min"]], ["Kept", f"{C['kept']:,} of {C['rows']:,}"]], (0.7, 0.3), 2.5),
    KeepTogether([H("Readings through the evening"), evening(FW), X("One-minute medians, with the three trips shaded. CO stayed within a narrow band. NH3 declined as the air around the sensor warmed; temperature and sensor drift cannot be separated here.")]),
    KeepTogether([H("Official monitoring nearby"), table([["Station", "NO2", "CO", "NH3", "Closest pass"], ["Sion (MPCB)", "Not used", "0.26 mg/m³", "12 µg/m³", "357 m"], ["Chembur (MPCB)", "39 µg/m³", "0.78 mg/m³", "36 µg/m³", "2.1 km"]], (0.28, 0.17, 0.19, 0.17, 0.19), 3),
      Spacer(1, 6), X("Values are for 20:00, converted from the CPCB hourly sub-index. The Sion NO2 value is not used: that sensor has stayed almost constant for weeks (538 hourly values between 38.2 and 38.3 µg/m³ in November 2026), so it appears to be stuck. An earlier version of this report scaled our readings to it; those values are withdrawn.")]),
    KeepTogether([H("Sensor response check"), X("Before the survey, brief exposure to incense smoke moved all three gas channels: CO by 89%, NH3 by 85% and NO2 by 56% of their starting voltage. All recovered within about an hour. Smoke is a mixture, so this shows that the channels react, not that the NO2 channel responds only to NO2.")]),
    KeepTogether([H("Basis of measurement"), X("The gas channels are uncalibrated. Official concentrations during the survey were below the sensor's rated detection range (NO2 0.05 ppm, CO and NH3 1 ppm). The NO2 channel also rose with vehicle speed. "
      "The results show relative change along the route and are not suitable for compliance or health decisions.")]),
    KeepTogether([H("Next steps"), table([["Step", "What it adds"], [f"Repeat the route at different times, with stops between {span(HIGH)}", "Shows whether the higher readings come back"], ["Run beside a reliable official station for 5 to 7 days, not Sion", "Calibration, and a test of sensitivity at street level"],
      ["Survey in daylight with a fixed camera mount", "Vehicle counts from photos, matched to each location"], ["Load the geotagged data into the AirQ Insight dashboard", "Street readings on top of the satellite-based map"]], (0.52, 0.48), 3),
      Spacer(1, 6), Q("Sensors: MiCS-6814, SHT21, ADS1115. Location: smartphone GPS. Photos were taken at night and have not been analysed. Official data: CPCB live feed, airquality.cpcb.gov.in, retrieved 1 January 2027. Maps: OpenStreetMap contributors, openstreetmap.org/copyright.")]),
]
def foot(c, d):
    c.setFont("Helvetica", 8); c.setFillColor(colors.HexColor(MUTED)); c.drawString(2 * cm + 6, 1.2 * cm, "AirQ Insight geotagged survey, 1 January 2027. Gas values uncalibrated."); c.drawRightString(A4[0] - 2 * cm - 6, 1.2 * cm, str(d.page))
SimpleDocTemplate(OUT, pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.6 * cm, bottomMargin=1.9 * cm, title="Geotagged air-quality survey, Sion to Chembur, 1 January 2027", author="AirQ Insight").build(story, onFirstPage=foot, onLaterPages=foot)
