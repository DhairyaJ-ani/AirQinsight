#!/usr/bin/env python3
"""Drive logger: gas, temperature, humidity, phone GPS and geotagged photos.

  drive.py run [--interval 2] [--photo-every 10]
  drive.py baseline [--co UG --no2 UG --nh3 UG]
                           use the last 5 minutes as R0; give a nearby official
                           station's current ug/m3 values to enable ug/m3 estimates
  drive.py export OUT.csv
  drive.py check           test the maths, no hardware needed
"""
import argparse, csv, json, math, os, sqlite3, ssl, statistics, subprocess, sys, threading, time
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
PHOTOS = os.path.join(DATA, "photos")
DB = os.path.join(DATA, "airq.db")
RP, VCC = 50_000, 3.3  # shortcut: approximate Pi pull-up, cancels in Rs/R0; set per channel once real resistors are fitted
GASES = ("co", "no2", "nh3")
# MiCS-6814 datasheet slopes: ppm is proportional to (Rs/R0)**b (SGX 1143 rev 8, p1, digitised from the graph)
SLOPE = {"co": -1.187, "no2": 0.995, "nh3": -1.865}
GPS_MAX_AGE = 15  # seconds
MIN_FREE = 1_000_000_000  # stop taking photos below 1 GB free

SCHEMA = """
CREATE TABLE IF NOT EXISTS readings(
  id INTEGER PRIMARY KEY, utc TEXT NOT NULL,
  co_v REAL, no2_v REAL, nh3_v REAL, co_ratio REAL, no2_ratio REAL, nh3_ratio REAL,
  temp_c REAL, rh REAL,
  lat REAL, lon REAL, gps_acc_m REAL, speed_mps REAL, gps_age_s REAL, phone_minus_pi_s REAL,
  photo TEXT, error TEXT);
CREATE TABLE IF NOT EXISTS baselines(
  id INTEGER PRIMARY KEY, utc TEXT NOT NULL, co_r0 REAL, no2_r0 REAL, nh3_r0 REAL,
  samples INTEGER, sensor_on_s REAL, temp_c REAL, rh REAL,
  co_ref_ugm3 REAL, no2_ref_ugm3 REAL, nh3_ref_ugm3 REAL);
"""

def connect():
    os.makedirs(PHOTOS, exist_ok=True)
    db = sqlite3.connect(DB, timeout=10)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("PRAGMA synchronous=FULL")  # car power can vanish at any moment
    db.executescript(SCHEMA)
    return db

def utcnow():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")

def rs(v):
    return RP * v / (VCC - v) if v is not None and 0 < v < VCC else None

def ratio(v, r0):
    r = rs(v)
    return r / r0 if r and r0 else None

def estimate(gas, r, base):
    """Rough ug/m3: the station value at the baseline, scaled along the datasheet curve. NOT a calibration."""
    ref = base and base[gas + "_ref_ugm3"]
    return ref * r ** SLOPE[gas] if r and ref else None

def last_baseline(db):
    return db.execute("SELECT * FROM baselines ORDER BY id DESC LIMIT 1").fetchone()

# ---------- phone GPS ----------
def parse_gps(body):
    d = json.loads(body)
    def num(key, lo, hi, optional=False):
        v = d.get(key)
        if v is None and optional:
            return None
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or not lo <= v <= hi:
            raise ValueError(f"bad {key}")
        return float(v)
    return {"lat": num("lat", -90, 90), "lon": num("lon", -180, 180), "acc": num("acc", 0, 1e6),
            "speed": num("speed", 0, 200, True), "age": num("age", 0, 1e9), "now": num("now", 0, 1e11)}

class State:
    def __init__(self):
        self.lock = threading.Lock()
        self.gps, self.gps_at = None, 0.0
        self.status = {"values": [], "problems": ["Starting"], "photo": None}

    def set_gps(self, g):
        g["offset"] = g["now"] - time.time()
        with self.lock:
            self.gps, self.gps_at = g, time.monotonic()

    def fix(self):
        with self.lock:
            if not self.gps:
                return None
            g = dict(self.gps, age=self.gps["age"] + time.monotonic() - self.gps_at)
        return g if g["age"] <= GPS_MAX_AGE else None

STATE = State()

class Handler(BaseHTTPRequestHandler):
    timeout = 10

    def reply(self, code, body, kind="text/plain"):
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = self.path.split("?")[0]
        if path == "/":
            with open(os.path.join(HERE, "page.html"), "rb") as f:
                return self.reply(200, f.read(), "text/html; charset=utf-8")
        if path == "/status":
            return self.reply(200, json.dumps(STATE.status).encode(), "application/json")
        if path == "/photo" and STATE.status["photo"]:
            with open(os.path.join(DATA, STATE.status["photo"]), "rb") as f:
                return self.reply(200, without_exif(f.read()), "image/jpeg")
        self.reply(404, b"not found")

    def do_POST(self):
        # a JSON content type stops other websites posting here without a CORS preflight
        if self.path != "/gps" or self.headers.get("Content-Type") != "application/json":
            return self.reply(404, b"not found")
        try:
            n = int(self.headers.get("Content-Length", 0))
            if not 0 < n < 2000:
                raise ValueError("bad length")
            STATE.set_gps(parse_gps(self.rfile.read(n)))
        except (ValueError, AttributeError) as e:
            return self.reply(400, str(e).encode())
        self.reply(200, b"ok")

    def log_message(self, *a):
        pass

class Server(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, addr, ctx):
        super().__init__(addr, Handler)
        self.ctx = ctx

    def finish_request(self, request, client):  # TLS in the worker thread, so one stuck phone cannot block the rest
        request.settimeout(10)
        with self.ctx.wrap_socket(request, server_side=True) as s:
            super().finish_request(s, client)

    def handle_error(self, request, client):
        if not isinstance(sys.exc_info()[1], OSError):
            super().handle_error(request, client)

def serve(port):
    cert, key = os.path.join(DATA, "cert.pem"), os.path.join(DATA, "key.pem")
    if not (os.path.exists(cert) and os.path.exists(key)):
        # phones only give a page their location over HTTPS
        subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "825", "-subj", "/CN=airq",
                        "-addext", "subjectAltName=DNS:airq.local", "-keyout", key, "-out", cert], check=True, capture_output=True)
        os.chmod(key, 0o600)
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.load_cert_chain(cert, key)
    threading.Thread(target=Server(("0.0.0.0", port), ctx).serve_forever, daemon=True).start()

# ---------- photos ----------
def dms(x):
    total = round(abs(x) * 3600 * 1000)
    return ((total // 3_600_000, 1), (total // 60_000 % 60, 1), (total % 60_000, 1000))

def exif_bytes(when, gps, caption):
    import piexif
    t = when.astimezone(timezone.utc)
    local = when.astimezone()
    off = local.strftime("%z")
    ex = {"0th": {piexif.ImageIFD.ImageDescription: caption.encode("ascii", "replace")},
          "Exif": {piexif.ExifIFD.DateTimeOriginal: local.strftime("%Y:%m:%d %H:%M:%S").encode(),
                   piexif.ExifIFD.OffsetTimeOriginal: f"{off[:3]}:{off[3:]}".encode()}}
    if gps:
        G = piexif.GPSIFD
        ex["GPS"] = {G.GPSVersionID: (2, 3, 0, 0),
                     G.GPSLatitudeRef: b"N" if gps["lat"] >= 0 else b"S", G.GPSLatitude: dms(gps["lat"]),
                     G.GPSLongitudeRef: b"E" if gps["lon"] >= 0 else b"W", G.GPSLongitude: dms(gps["lon"]),
                     G.GPSHPositioningError: (round(gps["acc"] * 100), 100),
                     G.GPSDateStamp: t.strftime("%Y:%m:%d").encode(),
                     G.GPSTimeStamp: ((t.hour, 1), (t.minute, 1), (t.second, 1))}
    return piexif.dump(ex)

def without_exif(jpeg):
    """The photo without its position: anyone on the network can open the phone page."""
    import piexif
    from io import BytesIO
    out = BytesIO()
    piexif.remove(jpeg, out)
    return out.getvalue()

class Camera:
    cam = None

    def shoot(self):
        from picamera2 import Picamera2
        try:
            if self.cam is None:
                self.cam = Picamera2()
                self.cam.configure(self.cam.create_video_configuration(
                    main={"size": (1920, 1440), "format": "BGR888"}, raw={"size": (2592, 1944)}, buffer_count=3))
                self.cam.start()
                time.sleep(1)  # let exposure settle
            job = self.cam.capture_array(wait=False)
            return self.cam.wait(job, timeout=5), datetime.now(timezone.utc)
        except Exception:
            cam, self.cam = self.cam, None
            if cam:
                threading.Thread(target=cam.close, daemon=True).start()  # close can hang too
            raise

def save_photo(array, when, gps, caption):
    from PIL import Image
    st = os.statvfs(DATA)
    if st.f_bavail * st.f_frsize < MIN_FREE:
        raise OSError("disk nearly full, photos paused")
    rel = f"photos/{when.strftime('%Y%m%dT%H%M%S_%f')}Z.jpg"
    path = os.path.join(DATA, rel)
    with open(path + ".tmp", "wb") as f:
        Image.fromarray(array).save(f, "JPEG", quality=88, exif=exif_bytes(when, gps, caption))
        f.flush()
        os.fsync(f.fileno())
    os.replace(path + ".tmp", path)
    return rel

# ---------- logging loop ----------
def caption_for(row, base):
    parts = []
    for g in GASES:
        v, r, e = row[g + "_v"], row[g + "_ratio"], estimate(g, row[g + "_ratio"], base)
        parts.append(f"{g.upper()} " + ("no reading" if v is None else f"{v:.4f} V" + (f" Rs/R0 {r:.3f}" if r else "")
                     + (f" est {e:.0f} ug/m3" if e is not None else "")))
    if row["temp_c"] is not None:
        parts.append(f"{row['temp_c']:.1f} C {row['rh']:.0f} %RH")
    return "; ".join(parts) + "; uncalibrated"

def read_sensors(row, r0):
    from smbus2 import SMBus
    from selftest import read_ads, read_sht
    errors = []
    try:
        with SMBus(1) as bus:
            for ch, g in enumerate(GASES):
                try:
                    v = read_ads(bus, ch)
                    row[g + "_v"], row[g + "_ratio"] = v, ratio(v, r0 and r0[g + "_r0"])
                except OSError as e:
                    errors.append(f"{g}: {e}")
            try:
                t = -46.85 + 175.72 * read_sht(bus, 0xF3, 0.09) / 65536
                row["temp_c"], row["rh"] = t, -6 + 125 * read_sht(bus, 0xF5, 0.035) / 65536
            except (OSError, ValueError) as e:
                errors.append(f"sht21: {e}")
    except OSError as e:
        errors.append(f"i2c: {e}")
    return errors

def publish(row, r0, photos, errors):
    fix = row["lat"] is not None
    problems = list(errors)
    if not fix:
        problems.append("No current location, readings are not geotagged")
    if row["phone_minus_pi_s"] is not None and abs(row["phone_minus_pi_s"]) > 5:
        problems.append(f"Pi clock is {-row['phone_minus_pi_s']:+.0f} s from the phone")
    if not r0:
        problems.append("No clean-air baseline yet")
    vals = [(g.upper(), "no reading" if row[g + "_v"] is None else
             f"{row[g + '_v']:.3f} V" + (f"  ratio {row[g + '_ratio']:.2f}" if row[g + "_ratio"] else "")
             + (f"  est {e:.0f} ug/m3" if (e := estimate(g, row[g + "_ratio"], r0)) is not None else "")) for g in GASES]
    if row["temp_c"] is not None:
        vals.append(("Air", f"{row['temp_c']:.1f} C, {row['rh']:.0f}% RH"))
    vals.append(("Photos this run", str(photos)))
    STATE.status = {"values": vals, "problems": problems, "photo": row["photo"] or STATE.status["photo"]}

def run(interval, photo_every, port):
    import selftest
    lock = selftest.claim_sensors()
    db = connect()
    if not selftest.pulls()[0]:
        print("pull-ups were off, turning them on", flush=True)
        selftest.pull("17,27,22", "pu")
        time.sleep(1)
    serve(port)
    cam, photos, next_photo = Camera(), 0, 0.0
    print(f"logging to {DB}, phone page on https port {port}", flush=True)
    while True:
        start = time.monotonic()
        r0 = last_baseline(db)
        row = dict.fromkeys(("co_v no2_v nh3_v co_ratio no2_ratio nh3_ratio temp_c rh lat lon gps_acc_m speed_mps "
                             "gps_age_s phone_minus_pi_s photo error").split())
        row["utc"] = utcnow()
        errors = read_sensors(row, r0)
        gps = STATE.fix()
        if photo_every and start >= next_photo:
            next_photo = start + photo_every
            try:
                array, when = cam.shoot()
                gps = STATE.fix()
                row["photo"] = save_photo(array, when, gps, caption_for(row, r0))
                photos += 1
            except Exception as e:  # any camera fault must not stop the gas log
                errors.append(f"camera: {type(e).__name__} {e}")
        if gps:
            row.update(lat=gps["lat"], lon=gps["lon"], gps_acc_m=gps["acc"], speed_mps=gps["speed"],
                       gps_age_s=gps["age"], phone_minus_pi_s=gps["offset"])
        row["error"] = "; ".join(errors) or None
        if errors:
            print(row["utc"], row["error"], flush=True)
        with db:
            db.execute(f"INSERT INTO readings({','.join(row)}) VALUES({','.join('?' * len(row))})", list(row.values()))
        publish(row, r0, photos, errors)
        time.sleep(max(0, interval - (time.monotonic() - start)))

def baseline(refs):
    db = connect()
    rows = db.execute("SELECT * FROM readings WHERE julianday(utc) > julianday('now','-5 minutes')").fetchall()
    r0 = {}
    for g in GASES:
        vals = [x for x in (rs(r[g + "_v"]) for r in rows) if x]
        if len(vals) < 60:
            sys.exit(f"Only {len(vals)} good {g} readings in the last 5 minutes. Let the logger run in clean air first.")
        r0[g] = statistics.median(vals)
        spread = statistics.quantiles(vals, n=20)
        if (spread[-1] - spread[0]) / r0[g] > 0.25:
            sys.exit(f"{g} is still moving too much ({spread[0]:.0f}-{spread[-1]:.0f} ohm). Wait for it to settle.")
    temps = [r["temp_c"] for r in rows if r["temp_c"] is not None]
    hums = [r["rh"] for r in rows if r["rh"] is not None]
    with open("/proc/uptime") as f:
        on = float(f.read().split()[0])  # the heater has power whenever the Pi is up
    with db:
        db.execute("INSERT INTO baselines(utc,co_r0,no2_r0,nh3_r0,samples,sensor_on_s,temp_c,rh,"
                   "co_ref_ugm3,no2_ref_ugm3,nh3_ref_ugm3) VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                   (utcnow(), r0["co"], r0["no2"], r0["nh3"], len(rows), on,
                    statistics.median(temps) if temps else None, statistics.median(hums) if hums else None, *(refs[g] for g in GASES)))
    print("baseline saved:", {g: round(v) for g, v in r0.items()}, f"{len(rows)} samples, sensor on {on / 60:.0f} min")

def export(out):
    db = connect()
    bases = db.execute("SELECT * FROM baselines ORDER BY id").fetchall()
    with open(out, "w", newline="") as f:
        cur = db.execute("SELECT * FROM readings ORDER BY id")
        w = csv.writer(f)
        w.writerow([c[0] for c in cur.description] + [g + "_ugm3_estimate" for g in GASES] + ["baseline_id"])
        for row in cur:
            # the baseline in force at the time, or the first one for rows logged before any existed
            base = next((b for b in reversed(bases) if b["utc"] <= row["utc"]), bases[0] if bases else None)
            est = [estimate(g, ratio(row[g + "_v"], base and base[g + "_r0"]), base) for g in GASES]
            w.writerow([*row, *(None if e is None else round(e, 1) for e in est), base and base["id"]])
    print("wrote", out)

def check():
    import piexif
    assert rs(3.3) is None and rs(3.35) is None and rs(None) is None and rs(1.65) == RP
    assert ratio(1.65, None) is None and ratio(1.65, RP) == 1
    base = {"co_ref_ugm3": 800, "no2_ref_ugm3": 40, "nh3_ref_ugm3": None}
    assert estimate("co", 1, base) == 800 and estimate("co", 0.5, base) > 800 and estimate("no2", 2, base) > 40
    assert estimate("nh3", 1, base) is None and estimate("co", None, base) is None and estimate("co", 1, None) is None
    assert dms(19.5) == ((19, 1), (30, 1), (0, 1000)) and dms(-72.99999999) == ((73, 1), (0, 1), (0, 1000))
    good = {"lat": 19.0, "lon": -72.5, "acc": 5, "speed": None, "age": 0, "now": 1}
    assert parse_gps(json.dumps(good))["lat"] == 19
    for bad in ({"lat": 91}, {"lon": "x"}, {"acc": float("nan")}, {"lat": None}, {"lat": True}):
        try:
            parse_gps(json.dumps({**good, **bad}))
        except ValueError:
            continue
        raise AssertionError(bad)
    tagged = b"\xff\xd8\xff\xdb\x00\x03\x00\xff\xda\x00\x02\xff\xd9"  # the smallest JPEG frame that piexif reads
    from io import BytesIO
    piexif.insert(exif_bytes(datetime(2027, 1, 1, tzinfo=timezone.utc), parse_gps(json.dumps(good)), "x"), tagged, buf := BytesIO())
    assert piexif.load(buf.getvalue())["GPS"] and not piexif.load(without_exif(buf.getvalue()))["GPS"]
    ex = piexif.load(exif_bytes(datetime(2027, 1, 1, 12, tzinfo=timezone.utc), parse_gps(json.dumps(good)), "x"))
    assert ex["GPS"][piexif.GPSIFD.GPSLongitudeRef] == b"W" and ex["GPS"][piexif.GPSIFD.GPSTimeStamp][0] == (12, 1)
    s = State()
    assert s.fix() is None
    s.set_gps(parse_gps(json.dumps(good)))
    assert s.fix()
    s.gps_at -= GPS_MAX_AGE + 1
    assert s.fix() is None  # a stale position must never be stamped on a photo
    print("check ok")

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--interval", type=float, default=2)
    r.add_argument("--photo-every", type=float, default=10, help="seconds, 0 for none")
    r.add_argument("--port", type=int, default=8443)
    b = sub.add_parser("baseline")
    for g in GASES:
        b.add_argument("--" + g, type=float, help="station value in ug/m3 (CO is often published in mg/m3: multiply by 1000)")
    sub.add_parser("export").add_argument("out")
    sub.add_parser("check")
    a = p.parse_args()
    if a.cmd == "run":
        try:
            run(a.interval, a.photo_every, a.port)
        except SystemExit as e:  # over-voltage or sensors already in use: systemd must not restart this
            print(e, file=sys.stderr, flush=True)
            os._exit(3)
    elif a.cmd == "export":
        export(a.out)
    elif a.cmd == "baseline":
        baseline({g: getattr(a, g) for g in GASES})
    else:
        check()
