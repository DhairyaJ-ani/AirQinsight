#!/usr/bin/env python3
"""Air-quality rig self-test. Gas GPIOs 17/27/22 are only ever set as inputs."""
import fcntl, os, subprocess, sys, time
from smbus2 import SMBus, i2c_msg

GAS = [("CO", 17), ("NO2", 27), ("NH3", 22)]  # index = ADS1115 channel
PHOTO = os.path.expanduser("~/airquality/test.jpg")
fails = 0

def run(*cmd):
    return subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=60).stdout

def pull(pins, mode):
    assert mode in ("pu", "pd")
    run("pinctrl", "set", pins, "ip", mode)

def claim_sensors():
    """Two programs on the ADC at once mix up channels, so only one may run."""
    f = open(os.path.expanduser("~/airquality/.sensors.lock"), "w")
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        sys.exit("sensors are in use: stop the logger first (systemctl --user stop airq)")
    return f

def test(name, fn):
    global fails
    try:
        ok, info = fn()
    except Exception as e:
        ok, info = False, f"{type(e).__name__}: {e}"
    fails += not ok
    print(f"{'PASS' if ok else 'FAIL'}  {name}: {info}", flush=True)

def crc8(data):
    c = 0
    for b in data:
        c ^= b
        for _ in range(8):
            c = ((c << 1) ^ 0x31 if c & 0x80 else c << 1) & 0xFF
    return c

def read_sht(bus, cmd, wait):
    bus.i2c_rdwr(i2c_msg.write(0x40, [cmd]))
    time.sleep(wait)
    m = i2c_msg.read(0x40, 3)
    bus.i2c_rdwr(m)
    d = list(m)
    if crc8(d[:2]) != d[2]:
        raise ValueError(f"bad CRC {d}")
    return (d[0] << 8 | d[1]) & 0xFFFC

def read_ads(bus, ch):
    bus.write_i2c_block_data(0x48, 1, [0xC3 | (ch << 4), 0x83])
    time.sleep(0.02)
    d = bus.read_i2c_block_data(0x48, 0, 2)
    v = int.from_bytes(bytes(d), "big", signed=True) * 4.096 / 32768
    if v > 3.4:
        pull("17,27,22", "pd")
        sys.exit(f"DANGER  {GAS[ch][0]} reads {v:.3f} V (>3.4 V): shut the Pi down now")
    return v

def volts(bus):
    time.sleep(0.5)
    return [read_ads(bus, c) for c in range(3)]

def fmt(vs):
    return " ".join(f"{n}={v:.4f}V" for (n, _), v in zip(GAS, vs))

def power():
    t = run("vcgencmd", "get_throttled").strip()
    return t == "throttled=0x0", f"{t} {run('vcgencmd', 'measure_temp').strip()}"

def i2c():
    with SMBus(1) as bus:
        found = []
        for a in range(0x08, 0x78):
            try:
                bus.write_quick(a)  # SHT21 NACKs a bare read
                found.append(a)
            except OSError:
                pass
    return {0x40, 0x48} <= set(found), "found " + (" ".join(map(hex, found)) or "nothing")

def sht():
    with SMBus(1) as bus:
        bus.i2c_rdwr(i2c_msg.write(0x40, [0xFE]))
        time.sleep(0.015)
        r = []
        for _ in range(10):
            t = -46.85 + 175.72 * read_sht(bus, 0xF3, 0.09) / 65536
            h = -6 + 125 * read_sht(bus, 0xF5, 0.035) / 65536
            r.append((t, h))
    ok = all(5 < t < 50 and 5 < h < 100 for t, h in r)
    ts, hs = zip(*r)
    return ok, f"10/10 CRC ok, {min(ts):.2f}-{max(ts):.2f} C, {min(hs):.1f}-{max(hs):.1f} %RH"

def gas():
    ok = True
    with SMBus(1) as bus:
        try:
            pull("17,27,22", "pd")
            base = volts(bus)
            print("      all pull-downs:", fmt(base))
            ok &= max(base) < 0.1
            for i, (name, pin) in enumerate(GAS):
                pull(str(pin), "pu")
                rise = [v - b for v, b in zip(volts(bus), base)]
                pull(str(pin), "pd")
                print(f"      only GPIO{pin} up, rise:", fmt(rise))
                # NO2 may rise by only tens of mV, so compare with the other channels
                others = max(abs(r) for j, r in enumerate(rise) if j != i)
                ok &= rise[i] > 0.01 and rise[i] > 5 * others
        finally:
            pull("17,27,22", "pu")
        final = volts(bus)
    return ok, "all pull-ups on: " + fmt(final)

def pulls():
    out = run("pinctrl", "get", "17,22,27")
    lines = out.splitlines()
    return len(lines) == 3 and all(" ip " in l and " pu " in l for l in lines), "17,22,27 input + pull-up"

def camera():
    if "ov5647" not in run("rpicam-hello", "--list-cameras"):
        return False, "ov5647 not listed"
    if os.path.exists(PHOTO):
        os.remove(PHOTO)
    run("rpicam-still", "-n", "-t", "2000", "-o", PHOTO)
    with open(PHOTO, "rb") as f:
        d = f.read()
    return d[:2] == b"\xff\xd8" and d[-2:] == b"\xff\xd9", f"ov5647, {len(d)} byte JPEG"

if __name__ == "__main__":
    lock = claim_sensors()
    assert crc8([0x68, 0x3A]) == 0x7C  # Sensirion datasheet example
    test("power", power)
    test("i2c", i2c)
    test("sht21", sht)
    test("gas wiring", gas)
    test("pull-ups", pulls)
    test("camera", camera)
    sys.exit(bool(fails))
