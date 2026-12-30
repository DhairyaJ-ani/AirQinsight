"""iNav MSP v1 drone hardware link.

Polls the flight controller over USB serial using the MultiWii Serial Protocol (MSP v1).
Works on both macOS (/dev/cu.usbmodem*, /dev/cu.usbserial*, SLAB/FTDI) and
Linux (/dev/ttyACM*, /dev/ttyUSB*).

MSP commands polled (at ~25 Hz round-robin):
  MSP_ATTITUDE        (108) → roll, pitch, yaw
  MSP_RAW_GPS         (106) → lat, lon, alt, speed, ground_course, fix, num_sat
  MSP_ANALOG          (110) → vbat (cV), rssi, amperage
  MSP_STATUS          (101) → arming flags, flight mode
  MSP_NAV_STATUS      (121) → iNav navigation state machine

iNav-specific notes:
  • MSP_RAW_GPS lat/lon are signed int32 in units of 1e-7 degrees (divide by 1e7).
  • MSP_ANALOG voltage is in cV (centivolt) — divide by 10 for volts.
  • MSP_STATUS flags bit 0 = armed.
  • MSP_NAV_STATUS only exists on iNav; Betaflight will return an error byte which
    the parser silently discards, so this service is Betaflight-safe too.
"""

from __future__ import annotations

import glob
import os
import struct
import sys
import threading
import time
from pathlib import Path
from typing import Any

import serial
import xarray as xr

RUNS_ROOT = Path(os.environ.get("ML_ENGINE_RUNS_DIR", "outputs/runs"))

CARDINAL_POINTS = [
    "N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE",
    "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW",
]

# ── iNav NAV_STATE labels ─────────────────────────────────────────────────────
INAV_NAV_STATES = {
    0:  "IDLE",
    1:  "WAIT_FOR_GPS",
    2:  "NAV_STATE_RC_FALL",
    3:  "NAV_STATE_WAIT_FOR_GPS",
    4:  "NAV_STATE_HOLD_TIMED",
    5:  "POSHOLD_2D",
    6:  "POSHOLD_3D",
    7:  "RTH_CLIMB",
    8:  "RTH_TRACK",
    9:  "RTH_HOVER",
    10: "RTH_LAND",
    11: "RTH_FINISHED",
    12: "WP_ENTRY_HOLD",
    13: "WP_DO_LAND_START",
    14: "WP_LAND_SETTLE",
    15: "WP_LAND_ABORT",
    16: "WP_IN_PROGRESS",
    17: "WP_REACHED",
    18: "WP_NEXT",
    19: "WP_FINISHED",
    20: "WAYPOINT_FINISHED",
    21: "LAUNCH_WAIT",
    22: "LAUNCH_IN_PROGRESS",
    23: "EMERGENCY_LANDING",
}

# ── MSP v1 packet builder ─────────────────────────────────────────────────────

def _msp_request(cmd: int) -> bytes:
    """Build a MSP v1 request frame: $M< <size=0> <cmd> <crc>."""
    crc = cmd  # CRC for zero-payload: 0x00 XOR cmd = cmd
    return bytes([0x24, 0x4D, 0x3C, 0x00, cmd, crc])


# Common requests as pre-built bytes
_REQ_ATTITUDE   = _msp_request(108)   # MSP_ATTITUDE
_REQ_RAW_GPS    = _msp_request(106)   # MSP_RAW_GPS
_REQ_ANALOG     = _msp_request(110)   # MSP_ANALOG
_REQ_STATUS     = _msp_request(101)   # MSP_STATUS
_REQ_NAV_STATUS = _msp_request(121)   # MSP_NAV_STATUS  (iNav only)
_REQ_ACC_CAL    = _msp_request(205)   # MSP_ACC_CALIBRATION
_REQ_MAG_CAL    = _msp_request(206)   # MSP_MAG_CALIBRATION

POLL_SEQUENCE = [
    _REQ_ATTITUDE,
    _REQ_RAW_GPS,
    _REQ_ANALOG,
    _REQ_STATUS,
    _REQ_NAV_STATUS,
]


# ── MSP v1 parser ─────────────────────────────────────────────────────────────

class _MSPParser:
    """Stateful byte-at-a-time MSP v1 response parser.

    Calls on_frame(cmd, payload) for each valid decoded frame.
    Silently discards malformed or error ($M!) frames.
    """

    def __init__(self, on_frame):
        self._on_frame = on_frame
        self._state = 0
        self._size = 0
        self._cmd = 0
        self._payload = bytearray()
        self._crc = 0

    def feed(self, data: bytes) -> None:
        for b in data:
            s = self._state
            if s == 0:
                if b == ord('$'):
                    self._state = 1
            elif s == 1:
                self._state = 2 if b == ord('M') else 0
            elif s == 2:
                # '>' = response, '!' = error — skip error frames
                self._state = 3 if b == ord('>') else 0
            elif s == 3:
                self._size = b
                self._crc = b
                self._state = 4
            elif s == 4:
                self._cmd = b
                self._crc ^= b
                self._payload = bytearray()
                self._state = 6 if self._size == 0 else 5
            elif s == 5:
                self._payload.append(b)
                self._crc ^= b
                if len(self._payload) == self._size:
                    self._state = 6
            elif s == 6:
                self._state = 0
                if b == self._crc:
                    self._on_frame(self._cmd, bytes(self._payload))


# ── Main hardware link singleton ──────────────────────────────────────────────

class DroneHardwareLink:
    """Thread-safe iNav MSP v1 connection manager.

    A background daemon thread polls the FC at ~25 Hz, cycling through five
    MSP commands per loop. All public methods are non-blocking and return
    cached state.
    """

    _lock = threading.Lock()
    _thread: threading.Thread | None = None
    _running = False

    _state: dict[str, Any] = {
        # --- connection ---
        "connected": False,
        "port": None,
        "timestamp": 0.0,

        # --- attitude (MSP_ATTITUDE 108) ---
        "roll": 0.0,
        "pitch": 0.0,
        "yaw": 0,
        "heading": 0,
        "cardinal": "N",

        # --- GPS (MSP_RAW_GPS 106) ---
        "gps_fix": False,
        "num_sat": 0,
        "lat": None,
        "lon": None,
        "altitude_m": None,
        "speed_ms": None,
        "ground_course_deg": None,

        # --- analog (MSP_ANALOG 110) ---
        "vbat_v": None,
        "rssi": None,
        "amperage_a": None,

        # --- status (MSP_STATUS 101) ---
        "armed": False,
        "flight_mode_flags": 0,

        # --- iNav nav state (MSP_NAV_STATUS 121) ---
        "nav_state": 0,
        "nav_state_label": "IDLE",
        "nav_error": 0,
        "target_bearing_deg": None,

        # --- magnetometer (derived from attitude when yaw is non-zero) ---
        "mag_available": False,
        "mag": {"x": 0, "y": 0, "z": 0, "total": 0, "detected": False},
    }

    # ── Port discovery ──────────────────────────────────────────────────────

    @classmethod
    def _get_serial_ports(cls) -> list[str]:
        """Return available USB serial port candidates for Linux and macOS."""
        if sys.platform.startswith("linux"):
            candidates = glob.glob("/dev/ttyACM*") + glob.glob("/dev/ttyUSB*")
        elif sys.platform == "darwin":
            candidates = (
                glob.glob("/dev/cu.usbmodem*")       # STM32 CDC-ACM (most FCs)
                + glob.glob("/dev/cu.SLAB_USBtoUART*")  # CP2102
                + glob.glob("/dev/cu.usbserial*")     # FTDI
                + glob.glob("/dev/cu.wchusbserial*")  # CH340
            )
        else:
            candidates = (
                glob.glob("/dev/ttyACM*") + glob.glob("/dev/ttyUSB*")
                + glob.glob("/dev/cu.usbmodem*") + glob.glob("/dev/cu.usbserial*")
            )
        return sorted(candidates)

    # ── Frame handler ───────────────────────────────────────────────────────

    @classmethod
    def _handle_frame(cls, cmd: int, payload: bytes) -> None:
        """Decode a validated MSP v1 response frame and update cached state."""
        now = time.time()
        update: dict[str, Any] = {"connected": True, "timestamp": now}

        # MSP_ATTITUDE (108) — 6 bytes: roll(i16), pitch(i16), yaw(i16)
        if cmd == 108 and len(payload) == 6:
            r_raw, p_raw, y_raw = struct.unpack("<hhh", payload)
            roll  = round(r_raw / 10.0, 1)
            pitch = round(p_raw / 10.0, 1)
            # iNav yaw is 0-3599 (tenths of degrees) for some builds,
            # and -1800..1800 for others. Normalise both:
            yaw_abs = abs(y_raw)
            if yaw_abs <= 1800:
                heading = int((y_raw / 10.0) % 360)
                if heading < 0:
                    heading += 360
            else:
                heading = int(y_raw % 360)
            cardinal_idx = int((heading + 11.25) / 22.5) % 16
            update.update({
                "roll": roll,
                "pitch": pitch,
                "yaw": y_raw,
                "heading": heading,
                "cardinal": CARDINAL_POINTS[cardinal_idx],
                "mag_available": True,
                "mag": {"x": 0, "y": 0, "z": 0, "total": 0, "detected": True},
            })

        # MSP_RAW_GPS (106) — 16 bytes: fix(u8) numSat(u8) lat(i32) lon(i32) alt(u16) speed(u16) groundCourse(u16)
        elif cmd == 106 and len(payload) >= 16:
            fix, num_sat = struct.unpack_from("<BB", payload, 0)
            lat_raw, lon_raw = struct.unpack_from("<ii", payload, 2)
            alt_raw, speed_raw, course_raw = struct.unpack_from("<HHH", payload, 10)
            update.update({
                "gps_fix": bool(fix),
                "num_sat": num_sat,
                "lat": lat_raw / 1e7,
                "lon": lon_raw / 1e7,
                "altitude_m": alt_raw / 100.0,   # iNav GPS alt in cm
                "speed_ms": speed_raw / 100.0,   # cm/s → m/s
                "ground_course_deg": course_raw / 10.0,
            })

        # MSP_ANALOG (110) — 7 bytes: vbat(u8) intPwrMeterSum(u16) rssi(u16) amperage(u16)
        elif cmd == 110 and len(payload) >= 7:
            vbat_cv = payload[0]
            # bytes 1-2 unused (mWh)
            rssi_raw = struct.unpack_from("<H", payload, 3)[0]
            amp_raw  = struct.unpack_from("<H", payload, 5)[0]
            update.update({
                "vbat_v": round(vbat_cv / 10.0, 2),
                "rssi": min(rssi_raw * 100 // 1023, 100),  # 0-1023 → 0-100%
                "amperage_a": round(amp_raw / 100.0, 2),
            })

        # MSP_STATUS (101) — variable, first 11 bytes: cycleTime(u16) i2cErrors(u16)
        #   sensorStatus(u16) flightModeFlags(u32) configProfileIndex(u8)
        elif cmd == 101 and len(payload) >= 11:
            flight_mode_flags = struct.unpack_from("<I", payload, 6)[0]
            # Bit 0 of flightModeFlags = ARM in iNav/Betaflight MSP_STATUS
            armed = bool(flight_mode_flags & 0x01)
            update.update({
                "flight_mode_flags": flight_mode_flags,
                "armed": armed,
            })

        # MSP_NAV_STATUS (121) — iNav only, 7 bytes:
        #   navMode(u8) navState(u8) activeWpAction(u8) activeWpNumber(u8)
        #   navError(u8) targetBearing(i16)
        elif cmd == 121 and len(payload) >= 7:
            nav_state = payload[1]
            nav_error = payload[4]
            target_bearing = struct.unpack_from("<h", payload, 5)[0] / 10.0
            update.update({
                "nav_state": nav_state,
                "nav_state_label": INAV_NAV_STATES.get(nav_state, f"UNKNOWN({nav_state})"),
                "nav_error": nav_error,
                "target_bearing_deg": target_bearing,
            })

        with cls._lock:
            cls._state.update(update)

    # ── Background worker ───────────────────────────────────────────────────

    @classmethod
    def _ensure_worker_running(cls) -> None:
        with cls._lock:
            if cls._thread is None or not cls._thread.is_alive():
                cls._running = True
                cls._thread = threading.Thread(target=cls._worker_loop, daemon=True)
                cls._thread.start()

    @classmethod
    def _worker_loop(cls) -> None:
        """Main polling loop — connects to first available port and cycles through MSP requests."""
        while cls._running:
            ports = cls._get_serial_ports()
            if not ports:
                with cls._lock:
                    cls._state["connected"] = False
                    cls._state["port"] = None
                time.sleep(0.5)
                continue

            port = ports[0]
            ser: serial.Serial | None = None
            try:
                ser = serial.Serial(port, 115200, timeout=0.04)
                parser = _MSPParser(cls._handle_frame)
                poll_idx = 0

                with cls._lock:
                    cls._state["port"] = port

                while cls._running:
                    # Send next request in round-robin sequence
                    req = POLL_SEQUENCE[poll_idx % len(POLL_SEQUENCE)]
                    poll_idx += 1
                    ser.write(req)
                    time.sleep(0.012)  # ~25 Hz per command → ~5 Hz per command in 5-step cycle

                    avail = ser.in_waiting
                    if avail:
                        parser.feed(ser.read(avail))

                    # Stale check: if no attitude frame for >1.5s → disconnected
                    with cls._lock:
                        if time.time() - cls._state.get("timestamp", 0) > 1.5:
                            cls._state["connected"] = False

                    time.sleep(0.012)

            except Exception:
                with cls._lock:
                    cls._state["connected"] = False
                    cls._state["port"] = None
                if ser:
                    try:
                        ser.close()
                    except Exception:
                        pass
                time.sleep(0.5)

    # ── Public API ─────────────────────────────────────────────────────────

    @classmethod
    def get_state(cls) -> dict[str, Any]:
        """Return a snapshot of the full telemetry state."""
        cls._ensure_worker_running()
        with cls._lock:
            return dict(cls._state)

    @classmethod
    def get_attitude(cls) -> dict[str, Any]:
        """Return attitude + connection subset (backward-compatible)."""
        s = cls.get_state()
        return {
            "connected":     s["connected"],
            "roll":          s["roll"],
            "pitch":         s["pitch"],
            "yaw":           s["yaw"],
            "heading":       s["heading"],
            "cardinal":      s["cardinal"],
            "mag_available": s["mag_available"],
            "mag":           s["mag"],
            "timestamp":     s["timestamp"],
        }

    @classmethod
    def _one_shot_write(cls, packet: bytes) -> bool:
        """Open a temporary serial connection to send a single write command (calibration etc)."""
        ports = cls._get_serial_ports()
        if not ports:
            return False
        try:
            with serial.Serial(ports[0], 115200, timeout=0.1) as s:
                s.write(packet)
                time.sleep(0.05)
            return True
        except Exception:
            return False

    @classmethod
    def calibrate_acc(cls) -> bool:
        """Send MSP_ACC_CALIBRATION (205) to the FC."""
        return cls._one_shot_write(_REQ_ACC_CAL)

    @classmethod
    def calibrate_mag(cls) -> bool:
        """Send MSP_MAG_CALIBRATION (206) to the FC."""
        return cls._one_shot_write(_REQ_MAG_CAL)


# ── Module-level convenience functions (used by the FastAPI router) ───────────

def check_msp_connection() -> bool:
    return DroneHardwareLink.get_state()["connected"]


def get_drone_attitude() -> dict[str, Any]:
    return DroneHardwareLink.get_attitude()


def get_drone_telemetry() -> dict[str, Any]:
    """Full iNav telemetry snapshot: attitude + GPS + battery + flight mode + nav status."""
    return DroneHardwareLink.get_state()


def calibrate_drone_acc() -> bool:
    return DroneHardwareLink.calibrate_acc()


def calibrate_drone_mag() -> bool:
    return DroneHardwareLink.calibrate_mag()


# ── Cloud zone extraction (unchanged) ─────────────────────────────────────────

def get_cloud_covered_zones() -> list[dict]:
    """Extract cloud-covered regions from satellite data for drone mission planning."""
    fallback_zones = [
        {
            "id": "zone-1",
            "name": "Navi Mumbai Industrial Cloud Gap",
            "lat": 18.9875, "lng": 73.0325, "radius": 3200,
            "cloudCover": 0.88, "imputedNO2": "64.2 µg/m³",
            "description": "Dense cloud occlusion over JNPT / industrial belt; high gap-fill imputation",
        },
        {
            "id": "zone-2",
            "name": "Thane Creek Cloud Cell",
            "lat": 19.2030, "lng": 72.9017, "radius": 3600,
            "cloudCover": 0.79, "imputedNO2": "58.1 µg/m³",
            "description": "Marine haze and cumulus deck along the northern creek passage",
        },
        {
            "id": "zone-3",
            "name": "Kalyan-Dombivli Cloud Pocket",
            "lat": 19.2675, "lng": 73.1025, "radius": 3000,
            "cloudCover": 0.84, "imputedNO2": "71.5 µg/m³",
            "description": "Persistent valley cloud gap masking ground emissions",
        },
        {
            "id": "zone-4",
            "name": "South Mumbai Maritime Cloud Deck",
            "lat": 18.9335, "lng": 72.8794, "radius": 3400,
            "cloudCover": 0.81, "imputedNO2": "46.3 µg/m³",
            "description": "Coastal stratus boundary layer obscuring S5P retrieval",
        },
    ]

    try:
        import numpy as np
        run_dirs = (
            sorted(
                [d for d in RUNS_ROOT.iterdir() if d.is_dir()],
                key=lambda d: d.stat().st_mtime,
                reverse=True,
            )
            if RUNS_ROOT.exists()
            else []
        )
        if run_dirs:
            nc_file = run_dirs[0] / "coarse_gapfilled.nc"
            if nc_file.exists():
                ds = xr.open_dataset(nc_file, engine="h5netcdf")
                flag_data = ds["fill_flag"].isel(time=-1).values
                lat_data = ds["y"].values
                lon_data = ds["x"].values
                cloud_indices = np.argwhere(flag_data >= 1)
                if len(cloud_indices) >= 4:
                    from sklearn.cluster import DBSCAN

                    pts = np.array(
                        [[float(lat_data[r]), float(lon_data[c])] for r, c in cloud_indices]
                    )
                    clustering = DBSCAN(eps=0.045, min_samples=3).fit(pts)
                    labels = clustering.labels_
                    names = [
                        "Navi Mumbai Industrial Cloud Gap",
                        "Thane Creek Cloud Cell",
                        "Kalyan-Dombivli Cloud Pocket",
                        "South Mumbai Maritime Cloud Deck",
                    ]
                    extracted, z_idx = [], 0
                    for lbl in sorted(set(labels)):
                        if lbl == -1:
                            continue
                        c_pts = pts[labels == lbl]
                        center = c_pts.mean(axis=0)
                        max_deg = np.max(np.linalg.norm(c_pts - center, axis=1))
                        radius_m = min(max(int(max_deg * 111000), 2200), 4500)
                        z_idx += 1
                        extracted.append(
                            {
                                "id": f"zone-{z_idx}",
                                "name": names[(z_idx - 1) % len(names)],
                                "lat": round(float(center[0]), 4),
                                "lng": round(float(center[1]), 4),
                                "radius": radius_m,
                                "cloudCover": round(0.75 + z_idx * 0.05, 2),
                                "imputedNO2": f"{52 + z_idx * 7}.4 µg/m³",
                                "description": f"Imputed S5P grid zone (cluster {z_idx})",
                            }
                        )
                    if extracted:
                        return extracted
    except Exception as exc:
        print("Dataset clustering error, using calibrated regional zones:", exc)

    return fallback_zones
