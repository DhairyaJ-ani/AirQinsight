# Edge air rig

Raspberry Pi 5 work for AirQ Insight: a drive logger that geotags gas readings and photos, and the first survey.

| Path | What it is |
|---|---|
| `HANDOVER.md` | Wiring, safety rules, setup, driving steps, calibration limits |
| `airquality/` | Runs on the Pi: logger and phone page (`drive.py`, `page.html`), hardware check (`selftest.py`), systemd user service |
| `findpi.sh` | Finds the Pi on the current Wi-Fi |
| `AirQ_Drive_Survey_2027-01-01.pdf` | Survey report, Sion to Chembur |
| `drive-data/` | Code that builds the report (`report.py`, `geo.py`), street map and CPCB feed |

## Limits

- Gas values are **uncalibrated**. Use them as relative changes, never for compliance or health decisions.
- Raw tracks and photos are not in git, because they can show where people live. `geo.py` and `report.py` need the unit's `airq_2027-01-01.db` in `drive-data/`; ask the team for it.
- Cleaning, checks and calibration are in `backend/ml_engine/mobile/`. No calibration has passed yet.

## Run

```bash
cd drive-data && python3 geo.py           # needs numpy and the database; report.py also needs matplotlib, reportlab and the checks from ml_engine.mobile.drive
```

Street map data (`osm_corridor.json`): © OpenStreetMap contributors, ODbL. Official readings (`cpcb_*.xml`): CPCB live feed.
