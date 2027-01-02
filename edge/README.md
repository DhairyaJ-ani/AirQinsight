# Edge air rig

Raspberry Pi 5 work for AirQ Insight: a drive logger that geotags gas readings and photos, the first survey, and a smoke-steering simulation.

| Path | What it is |
|---|---|
| `HANDOVER.md` | Wiring, safety rules, setup, driving steps, calibration limits |
| `airquality/` | Runs on the Pi: logger and phone page (`drive.py`, `page.html`), hardware check (`selftest.py`), systemd user service |
| `findpi.sh` | Finds the Pi on the current Wi-Fi |
| `AirQ_Drive_Survey_2027-01-01.pdf` | Survey report, Sion to Chembur |
| `drive-data/` | Code that builds the report (`report.py`, `geo.py`), street map and CPCB feed |
| `hawabaaz/` | Simulation of eight fans steering smoke into a filter, with a preview film |

## Limits

- Gas values are **uncalibrated**. Use them as relative changes, never for compliance or health decisions.
- Raw tracks and photos are not in git, because they can show where people live. `geo.py` and `report.py` need the unit's `airq_2027-01-01.db` in `drive-data/`; ask the team for it.
- Cleaning, checks and calibration are in `backend/ml_engine/mobile/`. No calibration has passed yet.
- Hawabaaz is a 2-D simulation. Nothing physical has been built. On 30 unseen simulated rooms the controller caught 53% of the smoke, against 24% with the fans off and 30% for a simple rule.

## Run

```bash
cd hawabaaz/sim && python3 score.py             # needs numpy, scipy
python3 film.py 70002 out.mp4                   # also needs Pillow, ffmpeg
cd ../../drive-data && python3 geo.py           # needs numpy and the database; report.py also needs matplotlib, reportlab and the checks from ml_engine.mobile.drive
```

Street map data (`osm_corridor.json`): © OpenStreetMap contributors, ODbL. Official readings (`cpcb_*.xml`): CPCB live feed.
