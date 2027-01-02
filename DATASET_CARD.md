# Dataset card: AirQ Insight, Mumbai

| Data | Source | Days | Terms to check before reuse |
|---|---|---|---|
| NO₂ column, 0.035° (~3.9 km) | Copernicus Sentinel-5P, `COPERNICUS/S5P/OFFL/L3_NO2` (Google Earth Engine), cloud fraction under 0.3 | 1 Nov-31 Dec 2025, 1 Nov-20 Dec 2026 | Copernicus Sentinel data terms |
| PM2.5, PM10, SO₂, O₃, CO | CAMS global analysis through Open-Meteo, resampled, not downscaled | same | CAMS and Open-Meteo terms |
| Station readings | CPCB and state boards through OpenAQ, daily means of at least 12 hours | same | OpenAQ and the station owner's terms |
| Weather | ERA5-Land; mixing height from NASA GEOS-CF, **estimated from October 2026 on** because that source has no data | same | Copernicus and NASA terms |
| Weather forecasts (Delhi PM2.5 station forecast only) | [Open-Meteo](https://open-meteo.com/), DWD ICON model | since February 2025 | CC BY 4.0, free for non-commercial use |
| Ground-level NO₂ map, ~250 m cells | This project's model | same | see below |

The satellite itself measures areas of about 5.5 × 3.5 km below its track, larger towards the edges (7 × 3.5 km before 6 August 2019), once a day around 13:30.
0.035° is the grid these measurements are stored on here, not a finer measurement.

The MIT licence covers the code. The team has not yet chosen a licence for its own map files.

## How good is the map?
See `/accuracy` in the app or `GET /api/v1/evidence/accuracy`. In short: useful for comparing days, not for comparing
neighbourhoods, and it found none of the 57 station readings above the CPCB limit. ~250 m is the cell size, not the accuracy.

## Downloads (backend running)
- `/api/v1/evidence/csv`: every station day with CPCB value, map value, error, sources and model run
- `/api/v1/evidence/geotiff?date=2026-12-19`: ground-level map (band 1) and typical error (band 2)
- `/api/v1/historical/{dataset}/{pollutant}/{date}/geotiff`: satellite and CAMS input of a day

## Columns of the CSV
| Column | Meaning |
|---|---|
| `period`, `date` | season, and the day in Indian time |
| `sensor_id`, `station`, `lat`, `lon` | OpenAQ sensor number, station name and owner, position in degrees (WGS84) |
| `cpcb_ugm3` | measured NO₂, daily mean of at least 12 hours, µg/m³ |
| `map_ugm3` | the map's value in the cell that holds the station, µg/m³ |
| `error_ugm3` | map minus station |
| `cpcb_source`, `map_source`, `model_run` | where both values come from, and the ID of the model run |

Left out: days on which a sensor's daily mean stayed within 1 µg/m³ for five days or more, because real air varies more than that.

## Two-year check of one place
```python
import json, urllib.parse, urllib.request
place = {"lat": 19.0035, "lon": 72.8947, "date": "2025-11-23", "source_name": "Trombay"}
url = "http://localhost:8000/api/v1/analyze/source-assessment?" + urllib.parse.urlencode(place)
print(json.dumps(json.load(urllib.request.urlopen(url)), indent=1, ensure_ascii=False))
```
It says on how many clear days of two years the 3.9 km cell was dirtier than its surroundings, and which checks speak against it.

Rebuild the comparison from the model runs: `cd backend && uv run python -m ml_engine.report.accuracy`

## How to cite
> AirQ Insight ground-level NO₂ map for Mumbai (year of download, model run ID from the file). Contains modified Copernicus
> Sentinel data; calibrated with CPCB readings through OpenAQ.

There is no DOI and no peer-reviewed paper yet.
