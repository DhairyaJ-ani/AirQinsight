# Handoff (31 December 2026)

Branch `feat/checked-reasons-pm25-forecast`, committed and pushed to GitHub on 31 December 2026; no pull request yet. "Done since that commit" means since `ede92c4`.
The training data and scripts in `backend/cache/national10` (125 MB) and `backend/cache/hindcast` are not in git: they exist only on this Mac. Do not delete them.

## Done since that commit
1. 2026 days (1 Nov-20 Dec) beside 2025 for six pollutants, with their own model run.
2. CPCB stations decide past-day verdicts in the chat and PDF reports; the map alone never says "within limits". WHO is in the headline.
3. Removed: made-up wind in Plume Flow and simulator, synthetic plume on errors, copied "ensemble" endpoint, fixed culprit names.
4. Simulator uses the percentage asked for and says that its sector shares are assumed.
5. Chat answers accuracy, sources, CSV, ward priority and health questions (English, Hindi, Marathi).
6. Plume Flow shows each CPCB station's days above 80 µg/m³ / days measured (NO2 satellite days); it no longer asks for the same frame
   thousands of times. `/accuracy` page, `/api/v1/evidence/*` downloads, `DATASET_CARD.md`, `PILOT_KIT.md`, corrected documents.
7. The bundled model runs are found by content, so they work on another computer. Their two folders in `backend/outputs/runs`
   must be committed with the rest (see `.gitignore`).

## Done on 31 December 2026, afternoon (committed, not pushed)
1. A chat question about drones on a past day gets its own answer, card and PDF: up to three places, a flight plan each, restricted sites left out.
2. Map pin: each listed site shows how much NO2 rises there with the wind from its side (two years of maps), and below the headline the published
   split of Mumbai city's NOx emissions. The chat gives the same split ("how much does traffic contribute"; English, Hindi, Marathi).
   Source: NEERI and IIT Bombay for MPCB, December 2023, Tables 3.36 and 5.5 (`CITY_SHARES` in `site_evidence.py`): https://www.mpcb.gov.in/sites/default/files/inline-files/Final_SA%20%26%20EI%20Report_Mumbai.pdf
   It replaced a 2018 note by the same institutes with a very different split (refineries 52.0%, power 23.4%, vehicles 13.9%); expect the question.
   These are emissions, not what people breathe at a point. The report's own model overestimates the yearly NOx at four of its five sites (1.1 to 1.7 times).
   The report also has vehicle NOx for each ward (Table 3.28), not used yet.

## Checked
All suites pass (177 + 144 app, 91 + 83 model). A clean copy of what git would ship passes the app tests.

## Not solved
- **The map misses high readings and cannot rank places.** Adding station readings (kriging, each station hidden in turn) did not
  help: still 0 of 50 and 0 of 7. Nine models trained on the Mumbai stations (extra weight on high days, 90th percentile, distance to
  main roads) were tested on hidden stations and a hidden year on 31 December 2026: none passed, so the map was kept. The best one
  (weather and satellite, no land use) lowered RMSE from 21.5 to 19.8 (2025) and 16.5 to 16.1 (2026) but found no high reading.
  Likely causes: 27 stations are few, and close stations disagree (Kherwadi MPCB and Bandra Kurla Complex IITM, about 1 km apart by CPCB's own positions; OpenAQ's position of the second is 1 km off:
  21 and 46 on the same 18 days of 2025). 39 of the 50 high readings of 2025 come from IITM stations, none from MPCB; ask CPCB why.
  Do not repeat this without new data (more cities, or sensors placed together to compare them).
- Hosting: the demo user works from localhost only, on purpose. Docker or a server needs Supabase login or a decision to open the demo.
  `FRONTEND_URLS` and `NEXT_PUBLIC_API_URL` are ready. No Docker files, no CI.
- Simulator shares (38/32/15/15) are still assumed. The inventory now shown at a map pin differs (industry and power 51.6%, vehicles 28.2% of NOx emitted), but it
  counts emissions, not ground-level air, so decide how to use it before changing the simulator.
- Health text needs a clinician; Hindi and Marathi need a fluent reader.
- Own licence for map files, DOI; own-data workflow for industry; alerts for health bodies; more cities.
- `/map` is blank, `/drone` shows simulated values, phone layout is crowded, Login covers the pollutant picker on narrow windows.
- PDF charts and layout on long texts: only one English report was looked at.
- Pitch, slide 3: 2.5 km should be 3.9 km; "over 20%" should be "over the limit" (that is what the code does).
- Proven impact is 0 until the sessions in `PILOT_KIT.md` are held.

## Done, not adopted: retrain the map on more years (31 December 2026)
- **Result:** none of six models passed, so today's map stays. Trained on 129,826 station days of 605 places (2018-19, Jan-Feb 2020, 2022, 2025-26).
  Hidden Mumbai stations, map -> best model per year: RMSE 21.4 -> 21.8 (2025), 16.5 -> 15.8 (2026, but that model has 26.7 in 2025).
  High readings found: 0 of 60 by the map and by five models. The sixth found 31 of 53 in 2025 with 101 false alarms, and 0 of 7 in 2026.
  All scores: `backend/cache/national10/scores.txt`. ("chance" is a warning score, so ignore its RMSE.)
- **Meaning:** with the map's present inputs (one early-afternoon satellite pass, 3.9 km cells, weather, land use), more years and places do not reveal
  street peaks. Next useful step is new information: hourly traffic, or sensors on the ground placed first beside a CPCB station.
- **Question:** does a model trained on CPCB readings of about 640 places, 2018-2026, beat today's map at hidden Mumbai stations?
- **Data:** OpenAQ daily means (from 2016), every third day of Sentinel-5P + ERA5 + land use. March 2020-December 2021 is left out (COVID).
  OpenAQ has little or nothing for 2023-24. Readings before July 2018 have no Sentinel-5P image, so the map cannot learn from them.
- **CPCB's own files** exist for 2017-2026 without login, but their download link is encrypted against scripts. Do not break it; ask CPCB for the data.
- **Today's map** already learned from 212 stations in 115 cities, 2019-2022.
- **Pass rule, set before the results:** lower RMSE than the map in both 2025 and 2026, better match between places in both, and more
  high readings (> 80) found than false alarms. Otherwise keep today's map.
- **Files:** `backend/cache/national10` (not in git). Downloads resume where they stopped. From `backend`, with `S=cache/national10/scripts` and
  `D=cache/national10`: `days10.py $D`, `ee10.py $D static`, `ee10.py $D daily`, `mum10.py $D`, then `tab10.py $D`, `score10.py $D map`,
  `score10.py $D <plain|mumbai|high|mumbai+high|q85|chance>`.
- **Station positions:** OpenAQ and CPCB differ for Bandra Kurla Complex IITM (1.0 km), Khindipada-Bhandup West (0.7 km) and Borivali East MPCB (0.4 km);
  the other 24 Mumbai stations are the same. **Corrected** in `cpcb_no2_stations.csv` with CPCB's list (`backend/data/cpcb_stations.csv`) and the accuracy
  recomputed: 2025 mean error 16.6 -> 16.5, RMSE 21.5 -> 21.6, places 0.03 -> 0.05; 2026 places 0.11 -> 0.10; still 0 of 50 and 0 of 7.
  The live forecast keeps OpenAQ's positions, because its stored models were trained with them.

## Tested: older CPCB years for the forecast (31 December 2026)
Question: will a CPCB station in Mumbai be above 80 tomorrow? Uses that station's readings up to today, so no satellite is needed.
Test months October-December; March 2020-December 2021 left out; every model learned only from days before the test.

| | 2025: found of 63 (false alarms), RMSE | 2026: found of 11 (false alarms), RMSE |
|---|---|---|
| Same as today | 38 (25), 7.8 | 2 (8), 8.6 |
| One year, Mumbai | 36 (28), 8.4 | 3 (13), 8.2 |
| All years, Mumbai | 36 (39), 8.0 | 4 (11), 8.3 |
| One year, India | 45 (53), 7.9 | 3 (8), 8.1 |
| All years, India | 43 (53), 7.6 | 2 (7), 7.9 |

More years lower the RMSE a little (2-4% for India) and do not find more high days. No weather was used, and nothing in the app changed.
Mumbai readings in OpenAQ start in 2019; India's in 2016. Rerun (18 s, no GPU): `tomorrow10.py $D`.
The live hourly forecast was trained on about one year, up to 25 September 2026. Older **hourly** readings have not been downloaded or tested.

## Tested, not adopted: next-day high NO2 warnings at stations (31 December 2026)
Pass rule, set before the results: in October-December of both 2025 and 2026, more high days (> 80) found than "same as today", no more false alarms, RMSE no
worse. Eight versions (India or Mumbai history; days only, or with neighbouring stations, the day's hours and the weather forecast of the day before): **none passed**.
The app is unchanged. The most promising one (India, hours and weather) then got one test on months not looked at before:

| Found / high days (false alarms), RMSE | Oct-Dec 2025 | Oct-Dec 2026 | Jan-Mar 2026 |
|---|---|---|---|
| Same as today | 38/63 (25), 7.8 | 2/11 (8), 8.6 | 22/37 (15), 9.6 |
| Model | 48/63 (49), 7.5 | 2/11 (6), 7.7 | 17/37 (9), 8.6 |

The model predicts the amount better (RMSE 4-11% lower) but does not warn better. Hourly readings start in February 2025; older hourly ones were not downloaded.
Rerun from `backend`: `warn10.py $D 2025`, `warn10.py $D 2026`, `warn10_jan.py $D` (each under two minutes, no GPU). Weather: Open-Meteo previous runs.

## Added instead: a simple station warning (31 December 2026)
Plume Flow, live CPCB NO2 view (Mumbai and Delhi): a station whose last 24 hours averaged above 80 is red and "may stay high" for the 24 hours after the
latest reading. It is a rule, not a model, and the page says so. Measured on hourly readings, February 2025-December 2026: Mumbai 59% of warnings right,
61% of high periods caught; Delhi 75% and 74%. Rerun: `python -m ml_engine.report.next_day`. It is hidden once its 24 hours have passed, and its text box on phones.
It cannot warn of the first high day. The chatbot adds the same warning and hit rate to live NO2 forecast answers (English, Hindi, Marathi). Code: `ml_engine/report/next_day.py`, `may_stay_high` in `/api/v1/trends/live-map`.

Live forecast answers start with a note when the forecast ends before or during the day asked about ("tomorrow", "day after tomorrow", "next 3 days", "next week",
a date; also Hindi and Marathi). "Today" and "tomorrow" now follow Indian time.

## Earth Engine quota
On 31 December 2026 Earth Engine answered that the project "has exceeded its noncommercial compute quota and is now in restricted mode". Do not start large
Earth Engine downloads; the stored maps do not need it.
