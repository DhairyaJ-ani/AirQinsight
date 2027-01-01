# Handoff (31 December 2026)

Branch `feat/checked-reasons-pm25-forecast`, committed and pushed to GitHub on 31 December 2026; no pull request yet. "Done since that commit" means since `ede92c4`.
The training data and scripts in `backend/cache/national10` (125 MB) and `backend/cache/hindcast` are not in git: they exist only on this Mac. Do not delete them.

## Done since that commit
1. 2026 days (1 Nov-20 Dec) beside 2025 for six pollutants, with their own model run.
2. CPCB stations decide past-day verdicts in the chat and PDF reports; the map alone never says "within limits". WHO is in the headline.
3. Removed: made-up wind in Plume Flow and simulator, synthetic plume on errors, copied "ensemble" endpoint, fixed culprit names.
4. Simulator uses the percentage asked for and says where its sector shares come from.
5. Chat answers accuracy, sources, CSV, ward priority and health questions (English, Hindi, Marathi).
6. Plume Flow shows each CPCB station's days above 80 µg/m³ / days measured (NO2 satellite days); it no longer asks for the same frame
   thousands of times. `/accuracy` page, `/api/v1/evidence/*` downloads, `DATASET_CARD.md`, `PILOT_KIT.md`, corrected documents.
7. The bundled model runs are found by content, so they work on another computer. Their two folders in `backend/outputs/runs`
   must be committed with the rest (see `.gitignore`).

## Done on 31 December 2026, afternoon (committed)
1. A chat question about drones on a past day gets its own answer, card and PDF: up to three places, a flight plan each, restricted sites left out.
2. Map pin: each listed site shows how much NO2 rises there with the wind from its side (two years of maps), and below the headline the published
   split of Mumbai city's NOx emissions. The chat gives the same split ("how much does traffic contribute"; English, Hindi, Marathi).
   Source: NEERI and IIT Bombay for MPCB, December 2023, Tables 3.36 and 5.5 (`SECTOR_SHARES` in `ml_engine/simulator/scenarios.py`): https://www.mpcb.gov.in/sites/default/files/inline-files/Final_SA%20%26%20EI%20Report_Mumbai.pdf
   It replaced a 2018 note by the same institutes with a very different split (refineries 52.0%, power 23.4%, vehicles 13.9%); expect the question.
   These are emissions, not what people breathe at a point. The report's own model overestimates the yearly NOx at four of its five sites (1.1 to 1.7 times).
   The report also has vehicle NOx for each ward (Table 3.28), not used yet.

## Done after that (committed)
1. Simulator: the 2023 shares (first traffic 28.2%, industry 16.8%, power 34.8%, homes and other 20.2% fixed; now with aircraft: 27.1, 16.2, 33.4 and 23.3%). Construction no longer changes NO2: the report gives it none.
2. Map pin: the 250 m cell's value and what moves it from the model's average (SHAP of the downscaling model), then the listed sites; a wind sign only where both
   years of maps show a rise. The city split left the panel; it is in the chat and in a new sources report ("make a report on the sources of pollution in Mumbai on 23 nov 2025").
3. Tested, not adopted: hourly readings of 27 CPCB stations by wind direction, to name the side pollution comes from. Rule set before the test: at least 90% of clear signs
   return in the other half of the days, at most 10% false signs with mismatched wind. Result: 40% and 49% return, 13.4% false. Do not tune it again on October 2025-December 2026.
4. Tested, not adopted: other grid sizes. The same map averaged over wider cells, against CPCB stations (RMSE; match between places):

   | | 250 m | 500 m | 1 km | 3.9 km |
   |---|---|---|---|---|
   | Nov-Dec 2025 | 21.65; 0.05 | 21.16; 0.17 | 21.01; 0.23 | 21.42; 0.13 |
   | Nov-Dec 2026 | 16.50; 0.10 | 15.82; 0.31 | 15.59; 0.38 | 15.16; 0.45 |

   So a grid finer than 250 m would add detail that is not real. Averaging over about 1.3 km was then tested on data not looked at before: Mumbai other months
   17.76 -> 17.56 and -0.07 -> 0.10, but Delhi 34.68 -> 34.65 and 0.22 -> 0.20, so it failed the rule and the map stays as it is.
   Rerun from `backend`: `PYTHONPATH=. .venv/bin/python cache/national10/scripts/ladder.py` and `hold.py` (seconds).
5. Chat: ward ranking of vehicle NOx (MPCB Table 3.28), what lowers NOx most (Tables 6.1 and 6.3), the last 24 hours at CPCB stations in the inspection and
   health answers; "map and report" now runs both. `./start.sh` installs and starts everything.
6. After three independent reviews (setup, researcher, social impact):
   - Chat: someone who cannot breathe gets 108 first and nothing else (`app/agent/emergency.py`; English, Hindi, Marathi). Health answers use the city named, never Mumbai's readings by default.
   - Chat: 22 Mumbai neighbourhoods (`app/agent/places.py`) with their CPCB station within 2 km and the two-year satellite check; this year against last; "I cannot know this" for deaths and
     court questions; a question that names several dates is told that one day is answered at a time.
   - Station days on which a sensor stays within 1 ug/m3 for five days are left out (`_flat` in `station_check.py`): Mahape completely, most of Powai, parts of six others.
     Scores now: 2025 RMSE 21.8 (the average alone: 21.7), 2026 RMSE 16.3 (16.0); still 0 of 50 and 0 of 7. The table in item 4 was made before this filter.
   - PDF reports no longer say "satisfactory". The map's direction between the years is wrong (CPCB 37.6 -> 34.4, map 33.3 -> 35.2, same 22 stations and days).
   - Setup: the server never opens a Google login; pages with a Google map say when the key is missing; `/map` leads to the home page; the example file has no Earth Engine project of ours.
   - Second round of the same reviews: software for the slide-4 goals 43% -> 48% on average, value for a researcher 5 -> 6 of 10, proven impact 0% (no outside user yet). Setup was 6 of 10
     before its fixes and was not scored again. What the second round found was then fixed (not scored again): emergencies missed or false (`tests/test_emergency.py`, 25 + 25 wordings of our own;
     a doctor should extend them) plus a fixed "Call 108" line under the chat box; both Bandra Kurla Complex stations shown; the PDF no longer says "no place exceeds the limit" when only the map says so;
     questions with the word "map" or "exposed" are understood before a date is asked for; a what-if without a date uses the latest stored day and names it.
   - Still open from the reviews: weekday against weekend, ship share, highest reading of a month, a flag column in the CSV in place of left-out rows, a licence for the map files.
   - The Gemini key in `backend/.env` was refused (401) on 31 December 2026; the chat works without it.
   - Why the map finds 0 of 57 high readings (checked on the pairs file and hourly readings): 56-59% of the variance is between stations and 7-15% between days, so highs are local (other stations
     average 36-40 on the same days); the satellite passes around 13:30, when high days average 63 at the station against about 120 at 21:00-23:00, and only 7 of 50 are above 80 at that hour.
     The map's own values run from 13 to 53. Stretching them to the stations' spread still finds 0 (9 false alarms); an alarm at 35 finds 39 with 947 false alarms.
   - The satellite's pixel is 5.5 x 3.5 km (7 x 3.5 km before 6 August 2019); 3.9 km is only our grid. Say this in the slides.
   - Home page: the measured reading comes first, with one plain sentence; the Login button no longer covers the pollutant buttons.
   - Committed: the chatbot portal, chosen by the team as the one place for everything. A stored day's map is a picture in the chat with the CPCB readings on top (`/api/v1/evidence/map`);
     before, every map request waited for Earth Engine. Another place or day is told at once what is stored: the chat starts no new maps. A Mumbai question without a day uses the latest clear stored day and says so.
     A what-if with two percentages applies each to its own sector (before, the first one was used for all). All eight ready-made questions use stored Mumbai data (`tests/test_chat_portal.py`).
   - Committed: the chat's guard (`app/agent/guard.py`): a list of what it may do (`CAN`), refusals, known form fields only, and while an answer is made no Earth Engine run, no Gemini and no host
     outside `HOSTS` (an audit hook on name lookups). Only this hour's wind for a flight check still asks Earth Engine. New outside services must be added there. Chat text and map popups are escaped
     (`frontend/lib/escapeHtml.ts`): before, a script in a form's location ran in the page. Word forms with macros, embedded objects or a DOCTYPE, or over 2 MB, are refused. Dates in forms are DD/MM/YYYY.
   - Committed: security review fixes, replayed in `tests/test_attacks.py`. `app/core/same_site.py` refuses foreign host names, and changes or live streams asked for by another site
     (when hosting, set `API_HOSTS` and `FRONTEND_URLS`). Uploads open as GeoTIFF only; forms are cut to size before parsing; names are plain text in PDFs; `/files` serves maps, not model files. Admin only
     (`require_operator`: also the owner at this computer in demo mode): drone calibration, telemetry, storing haze readings, file uploads, live OpenAQ lists; `/openaq/fetch` is admin only, always.
     Supabase closed on 31 December 2026: before, anyone with the public key could read `profiles` and `user_activity_logs`. `SUPABASE_KEY` in
     `backend/.env` is now the secret key and `backend/supabase/secure_tables.sql` has been run; checked live: a stranger gets "permission denied" on all three tables, the backend still reads them.
     Not checked: a real login on the site. One login user has no profile, so the backend refuses them.
     Packages: `python-jose` replaced by `pyjwt`; Next.js 16.5.3, Pillow 13 and others updated. Left, no fix published: LightGBM (hostile model files; we load only our own) and Pillow ImageMath (not used).
     Never run `LOCAL_DEMO_MODE` behind a proxy on the same machine: every visitor would look local.
   - Committed: "where do we need a drone" after a question about one neighbourhood now searches all of Mumbai, and the drone PDF has figures for each place
     (`case_service.place_facts`: nearest reading, sites for and against, 250 m estimate, cuts) and the day's map.
   - Committed: airport rule in one place (`ml_engine/report/flightplan.py`, `_airspace`), used by the chat, case file and PDFs. Source: PIB backgrounder on the Drone
     Rules 2021 (RU-35-01-0053-280122), distances from the airport's edge: 5-8 km needs air traffic control, 8-12 km stay below 60 m. Nearer than 5 km no flight is suggested; the
     official text gives no 5 km figure for the red zone, it follows from where yellow starts. The edge is taken as 2.5 km from the airport's centre. Mumbai Airport
     Bus Depot is left out for this; Mumbai Refinery and Trombay are "with conditions" because BARC is about 3 to 4 km away. Not in the code: the Digital Sky polygons, naval sites, and police bans
     (one news site reports a ban for 15 December 2026 to 13 January 2027, not confirmed officially). The ground station is an example in Thane, outside the red zone: set
     `DRONE_HOME_LAT`, `DRONE_HOME_LON` and `DRONE_HOME_NAME` to the real one. The `/drone` page flies to the chat's own targets from legal launch points; its invented zones and NO2 values are gone. A flight goes to the named site's own
     position (`flight_service._aim`), not to the satellite cell's centre; beside a restricted site
     it launches from 0.5 km away instead of 3 km. The pin panel lists each site's finding from `/analyze/contributions` with a "Why?" option.
   - Committed: the case file finds more. Hourly NO2 and PM2.5 of 27 CPCB stations for November and December of 2025 and 2026 are stored in
     `ml_engine/pretrained/station_hours_mumbai.npz` (`python -m ml_engine.report.station_hours` rebuilds it from `backend/cache/hindcast`). A pattern is only claimed if both years show it.
     Also new: aircraft NOx (about 5,800 kg a day, our own calculation), the ward's vehicle NOx, main roads, and Andheri West as its own place (it has no station; before, it got Andheri East's).
     Tested and left out: wind direction at the Andheri station, because the two years disagree.
     Committed: aircraft are now in the city split (3.9%), the simulator's fixed part and the texts. The study leaves their NOx blank in its total (Table 3.36), and its Table 3.20
     (9,140 kg a day) swaps the flights: it has 232,247 international and 76,381 domestic; the Airports Authority has 88,617 and 232,646 (Annexure II, March 2019). The figures per flight, 26 and 8.3 kg,
     are the study's. So our shares differ from the printed ones (power 34.8%, vehicles 28.2%): the chat says why.
     Committed: the panel of a clicked site (`SourcePopup.tsx`) shows its 250 m cell first, with the same block as the pin (`FineCell.tsx`); the ~3.9 km satellite value stays below it as the input.
     Andheri's gap to the other stations fell from +40 to +9 ug/m3 in a year: a changed source or a changed instrument, not known.
   - Fixes from the review of the unpushed commits. "Get air quality data" is no longer an emergency; a what-if leaves out what the user says to keep, and asks back when a cut can be read two ways (`cut_unclear`);
     answers with Mumbai's figures are not given for other cities (`MUMBAI_ANSWERS` in `parser.py`); "how do I complain" gets BMC's and MPCB's contacts; a missing profile is created at the first login (`loadProfile` in `frontend/lib/auth-context.tsx`).
   - Committed: the case file (`app/services/case_service.py`, "Build a case for Trombay on 23 Nov 2025"): measurements, two-year history, places to check with evidence for and against, drone plan,
     what-if, next steps, in three languages and as a PDF. Demo form: `AirQ_Case_File_Request_Form_DEMO.docx`, beside this folder and in `backend/data/sample_inputs`. It says where to look, never who is guilty. It is what sets us apart from MANAS (BMC and IIT Kanpur,
     75 ground sensors planned, PM2.5 and PM10): they show where it is high, we prepare the inspection. Do not say "only we find the source": MANAS plans that too.
7. The team is building sensors for buses and other vehicles. Place them beside a CPCB station first; readings between stations are what the map lacks.

## Chat reading test and research starting point (1 January 2027, committed, not pushed)
- **The fair result comes from two independent testers who wrote 40 new questions each and never saw the code: 7 good, 13 weak, 20 bad, then after
  fixing those 8 good, 12 weak, 20 bad.** Fixes for seen questions do not carry over to new wording, so do not go on adding rules. The next step is a
  language model that only reads the question into fields (task, place, day, cuts), while our code still makes every number. Test it with new questions.
- After the second test only the misleading answers were fixed, not the rest, and nobody has scored the chat since.
- **A local model that only reads the question was built, tested and removed (1 January 2027).** Qwen3-VL 4B in llama.cpp read 34 of 40 questions
  fully right (Granite 4 Tiny MoE in MLX: 28). In the chat, a blind tester graded 40 new questions with / without it: good 20 / 18, weak 13 / 10,
  bad 7 / 12, misleading 2 / 3. The rule written before asked for 4 more good answers, so its code was removed. Do not add another model without the user's word.
  Half of the bad answers are bad in both: the chat had no answer for them, whoever reads the question. Since then it answers PM2.5 by month, day and station, which station was highest,
  up or down between the years, how the map is made, and GRAP (`app/agent/checks.py`, `faq:grap`; the Mumbai part rests on press reports of late 2025).
- `app/agent/suggest.py`: up to three next questions as buttons under each answer. They do not need the model.
- `app/agent/checks.py` stops what used to be answered with another day's values: days without a map, months, "worst day", a number to judge.
- Research data file: `GET /api/v1/evidence/research?place=Worli&date=2025-11-23` (ZIP: hourly, daily with wind, nearby sites, README). Linked in the chat.
- Flights now warn about BARC from any neighbourhood. Before, asking about Mahul alone hid it.
- `RESEARCHER_TEST.md` is the script for two or three real researchers.
- Our own test, too kind because it checks key words: 109 messy questions with the expected answer written first: 73 to fix with (37 right before, 72 after) and 36 kept unseen (19 before, 32 at the first
  look after the fixes; later changes used two of them, so they are no longer a fair test. Write new ones next time).
  `app/agent/rewrite.py` corrects spelling, reads cuts in words and short follow-ups; `tests/test_hard_questions.py` holds examples.
- No place named means Mumbai and no day means the latest clear stored day; the answer says so. Without a CPCB reading the label is a grey
  "NOT CONFIRMED", never a green "LOW".
- Researchers: `app/services/research_service.py` answers "why these values", "what is the cause" and "what next" for a place and a day, in the chat and as a
  section of the paper. Causes are hypotheses, each with a test that could reject it. English only. It needs a CPCB station within 2 km.
- Based on published studies of researchers, not on interviews with our own users. Ask two or three real researchers before the pitch.

## Reports for the reader (1 January 2027, committed, not pushed)

Format update (1 January 2027, committed, not pushed): the researcher PDF now follows the IEEE two-column conference format (A4) and the
officer PDF is a one-page office note with appendices, after the Central Secretariat Manual of Office Procedure (14th edition, paras 15
and 35; the paper has a Related Work section written from the abstracts only; the 16th edition of 2022 was not read, and Maharashtra offices may have their own rules). Not done: equal columns on the
paper's last page, and embedded Times fonts, which IEEE asks for at submission.
- Reader: general, researcher or officer. Set by the switch in the chat and report page, at sign-up (`user_metadata.audience`, no SQL needed), by saying so in the chat, or by the role on a form. It changes layout only and gives no rights.
- Researcher: the PDF is a paper in English (`ml_engine/report/audience.py`). Officer: a note for the file with the law, in three languages. General: the advice now comes first and the technical tables last.
- Papers and laws are a checked list in `ml_engine/report/references.py`, plus ready-made Google Scholar and OpenAlex searches. No crawler and no key. Laws need a legal check before real use.
- Pin panel: "Not assessed" is replaced by a check against the CPCB station of that day (`site_evidence.limit_check`). Only a station within 2 km decides; the map alone never clears a place.

## Checked
All suites pass (474 app, 174 model). `./start.sh` was run by a reviewer in a clean copy on macOS; Windows and Linux were not tried.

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
- Simulator shares are emission shares, not ground-level ones: traffic is probably understated and the power plant overstated. They are Mumbai's, used everywhere.
- Health text needs a clinician; Hindi and Marathi need a fluent reader.
- Own licence for map files, DOI; own-data workflow for industry; alerts for health bodies; more cities.
- `/map` is blank, `/drone` is a simulation and its stick positions are random, phone layout is crowded, Login covers the pollutant picker on narrow windows.
- PDF charts and layout on long texts: only one English report was looked at.
- Pitch, slide 3: 2.5 km should be 3.9 km; "over 20%" should be "over the limit" (that is what the code does).
- Proven impact is 0 until the sessions in `PILOT_KIT.md` are held.

## Review fixes (1 January 2027)
Eleven findings from the review of `ab775d8`, each checked in the chat or the PDF; 902 tests pass.
- Comparisons use the pollutant asked about, and several places get one answer each, never a joint average.
- A place without a station is named as such before all-Mumbai numbers; areas outside `places` (Nerul, Juhu) get no numbers (`_NOT_KNOWN` in `parser.py`).
- A short second question takes the missing place, pollutant, month or year from the one before (`rewrite._same_subject`).
- The officer's note names the BMC only when every station over the limit is in Mumbai (`station_check.city`).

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
