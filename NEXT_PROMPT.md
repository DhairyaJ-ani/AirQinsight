# Prompt for the next Claude

Copy everything below the line into a new session opened in this folder.

---

Continue AirQ Insight, our entry in Hack for Social Cause. Read `HANDOFF.md` first, then `README.md`, `DATASET_CARD.md` and `frontend/AGENTS.md`.
Work on branch `feat/checked-reasons-pm25-forecast`. It is committed and pushed. Do not clean the folder: the training data in `backend/cache` is not in git.

## Rules
- Never lie about a number on the site. A model replaces the current one only if it wins on hidden stations or later days, by a rule written before the test.
- Do not count a reading as "found" because the limit was lowered: always give the false alarms beside it. Do not test on days or stations used in training.
- Keep what works and how it looks. Small changes, one at a time.
- Do not commit or push unless I ask. Do not show values from `.env`. I create accounts and type passwords myself.
- Do not break CPCB's encrypted download links. Leave out March 2020 to December 2021 (COVID).
- Hosting, Docker and the phone layout are for later. Buses and Raspberry Pi sensors are future scope.
- Check the weekly usage first. At 95% update `HANDOFF.md` and stop.

## Already tried, do not repeat
Six map models on 605 places (2018-2026), nine on Mumbai stations, and mixing in station readings. None found the high readings at hidden stations without
many false alarms. The map's inputs do not contain street peaks. Older daily readings lowered the forecast error only 2-4%, and next-day warnings at stations did not beat "same as today". Scores are in `HANDOFF.md`.

## Do, in this order
1. **MOSDAC, only if I say that the account is approved.** INSAT-3DR/3DS sees haze (aerosol), not NO2, so use it for PM2.5, not for the NO2 map. Read
   MOSDAC's data terms, download a few days over Mumbai, and test whether PM2.5 at hidden CPCB stations improves in both 2025 and 2026. Add it only if it does.
2. **High readings, at the stations.** Tested on 31 December 2026 and not adopted (see `HANDOFF.md`): eight next-day warning models did not beat "same as
   today". Do not tune them again on October-December 2025, October-December 2026 or January-March 2026: those months have been looked at.
   Untested: older hourly readings from OpenAQ (Mumbai from 2019). Try them only if I ask, and judge on months after December 2026.
3. **High readings, between stations.** Needs new information. Check whether free hourly traffic data exists for Mumbai with terms that allow this use.
   If not, write the plan for placing our own sensors beside a CPCB station first.
4. **Pitch.** Draft corrections for me to approve: 2.5 km is 3.9 km; "over 20%" is "over the limit"; do not say "trained on 10 years of CPCB data".
5. **Proof of impact.** Help me run the sessions in `PILOT_KIT.md` with real people. Impact stays 0 until they happen.

## Where to work
Work and train on this Mac: the downloaded data is here (`backend/cache/national10`, `backend/cache/hindcast`, not in git) and the tree models train in seconds.
My PC (RTX 5060 Ti) is not needed unless a neural network on many years of hourly data takes too long here; ask me first.
Earth Engine is in restricted mode (quota used up), so do not plan large downloads from it.

## State on 31 December 2026
All 337 app tests pass. The chat and the live map warn when a station may stay high, with the measured hit rate, and the chat says when its forecast does not
reach the day asked about. `.claude/launch.json` starts the two preview servers and stays out of git.
