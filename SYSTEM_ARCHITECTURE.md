# AirQ Insight: System Architecture

*Updated: 2 January 2027. It describes the code as it is. Exact package versions: `frontend/package-lock.json` and `backend/uv.lock`.*

---

## 1. What the system does

AirQ Insight brings together satellite maps, weather, CPCB station readings and emission studies, and turns them into maps, forecasts, case files, PDF reports and drone inspection plans. It is built for pollution control boards, city planners, researchers and residents.

- **Measured:** hourly readings of CPCB stations (through OpenAQ), uploaded street readings, and drives of our mobile unit.
- **Estimated:** ground-level NO₂ on a grid of 250 m cells, made from a satellite image with cells of about 3.9 km. 250 m is the size of a map cell.
- **Forecast:** NO₂ and PM2.5 at CPCB stations in Mumbai and Delhi, up to 24 hours after the latest reading.

Where a CPCB station with usable readings is within 2 km, its reading comes first and the map's estimate below it. Only stations decide whether a limit was exceeded.

Accuracy figures: `/accuracy` page and [DATASET_CARD.md](DATASET_CARD.md).

---

## 2. The parts

```mermaid
flowchart LR
    Web["Web app<br/>Next.js, React"] -->|"/api/v1"| API["API<br/>FastAPI"]

    API --> Chat["Chat<br/>LangGraph"]
    API --> Services["Services<br/>case files, reports, simulator,<br/>drone plans, station checks"]
    Chat --> Services

    Services --> Maps["Stored days<br/>satellite maps, 250 m NO₂ maps"]
    Services --> Live["Live station forecast<br/>own process, stored answers"]
    Services --> Stations["Station tables<br/>CPCB through OpenAQ"]

    Updater["Updater<br/>latest_days.py"] -->|"new days"| Maps
    EE["Google Earth Engine<br/>Sentinel-5P, CAMS, ERA5"] --> Updater
    OpenAQ["OpenAQ"] --> Updater
    OpenAQ --> Live
```

| Part | Where | Job |
| :--- | :--- | :--- |
| Web app | `frontend/app/` | Pages and maps |
| API | `backend/app/api/v1/`, `backend/app/agent/api.py` | Checks requests and calls the services |
| Services | `backend/app/services/` | One file per feature; all numbers shown in the app come from here or from `ml_engine` |
| Chat | `backend/app/agent/` | Reads a question, calls the services, writes the answer in English, Hindi or Marathi |
| Models and physics | `backend/ml_engine/` | 250 m map, station forecast, plume physics, reports, flight plans |
| Updater | `backend/app/services/latest_days.py` | Adds new days while the backend runs |
| Mobile unit | `edge/`, `backend/ml_engine/mobile/` | Logger for the Raspberry Pi; checks and calibrates a drive |
| Kubernetes demo | `deploy/` | Three copies of the backend, Redis, and simulated users |

---

## 3. Web app

| Page | Shows |
| :--- | :--- |
| `/` | Map of a day, station readings, and a panel for the clicked place |
| `/visualization` | Plume Flow: stored days as an animation, and the live CPCB map with its forecast |
| `/simulator` | What a cut in emissions might change |
| `/chatbot` | The chat, with cards, maps and PDFs |
| `/reports` | PDF reports for the general reader, a researcher or an officer |
| `/drone` | Flight plans on a map; the flight itself is a simulation |
| `/globe` | NO₂ of the whole world and transport across borders |
| `/swarm` | 3D view of the city |
| `/upload` | GeoTIFF maps and street readings |
| `/accuracy` | How the map compares with the stations |
| `/login`, `/signup` | Supabase accounts |

Maps are sent as GeoTIFF and decoded in the browser. `/map` leads to the home page.

---

## 4. API

Everything is under `/api/v1`; the full list with inputs and answers is at `/docs` when the backend runs.

| Group | Used for |
| :--- | :--- |
| `downscale` | Available days, map layers, highest places, processing an uploaded map |
| `historical` | The stored datasets as files and tables |
| `trends` | Value and physics forecast at a point, live station forecast, live city map, Excel export |
| `evidence` | Station readings, accuracy, street readings, drives, research data, map picture |
| `analyze` | Nearby sites and what the wind and two years of maps say about them |
| `simulator` | What-if runs and their PDF |
| `reports` | Area analysis and PDFs |
| `agent` | The chat and its forms |
| `drone` | Targets and flight controller data |
| `globe` | World map and transport across borders |
| `pollutants` | The six pollutants with their units and limits |
| `auth`, `admin` | Sign-in, user list, blocking, data upload |

---

## 5. Data

| Data | Source | Detail |
| :--- | :--- | :--- |
| NO₂ column | Sentinel-5P TROPOMI | One pass a day, about 13:30; on a grid of about 3.9 km; µmol/m² |
| PM2.5, PM10, SO₂, O₃, CO | CAMS model | Ground level; about 40 km, resampled |
| Weather | ERA5 | Wind, temperature, height of the mixing layer |
| Station readings | CPCB through OpenAQ | Hourly, 2 to 10 hours late |
| Land use, roads, height | Earth Engine datasets | Inputs of the 250 m map |
| Sources of NOₓ | NEERI and IIT Bombay for MPCB, 2023 | Sector shares of the simulator |

Bundled days: 1 November to 31 December 2025 and 1 November to 20 December 2026. The updater puts newer ones in `backend/data/latest/`; days made from fast satellite data are marked "Preliminary" and replaced later. Details: [SAMPLE_DATA_AND_TEST_CASES.md](SAMPLE_DATA_AND_TEST_CASES.md).

---

## 6. Models

### 6.1 The 250 m NO₂ map
1. **Clouds:** missing cells are filled by space-time kriging from the same day and up to four days before and after (`gapfill.py`, `kriging.py`).
2. **Finer grid:** area-to-point kriging, plus 15% of the detail of XGBoost, Random Forest and LightGBM, which use land use, roads and weather (`downscaling/`). The weights of the three are learned on separate days in each run.
3. **Conservation:** the average of the fine cells equals the satellite cell they came from.
4. **Ground level:** a model trained on CPCB stations across India turns the column into µg/m³ (`surface.py`, `national.py`).

`pipeline.py` runs these steps. Results are stored, so the app reads files and does not run the models for each request.

### 6.2 Station forecast
- **Model:** XGBoost + LightGBM (`forecasting/station_trees.py`), 1 to 24 hours ahead, for NO₂ and PM2.5 in Mumbai and Delhi. Mumbai's NO₂ model also reads 15-minute values for the next three hours.
- **Backup for NO₂:** a ConvLSTM on a 1 km grid, 1 to 6 hours ahead (`forecasting/station_convlstm.py`). It runs only when the first model fails.
- **Other pollutants:** readings without a forecast.

`app/services/station_forecast_service.py` serves it:
- The model runs in its own process, one at a time for each city and pollutant, so cities do not wait for each other.
- An answer is stored for one hour (`backend/cache/live/`). After that the stored one is given at once while a new one is made, as long as its readings are at most 12 hours old.
- If the feed fails, the last good answer is shown with the time of its readings.
- Once those readings are more than 24 hours old, the answer carries `stored_example`. The pages then say "Stored example, not live" with the date, and the chat does not use it for "now".

### 6.3 Plume physics
A 2D advection-diffusion solver moves a day's map with the wind (`forecasting/physics.py`). It gives the values 3, 6, 12 and 24 hours ahead at a clicked place, the chat's map forecast and the plume in reports:

$$\frac{\partial C}{\partial t} + u \frac{\partial C}{\partial x} + v \frac{\partial C}{\partial y} = D_x \frac{\partial^2 C}{\partial x^2} + D_y \frac{\partial^2 C}{\partial y^2} - k\,C$$

Map forecasts use physics only.

### 6.4 Simulator
`simulator/` applies cuts per sector to a stored day, with the sector shares of the 2023 study, the stored wind and the plume of each source.

### 6.5 Reasons behind a value
SHAP values show what moves a 250 m cell away from the model's average (`xai/surface_shap.py`). For nearby sites, `site_evidence.py` compares two years of maps with the wind from the site's side. Neither proves who caused the pollution, and no percentages are given for ozone.

---

## 7. Chat

One question runs through a fixed chain in `agent/graph.py`:

`parse_intent` → `validate` → `execute_tools` → `detect_triggers` → confidence, analysis, reasons, forecast, simulator, compliance, drone, report → `mission_controller`

- Each step adds its part only when the question needs it. Greetings, help and general questions go straight to an answer.
- The chat uses stored maps and starts no new ones.
- `guard.py` lists what the chat may do. While it answers, it cannot reach Earth Engine, Gemini or any host that is not on its list. Only the wind for a flight check still asks Earth Engine.
- Emergencies get the number 108 first (`emergency.py`).
- Conversations are kept for one hour in memory, or in Redis when `REDIS_URL` is set.

---

## 8. Reports and limits

- `ml_engine/report/` makes the PDFs: general, researcher (paper layout, English) and officer (a note for the file).
- Gemini can write short texts for a report if a key is set. Every number in them must be in the facts we computed; otherwise our own text is used (`report/llm.py`).
- Limits are the CPCB's NAAQS and the WHO guidelines of 2021:

| Pollutant | Time | CPCB | WHO 2021 | Unit |
| :--- | :--- | :---: | :---: | :--- |
| PM2.5 | 24 h / year | 60 / 40 | 15 / 5 | µg/m³ |
| PM10 | 24 h / year | 100 / 60 | 45 / 15 | µg/m³ |
| NO₂ | 24 h / year | 80 / 40 | 25 / 10 | µg/m³ |
| SO₂ | 24 h | 80 | 40 | µg/m³ |
| O₃ | 8 h | 100 | 100 | µg/m³ |
| CO | 8 h | 2 | – | mg/m³ |

---

## 9. Security

- Sign-in is by Supabase; the backend checks the signature of each token (`core/security.py`). Three levels: user, operator (the owner at this computer in demo mode, or an admin), admin.
- `LOCAL_DEMO_MODE` lets requests from the same computer in without a login. Never use it on a server.
- `core/same_site.py` refuses unknown host names and changes asked for by other sites.
- Uploaded maps are opened as GeoTIFF only, up to 32 MB. `/files` serves maps, not model files.
- Keys are only in `.env` files, which are not in git.

---

## 10. Running it

```bash
./start.sh                           # installs and starts everything (macOS, Linux)
cd backend && uv run pytest          # tests
cd frontend && npm run build         # production build
deploy/demo.sh                       # several copies on a local Kubernetes cluster
```

Presentation without internet: `ML_ENGINE_OFFLINE=true` in `backend/.env` stops all calls to Earth Engine and Gemini and uses stored results. Base maps, the 3D globe and sign-in still need the internet.

---

## 11. Where to find what

| Part | Files |
| :--- | :--- |
| 250 m map | `backend/ml_engine/pipeline.py`, `downscaling/`, `gapfill.py`, `surface.py` |
| Live station forecast | `backend/app/services/station_forecast_service.py`, `backend/ml_engine/forecasting/station_trees.py`, `station_convlstm.py` |
| Plume physics | `backend/ml_engine/forecasting/physics.py`, `backend/ml_engine/dispersion.py` |
| Simulator | `backend/ml_engine/simulator/`, `backend/app/services/simulator_service.py` |
| Case file | `backend/app/services/case_service.py` |
| Nearby sites | `backend/app/services/site_evidence.py` |
| Chat | `backend/app/agent/graph.py`, `parser.py`, `specialists.py`, `mission_controller.py` |
| Flight plans | `backend/ml_engine/report/flightplan.py`, `backend/app/services/flight_service.py` |
| PDF reports | `backend/ml_engine/report/pdf.py`, `audience.py` |
| Limits | `backend/ml_engine/compliance.py`, `pollutant_registry.py` |
| Training the national model | `backend/ml_engine/national.py` |
