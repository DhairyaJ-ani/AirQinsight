# 🌍 AirQ Insight: Satellite-Based Air Quality Downscaling & Environmental Decision Support

[![Tests](https://img.shields.io/badge/Tests-1074%20Passed-brightgreen.svg)](SAMPLE_DATA_AND_TEST_CASES.md)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688.svg?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![Next.js](https://img.shields.io/badge/Next.js-16.3-black.svg?logo=next.js&logoColor=white)](https://nextjs.org)
[![React](https://img.shields.io/badge/React-19.0-61DAFB.svg?logo=react&logoColor=black)](https://react.dev)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.6-EE4C2C.svg?logo=pytorch&logoColor=white)](https://pytorch.org)
[![Python](https://img.shields.io/badge/Python-≥3.12-3776AB.svg?logo=python&logoColor=white)](https://www.python.org)
[![LangGraph](https://img.shields.io/badge/LangGraph-Multi--Agent-orange.svg)](https://langchain-ai.github.io/langgraph/)
[![License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

> **AirQ Insight** bridges the gap between coarse satellite Earth observations (~3.9 km Sentinel-5P TROPOMI cells and the ~40 km CAMS model), atmospheric physics, and municipal regulatory enforcement. It transforms macro-scale atmospheric columns into maps on a grid of ~250 m cells, physical plume forward trajectories, explainable source attributions (SHAP), regulatory compliance audits (CPCB/NAAQS), and automated UAV/drone inspection flight plans.

---

## 📑 Table of Contents

- [1. Problem Statement & Mission](#1-problem-statement--mission)
- [2. Key Features & Capabilities](#2-key-features--capabilities)
- [3. System Architecture](#3-system-architecture)
- [4. Repository Structure](#4-repository-structure)
- [5. Quick Start & Setup Instructions](#5-quick-start--setup-instructions)
  - [Prerequisites](#prerequisites)
  - [Zero-Dependency Local Demo Mode](#zero-dependency-local-demo-mode)
  - [Backend Setup (FastAPI)](#backend-setup-fastapi)
  - [Frontend Setup (Next.js)](#frontend-setup-nextjs)
- [6. Sample Data Catalog](#6-sample-data-catalog)
- [7. Automated Testing Suite (1074 Tests)](#7-automated-testing-suite-1074-tests)
- [8. API Reference](#8-api-reference)
- [9. Regulatory & Scientific Grounding](#9-regulatory--scientific-grounding)
- [10. Companion Documentation](#10-companion-documentation)

---

## 1. Problem Statement & Mission

Satellite-borne spectrometers like **Sentinel-5P (TROPOMI)** provide daily global observations of atmospheric pollutants such as Nitrogen Dioxide ($\text{NO}_2$), Sulfur Dioxide ($\text{SO}_2$), and Carbon Monoxide ($\text{CO}$). However, utilizing this data for municipal air quality enforcement faces severe operational challenges:
1. **Resolution Mismatch:** Native satellite pixels are coarse (~3.9 km as we use them), blurring individual industrial stacks, construction sites, and highway corridors into general regional haze.
2. **Column vs. Surface Disparity:** Satellites measure tropospheric vertical column density ($\mu\text{mol/m}^2$), whereas citizen health and Central Pollution Control Board (CPCB) standards govern ground-level breathing mass concentration ($\mu\text{g/m}^3$).
3. **Actionability Gap:** Regulators and State Pollution Control Boards (SPCBs) need actionable evidence: *Which places should be checked first, and why? What was really measured there? Where would a drone add a measurement that no station gives?*

**AirQ Insight solves this end-to-end** through machine learning downscaling, physics-based atmospheric advection-diffusion solvers, game-theoretic explainable AI (SHAP), counterfactual policy simulators, and autonomous multi-agent taskforces.

### UN Sustainable Development Goals

| Goal | How the project supports it |
| :--- | :--- |
| [11.6](https://sdgs.un.org/goals/goal11): less environmental impact of cities, including air quality | Case files show what was measured, which places to check and what a cut in emissions might change |
| [3.9](https://sdgs.un.org/goals/goal3): fewer deaths and illnesses from pollution | Station readings are compared with the CPCB and WHO limits, with general health advice |

**Not proven yet:** no office uses the project so far.

### Team Poyon Oil (Maharashtra)

| Member | Role |
| :--- | :--- |
| Dhairya | AI/ML integration, backend and portal |
| Ameya | Core downscaling model and physics |
| Krish | Hardware and drone pipeline |

---

## 2. Key Features & Capabilities

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                             AirQ Insight Platform                           │
├──────────────────────┬──────────────────────┬───────────────────────────────┤
│ 🛰️ ML Downscaling    │ 💨 Plume Dispersion  │ 🎯 Explainable AI (SHAP)      │
│  3.9 km → 250 m      │  2D Advection-Diff   │  Game-theoretic drivers       │
│  Mass conservation   │  ERA5 wind coupling  │  Entropy-scaled confidence    │
├──────────────────────┼──────────────────────┼───────────────────────────────┤
│ 🧪 Multi-Pollutant   │ 🎮 What-If Simulator │ 🤖 Specialist Agents          │
│  NO₂, PM2.5, PM10,   │  Traffic/Industry    │  8 LangGraph specialist       │
│  SO₂, O₃, CO         │  Counterfactuals     │  agents with mission cards    │
├──────────────────────┼──────────────────────┼───────────────────────────────┤
│ 🚁 Drone Inspection  │ 📜 CPCB Compliance   │ 🌐 3D Atmospheric Globe       │
│  Wind-aware paths    │  Automated NAAQS     │  Three.js planetary view      │
│  Waypoint export     │  PDF audit briefs    │  Transboundary tracking       │
└──────────────────────┴──────────────────────┴───────────────────────────────┘
```

- **Physics-Ensemble Satellite Downscaling:** Downscales regional satellite rasters from coarse resolution (~3.9 km) to a ~250 m grid with **area-to-point kriging** plus 15% of the detail of an **XGBoost + Random Forest + LightGBM** ensemble, whose weights are learned on separate days. The average of the fine cells equals the satellite cell. Cloud gaps are filled by **space-time kriging**. Ground-level NO₂ is calibrated against CPCB stations.
- **Unified Multi-Pollutant Framework:** Complete support for 6 key pollutants ($\text{NO}_2$, $\text{PM}_{2.5}$, $\text{PM}_{10}$, $\text{SO}_2$, $\text{O}_3$, $\text{CO}$) while maintaining strict scientific separation between satellite column densities and breathing-level mass concentrations.
- **Physical Plume Advection & Spatiotemporal Forecasting:** Physics engine solving the 2D Advection-Diffusion Equation with wind fields, moving a day's map with the wind up to 24 hours ahead. An XGBoost + LightGBM ensemble forecasts NO₂ and PM2.5 up to 24 hours ahead at CPCB stations in Mumbai and Delhi from their live readings, with a ConvLSTM (NO₂, 6 hours) as backup. Plume Flow shows it as a live map, next to the live readings of PM10, SO₂, CO and O₃. Places within 2 km of a CPCB station are checked there; drones are planned only for the rest.
- **Explainable AI (XAI) & Dynamic Attribution:** Employs SHAP TreeExplainers to decompose observed concentrations into feature-level drivers (road traffic density, boundary layer height, industrial proximity, wind stagnation) accompanied by entropy-grounded confidence scores.
- **Interactive Policy "What-If" Counterfactual Simulator:** Lets municipal authorities try out possible measures (e.g., 30% odd-even traffic reduction, 50% industrial stack abatement, construction bans) and project local concentration decreases.
- **Autonomous Multi-Agent Taskforce (LangGraph):** Orchestrates 8 specialist agents (Analysis, XAI, Forecast, Simulator, Compliance, Drone, Report, and Ensemble) that autonomously triage environmental hazards and synthesize PDF compliance briefs.
- **Precision Drone Flight Inspection:** Generates wind-compensated polygon-perimeter and crosshatch flight waypoints for drone inspections; the drone page is a simulation, nothing flies.
- **3D Atmospheric Globe:** WebGL/Three.js-powered interactive globe visualizing transboundary atmospheric transport and global column densities.

---

## 3. System Architecture

AirQ Insight is engineered with a modular architecture comprising an asynchronous **FastAPI backend** and a high-performance **Next.js 16 (React 19) frontend** with client-side WebGL / MapLibre GL rendering.

```mermaid
flowchart TB
    subgraph ClientLayer ["Frontend Client Layer (Next.js 16 + React 19)"]
        UI_Home["Geospatial Map (/)"]
        UI_Plume["Plume Dispersion (/visualization)"]
        UI_Sim["Policy Simulator (/simulator)"]
        UI_Drone["Drone Mission Control (/drone)"]
        UI_Agent["AI Agent Assistant (/chatbot)"]
        UI_Reports["Compliance Reports (/reports)"]
        UI_Globe["3D Atmospheric Globe (/globe)"]
        UI_Upload["GeoTIFF Ingestion (/upload)"]
    end

    subgraph APILayer ["Backend API Gateway (FastAPI 0.115+)"]
        API_Downscale["/api/v1/downscale"]
        API_Pollutants["/api/v1/pollutants"]
        API_Historical["/api/v1/historical"]
        API_Trends["/api/v1/trends"]
        API_Simulator["/api/v1/simulator"]
        API_Drone["/api/v1/drone"]
        API_Agent["/api/v1/agent"]
        API_Reports["/api/v1/reports"]
        API_Globe["/api/v1/globe"]
        API_Auth["/api/v1/auth"]
    end

    subgraph AgentGraph ["Multi-Agent Orchestrator (LangGraph)"]
        MC["Mission Controller"]
        IntentParser["Intent & Entity Parser"]
        TriggerDetector["Autonomous Trigger Engine"]
        
        subgraph SpecialistAgents ["Specialist Agent Pipeline"]
            Node_Ens["Ensemble Confidence Node"]
            Agent_Analysis["Analysis Specialist"]
            Agent_XAI["XAI Specialist (SHAP)"]
            Agent_Forecast["Forecast Specialist"]
            Agent_Sim["Scenario Simulator Agent"]
            Agent_Compliance["Compliance Specialist (NAAQS)"]
            Agent_Drone["Drone Mission Planner"]
            Agent_Report["Report Generator (PDF/Docx)"]
        end
    end

    subgraph MLEngine ["AI/ML & Scientific Computing Engine"]
        Downscaler["Downscaling Ensemble\n(XGBoost + RF + LGBM,\nweights learned per run)"]
        Backprojector["Iterative Mass Conservation\nBackprojection Filter"]
        PhysicsSolver["2D Advection-Diffusion Solver\n(ERA5 Wind Field Transport)"]
        ConvLSTM_Model["Physics Forecaster (map)\n+ XGBoost/LightGBM, ConvLSTM backup (CPCB stations)"]
        SHAP_Engine["SHAP TreeExplainer &\nEntropy-Scaled Confidence"]
        PolicySimulator["Policy Abatement Engine"]
        SurfaceCalibrator["Boundary Layer Scaling &\nStation Calibration"]
    end

    subgraph DataStorage ["Data Stores & Geospatial Repositories"]
        GeoTIFF_Store["GeoTIFF Raster Store\n(NO₂ Sentinel-5P + CAMS Multipollutant, 111 Days)"]
        StationDB["Ground Station Database\n(CPCB, NAMP, OpenAQ In-Situ)"]
        Meteo_ERA5["ERA5 Reanalysis\n(u/v Winds, Temp, PBL Height)"]
        UserDB["User & Session Store\n(In-Memory / Persistent SQLite / JWT)"]
        ArtifactStore["Generated Artifacts\n(Flight Plans, PDF Reports, Mission Cards)"]
    end

    UI_Home --> API_Downscale
    UI_Home --> API_Pollutants
    UI_Plume --> API_Historical
    UI_Plume --> API_Trends
    UI_Sim --> API_Simulator
    UI_Drone --> API_Drone
    UI_Agent --> API_Agent
    UI_Reports --> API_Reports
    UI_Upload --> API_Historical
    UI_Globe --> API_Globe

    API_Downscale --> Downscaler
    API_Downscale --> Backprojector
    API_Historical --> GeoTIFF_Store
    API_Trends --> PhysicsSolver
    API_Trends --> ConvLSTM_Model
    API_Simulator --> PolicySimulator
    API_Agent --> AgentGraph
    API_Drone --> Agent_Drone
    API_Reports --> Agent_Report

    API_Agent --> IntentParser --> TriggerDetector --> Node_Ens
    Node_Ens --> Agent_Analysis --> Agent_XAI --> Agent_Forecast
    Agent_Forecast --> Agent_Sim --> Agent_Compliance --> Agent_Drone --> Agent_Report --> MC

    Downscaler --> SurfaceCalibrator
    Downscaler --> GeoTIFF_Store
    PhysicsSolver --> Meteo_ERA5
    ConvLSTM_Model --> StationDB
    SHAP_Engine --> Downscaler
    Agent_Compliance --> StationDB
    Agent_Report --> ArtifactStore
```

*For in-depth mathematical formulations and component specifications, see [SYSTEM_ARCHITECTURE.md](SYSTEM_ARCHITECTURE.md) and [ARCHITECTURE.md](ARCHITECTURE.md).*

---

## 4. Repository Structure

```
AirQinsight/
├── README.md                      # Primary project documentation & quick start guide
├── ARCHITECTURE.md                # System architectural blueprint & subsystem portal
├── SYSTEM_ARCHITECTURE.md         # Parts, models, data flow and live feed
├── REQUIREMENTS_FULFILMENT.md     # Requirements traceability matrix (46/54 verified)
├── SAMPLE_DATA_AND_TEST_CASES.md  # Detailed catalog of sample datasets and 1074 tests
│
├── backend/                       # Python FastAPI Backend & ML Engine
│   ├── pyproject.toml             # Python build configuration and dependencies (uv)
│   ├── app/
│   │   ├── main.py                # FastAPI ASGI application entrypoint & middleware
│   │   ├── dependencies.py        # Authentication & RBAC dependency injection
│   │   ├── core/                  # Settings (pydantic-settings), JWT security, DB factory
│   │   ├── api/v1/                # Modular REST route handlers (downscale, trends, agent...)
│   │   └── services/              # Business logic services (geospatial, report, auth...)
│   ├── ml_engine/                 # AI/ML & Scientific Computing Engine
│   │   ├── downscaling.py         # Multi-model spatial downscaler & backprojection
│   │   ├── mobile/                # Checks a drive of the mobile unit and calibrates it beside a CPCB station
│   │   ├── dispersion.py          # 2D Advection-Diffusion physics solver
│   │   ├── forecasting/           # Physics forecaster (map), XGBoost + LightGBM and ConvLSTM (CPCB stations)
│   │   ├── xai/                   # SHAP TreeExplainer, attribution & confidence scaling
│   │   ├── simulator.py           # Counterfactual policy abatement engine
│   │   ├── drone/                 # Autonomous UAV flight path planning
│   │   ├── compliance.py          # CPCB NAAQS regulatory compliance auditor
│   │   └── agent/                 # LangGraph specialist agents
│   ├── data/                      # Georeferenced sample rasters & ground station CSVs
│   │   ├── test_data/             # 111 daily real Sentinel-5P NO2 GeoTIFFs (Nov-Dec 2025; 2026/: 1 Nov-20 Dec 2026)
│   │   ├── sentinel_test_samples/ # 8 weekly Sentinel-5P GeoTIFF samples for CI
│   │   ├── sample_inputs/         # 14-day sample input pipeline batch
│   │   ├── pollutant_samples/     # 555 daily GeoTIFFs (PM2.5, PM10, SO2, O3, CO)
│   │   ├── cpcb_stations.csv      # 550+ CPCB CAAQMS station coordinates across India
│   │   └── cpcb_mumbai.csv        # Mumbai in-situ ground monitoring observations
│   └── tests/                     # Comprehensive test suite (1074 automated pytest tests)
│
├── edge/                          # Mobile air-quality unit: Raspberry Pi logger, wiring and first drive survey
│
└── frontend/                      # Next.js 16 (React 19) Geospatial Web Application
    ├── package.json               # Frontend dependencies & scripts
    ├── next.config.ts             # Next.js build and Turbopack configuration
    ├── app/                       # Next.js App Router pages
    │   ├── page.tsx               # Home geospatial map dashboard
    │   ├── visualization/         # Plume flow, scrubbable timeline & point forecasting
    │   ├── simulator/             # Interactive policy What-If simulation workbench
    │   ├── drone/                 # Drone flight inspection mission control
    │   ├── chatbot/               # AI multi-agent environmental chat with Mission Cards
    │   ├── reports/               # CPCB NAAQS compliance audits & PDF download
    │   ├── globe/                 # Three.js 3D atmospheric globe view
    │   └── upload/                # GeoTIFF raster ingestion & validation
    ├── lib/                       # Geospatial utils, MapLibre helpers, upload context
    └── public/                    # Static assets, Web Workers, GeoJSON boundaries
```

---

## 5. Quick Start & Setup Instructions

### Prerequisites

| Component | Minimum Version | Recommended | Notes |
| :--- | :---: | :---: | :--- |
| **Python** | `3.12` | `3.12` / `3.14` | Required for backend & ML engine |
| **uv** | `0.4.0` | Latest | Extremely fast Python package manager |
| **Node.js** | `20.9` | `22` LTS | Required for Next.js 16 frontend |
| **npm** | `9.0` | Latest | Frontend package management |

---

### One command (macOS, Linux)

```bash
./start.sh
```
It installs what is missing (about 2.5 GB the first time), creates the two settings files for the local demo, and opens the backend on port 8000 and the web app on port 3000. The steps below do the same by hand.

### Zero-Dependency Local Demo Mode

The stored Mumbai data, reports, simulator results, chatbot and the Plume Flow map run **without any cloud account or key**. The Google map on the home, simulator and drone pages needs a Google Maps key. Live station forecasts need a free OpenAQ key, and maps of new places or dates need a Google Earth Engine login. The backend includes a built-in `LOCAL_DEMO_MODE` that auto-authenticates local requests and serves packaged real-world historical satellite datasets.

1. In `backend/.env`, set:
   ```env
   LOCAL_DEMO_MODE=true
   SUPABASE_URL=https://demo.supabase.co
   SUPABASE_KEY=demo-anon-key
   SUPABASE_JWT_SECRET=demo-jwt-secret
   ```
2. In `frontend/.env.local`, set:
   ```env
   NEXT_PUBLIC_GOOGLE_MAPS_API_KEY=your-google-maps-api-key
   ```

---

### Backend Setup (FastAPI)

1. **Navigate to the backend directory:**
   ```bash
   cd backend
   ```

2. **Install all dependencies with `uv`:**
   ```bash
   uv sync
   ```
   *(This creates a dedicated `.venv` and installs PyTorch, XGBoost, LightGBM, Rasterio, LangGraph, and FastAPI: about 1.7 GB, several minutes. The first chat question also downloads a language model: ~90 MB for English, ~470 MB for Hindi and Marathi).*

3. **Configure Environment Variables:**
   ```bash
   cp .env.example .env
   ```
   *(If you have Supabase credentials, fill in `SUPABASE_URL`, `SUPABASE_KEY`, and `SUPABASE_JWT_SECRET`. Otherwise, keep `LOCAL_DEMO_MODE=true` as configured above).*

4. **Launch the FastAPI Server:**
   ```bash
   uv run uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
   ```

5. **Verify Backend Status:**
   - Interactive Swagger API Docs: [http://localhost:8000/docs](http://localhost:8000/docs)
   - ReDoc Documentation: [http://localhost:8000/redoc](http://localhost:8000/redoc)
   - Health Check: [http://localhost:8000/health](http://localhost:8000/health)

---

### Frontend Setup (Next.js)

1. **Open a new terminal and navigate to the frontend directory:**
   ```bash
   cd frontend
   ```

2. **Install Node.js dependencies:**
   ```bash
   npm install
   ```

3. **Configure Frontend Environment Variables:**
   ```bash
   cp .env.example .env.local
   ```

4. **Start the Development Server:**
   ```bash
   npm run dev
   ```

5. **Access the Web Application:**
   Open your browser to [http://localhost:3000](http://localhost:3000).

6. **Build for Production (Optional):**
   ```bash
   npm run build
   npm run start
   ```

---

## 6. Sample Data Catalog

AirQ Insight comes pre-packaged with genuine, verified satellite and atmospheric rasters covering the Mumbai Metropolitan Region for the target monitoring window (**1 Nov 2025 to 31 Dec 2025**):

- **Sentinel-5P NO2 Archive (`backend/data/test_data/`):** 111 daily georeferenced GeoTIFFs (61 in Nov-Dec 2025, 50 in `2026/` for 1 Nov-20 Dec 2026) at $0.035^\circ$ resolution with cloudy pixels preserved as `NaN`.
- **8-Day Fast Sample Subset (`backend/data/sentinel_test_samples/`):** Curated clear and cloudy sample rasters with complete checksum manifest (`manifest.csv`).
- **14-Day Sample Inputs (`backend/data/sample_inputs/mumbai_2025-11-24_to_2025-12-07/`):** Plug-and-play batch for executing ML downscaling and output generation.
- **555-Raster CAMS Multi-Pollutant Catalog (`backend/data/pollutant_samples/`):** the same 111 days across $\text{PM}_{2.5}$, $\text{PM}_{10}$, $\text{SO}_2$, $\text{O}_3$, and $\text{CO}$.
- **Newest Days (`backend/data/latest/`, not in git):** while the backend runs, it looks for the days after the bundled ones and adds their maps for all six pollutants: at most four runs a day, at least three hours apart. It needs `EE_PROJECT`. Days made from fast (near real time) satellite data or forecast weather are marked "Preliminary" and replaced when the final data is out. If Earth Engine cannot be reached, the stored days stay. `LATEST_DATA=off` in `backend/.env` switches it off; `python -m app.services.latest_days` in `backend/` runs it by hand.
- **Ground Sensor Networks (`backend/data/cpcb_stations.csv` & `cpcb_mumbai.csv`):** 550+ CPCB CAAQMS monitoring station coordinates and hourly/daily ground truth readings.

*For full details on projections, pixel spacing, and data formats, see [SAMPLE_DATA_AND_TEST_CASES.md](SAMPLE_DATA_AND_TEST_CASES.md).*

---

## 7. Automated Testing Suite (1074 Tests)

The backend features an automated test suite containing **1074 tests** that run in about two minutes.

### Running All Tests

```bash
cd backend
uv run pytest -v
```

### Running Specific Test Categories

```bash
# Multi-pollutant registry and measurement metadata distinction
uv run pytest tests/test_multi_pollutant_integration.py -v

# 2D Advection-Diffusion physics solver & wind transport
uv run pytest tests/test_forecast_point_solver.py -v

# LangGraph specialist multi-agent coordination & SHAP XAI
uv run pytest tests/test_ensemble_xai_simulator.py -v

# CPCB NAAQS regulatory compliance engine
uv run pytest tests/test_pollutants_v2.py -v

# Downscaling ensemble and iterative backprojection mass conservation
uv run pytest tests/test_downscale.py -v

# Sentinel-5P sample loader and cloud masking
uv run pytest tests/test_sentinel_samples.py -v
```

### Several Copies and Simulated Users

```bash
deploy/demo.sh    # needs Docker and minikube; opens http://localhost:8080
```

It starts a small Kubernetes cluster on your computer: nginx in front, three copies of the backend, one Redis for the chats, and the web app.
Any copy can answer any question, because chats are in Redis (`REDIS_URL`), not in one copy's memory. It is a demo, not public hosting: there is no sign-in.

```bash
deploy/users.sh    # 30 simulated users (k6) and 2 real browsers; the first run downloads the k6 image, about 360 MB
```

Scripts act as an officer, a researcher, a city planner, a resident and a journalist. They open 9 pages, send the requests those pages send, and check
every answer; the browsers also render the pages and ask the chat a question. They test the software, not its use for people.

Measured on one Mac, 2 January 2027, second run of each, 894 requests, none wrong:

| | 1 copy | 3 copies |
|---|---|---|
| backend answers per second | 20.5 | 30.5 |
| typical answer | 0.25 s | 0.02 s |
| slowest answer | 4.3 s | 2.6 s |

The first run after a start is slower: 15.7 answers per second with 3 copies, the slowest 7 s. All users ask about the same day, which is then
in memory: the first what-if on a day nobody has opened yet takes longer, up to 14 s when 30 users open ten such days at once. On the version before the last speed-up, with one of
three copies shut down during a run, and in another run stopped by force, no request failed; the slowest answers took 18 and 16 s.

---

## 8. API Reference

| HTTP Method | Route | Access | Description |
| :--- | :--- | :---: | :--- |
| `GET` | `/health` | Public | System health check and service version |
| `GET` | `/api/v1/pollutants/` | Public | Catalog of supported pollutants, units, and NAAQS limits |
| `GET` | `/api/v1/downscale/dates` | Public | List available observation dates for a given pollutant |
| `GET` | `/api/v1/historical/{dataset_id}/{pollutant}/{date}/geotiff` | Public | Stream or download the stored GeoTIFF raster |
| `GET` | `/api/v1/evidence/accuracy` | Public | How the map compares with CPCB stations |
| `GET` | `/api/v1/evidence/csv` | Public | Every station day: CPCB value, map value, error, sources |
| `GET` | `/api/v1/evidence/geotiff?date=` | Public | Ground-level NO₂ map with its typical error |
| `GET` | `/api/v1/evidence/drive?date=` | Public | Road sections measured by our mobile unit, uncalibrated until it has passed beside a CPCB station |
| `POST`, `DELETE` | `/api/v1/evidence/street` | Admin | Street NO₂ readings (CSV) of a day with a map; they replace the estimate at their spot |
| `GET` | `/api/v1/trends/predict` | Authenticated | Physics forecast at a place, up to 24 hours |
| `POST` | `/api/v1/simulator/run` | Authenticated | Counterfactual policy simulation (traffic, industry, construction) |
| `GET` | `/api/v1/drone/target` | Authenticated | Place without a CPCB station that a drone could check |
| `POST` | `/api/v1/agent/chat` | Authenticated | LangGraph multi-agent conversational environmental assistant |
| `POST` | `/api/v1/reports/generate` | Authenticated | Generate the PDF report; `audience`: `general`, `researcher` (a paper, English) or `officer` (a note for the file) |
| `GET` | `/api/v1/globe/no2` | Public | 3D atmospheric globe planetary data layer |

---

## 9. Regulatory & Scientific Grounding

AirQ Insight adheres to the **Central Pollution Control Board (CPCB) National Ambient Air Quality Standards (NAAQS)** notification:

| Pollutant | Measurement Basis | Averaging Period | Industrial / Residential Limit | Ecologically Sensitive Limit |
| :--- | :---: | :---: | :---: | :---: |
| **$\text{PM}_{2.5}$** | Surface Mass Concentration | 24 Hours | $60\,\mu\text{g/m}^3$ | $60\,\mu\text{g/m}^3$ |
| **$\text{PM}_{10}$** | Surface Mass Concentration | 24 Hours | $100\,\mu\text{g/m}^3$ | $100\,\mu\text{g/m}^3$ |
| **$\text{NO}_2$** | Surface Mass Concentration | 24 Hours | $80\,\mu\text{g/m}^3$ | $80\,\mu\text{g/m}^3$ |
| **$\text{SO}_2$** | Surface Mass Concentration | 24 Hours | $80\,\mu\text{g/m}^3$ | $80\,\mu\text{g/m}^3$ |
| **$\text{O}_3$** | Surface Mass Concentration | 8 Hours | $100\,\mu\text{g/m}^3$ | $100\,\mu\text{g/m}^3$ |
| **$\text{CO}$** | Surface Mass Concentration | 8 Hours | $2.0\,\text{mg/m}^3$ | $2.0\,\text{mg/m}^3$ |

### Physical Principles Enforced:
1. **Mass Conservation:** Iterative backprojection makes the average of the fine cells equal the satellite cell they came from.
2. **Column vs. Surface Distinction:** Satellite tropospheric vertical column densities ($\mu\text{mol/m}^2$) are never conflated with surface breathing mass concentrations ($\mu\text{g/m}^3$).
3. **Attribution Abstention:** Where quantitative chemical precursor inventories are missing (such as secondary photochemical ozone), the platform explicitly abstains from attributing legal liability to individual local polluters.

---

## 10. Companion Documentation

- 📐 **[SYSTEM_ARCHITECTURE.md](SYSTEM_ARCHITECTURE.md):** Parts, models, data flow, live feed and security.
- 🗺️ **[ARCHITECTURE.md](ARCHITECTURE.md):** Architectural summary blueprint and navigation portal.
- 📊 **[SAMPLE_DATA_AND_TEST_CASES.md](SAMPLE_DATA_AND_TEST_CASES.md):** Detailed guide to all sample data rasters, ground station datasets, and the 1074 automated test cases.
- ✅ **[REQUIREMENTS_FULFILMENT.md](REQUIREMENTS_FULFILMENT.md):** Comprehensive requirements audit (46 fulfilled, 8 partially fulfilled).

---

## 📄 License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
