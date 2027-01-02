# Hybrid NO₂ Forecasting Engine

Moves a day's NO₂ map with the wind (advection, diffusion, loss), and forecasts NO₂ and PM2.5 at CPCB stations from their readings (sections 1.8 on).


---

## 1. Mathematical Formulation

### 1.1 The Atmospheric Transport Equation
The physical evolution of nitrogen dioxide concentration $C(x, y, t)$ within the planetary boundary layer is governed by the 2D advection-diffusion-reaction partial differential equation (PDE):

$$\frac{\partial C}{\partial t} + u \frac{\partial C}{\partial x} + v \frac{\partial C}{\partial y} = K_h \nabla^2 C - \frac{C}{\tau} + S(x, y)$$

Where:
* $(u, v)$ is the horizontal wind velocity vector ($\text{m/s}$).
* $K_h$ is the horizontal eddy diffusivity ($\approx 50\,\text{m}^2/\text{s}$).
* $\tau$ is the effective photochemical lifetime of $\text{NO}_2$ via $\text{OH}$ radical oxidation ($\approx 4.0\,\text{hours}$).
* $S(x, y)$ represents localized emission sources ($\mu\text{g}/(\text{m}^3 \cdot \text{s})$).

---

### 1.2 Semi-Lagrangian Midpoint Advection
To ensure unconditional numerical stability without violating Courant-Friedrichs-Lewy (CFL) limits during high wind speeds, advection is computed via a backward trajectory Semi-Lagrangian scheme:

$$\vec{x}_{\text{dep}} = \vec{x} - \Delta t \cdot \vec{v}\left(\vec{x} - \frac{\Delta t}{2} \vec{v}(\vec{x})\right)$$

$$C_{\text{adv}}(\vec{x}, t + \Delta t) = \mathcal{I}\big(C(\cdot, t),\, \vec{x}_{\text{dep}}\big)$$

Where $\mathcal{I}(\cdot)$ denotes bilinear interpolation on the spatial grid.

---

### 1.3 Dynamic Hourly Wind Continuous Temporal Interpolation
ERA5 meteorological forecasts arrive at 1-hour intervals. For sub-hourly internal timesteps ($\Delta t = 300\,\text{s}$), the wind field is continuously interpolated:

$$\vec{v}(t) = (1 - \alpha) \vec{v}_{k} + \alpha \vec{v}_{k+1}, \quad \text{where } \alpha = \frac{t - t_k}{t_{k+1} - t_k}$$

---

### 1.4 Terrain-Aware Transport Deflection & Drag
Local topography (DEM and surface slope) alters boundary-layer wind trajectories through friction drag and ridge deflection:

$$\vec{v}_{\text{drag}} = \vec{v} \cdot \max\big(0.2,\, 1 - 0.4 \sin(\theta_{\text{slope}})\big)$$

$$\vec{v}_{\text{eff}} = (1 - \gamma) \vec{v}_{\text{drag}} + \gamma (\vec{v}_{\text{drag}} \cdot \hat{t}_{\text{ridge}}) \hat{t}_{\text{ridge}}$$

Where $\hat{t}_{\text{ridge}}$ is the contour tangent orthogonal to $\nabla(\text{DEM})$, and $\gamma \in [0, 0.3]$ is the deflection strength.

---

### 1.5 Categorized Persistent Source Modeling
Point and corridor emissions continue releasing pollutants over multi-hour forecasts:

$$S(x, y) = C_0(x, y) \cdot \Big(1 - e^{-\Delta t / \tau}\Big) \cdot \Big(0.8 + 0.4 \cdot \Psi_{\text{hotspot}}(x, y)\Big)$$

Where $\Psi_{\text{hotspot}}$ weights power plants, industrial zones, and traffic density.

---

### 1.6 Mass Conservation Enforcement
Numerical diffusion and interpolation can cause non-physical mass loss or drift. At each export interval, the mass is corrected:

$$M_0 = \iint_{\Omega} C_0(x, y) \, dx \, dy, \quad C_{\text{corrected}}(x, y) = C(x, y) \cdot \frac{M_0}{\iint_{\Omega} C(x, y) \, dx \, dy}$$

---

### 1.7 Why there is no neural network on the map
A ConvLSTM correction on top of the physics was tested on 2026-12-30 with hourly CPCB readings from 35 Mumbai stations, a quarter of them hidden at a time (starts from 07:00 to 19:00, 78 days of October to December 2026). RMSE in ug/m3, lower is better:

| Forecast | +60 min | +120 min |
|---|---|---|
| Physics only | **17.4** | **17.8** |
| Physics + saved ConvLSTM | 17.6 | 18.0 |
| Physics + ConvLSTM retrained on real history | 19.0 | 19.2 |

It was removed on 2027-01-02; the code is in the git history.

### 1.8 ConvLSTM at CPCB stations (backup for NO2, used only when 1.9 fails)
`station_convlstm.py` starts from live hourly CPCB readings instead of the satellite map, and forecasts 1, 2, 3 and 6 hours after the latest reading at the stations themselves. Trained on Feb 2025 - Sep 2026; every row below is scored on the same hours of Oct - Dec 2026, which it never saw. RMSE in ug/m3, lower is better.

| Forecast | Mumbai +1 h | +2 h | +3 h | +6 h | Delhi +1 h | +2 h | +3 h | +6 h |
|---|---|---|---|---|---|---|---|---|
| Physics from station readings | 16.1 | 16.7 | 17.7 | 19.2 | 23.8 | 25.7 | 27.4 | 30.8 |
| No change from the last reading | 8.2 | 11.6 | 14.3 | 18.9 | 11.4 | 18.0 | 21.8 | 28.6 |
| **ConvLSTM** | **8.4** | **10.2** | **11.1** | **12.4** | **11.1** | **14.5** | **15.9** | **18.1** |
| XGBoost on the same readings (first test of 1.9) | 7.5 | 9.3 | 10.3 | 11.7 | 9.9 | 13.7 | 15.1 | 17.3 |

Limits: only at working stations in Mumbai and Delhi, NO2 only; readings arrive 2-3 hours late, so +3 h and +6 h are the useful horizons.

### 1.9 XGBoost + LightGBM at CPCB stations (in use: `GET /api/v1/trends/station`, Plume Flow and the chat)
`station_trees.py` forecasts NO2 and PM2.5 1 to 24 hours after the latest reading. For NO2 the first three hours also use the 15-minute readings. Trained until 25 September 2026, scored on October to December 2026, without stuck sensors (80% of the readings of two days within 1.5 ug/m3). "Usual level" is the mean of the same hour over the last seven days. RMSE at one station in ug/m3:

| Forecast | +1 h | +3 h | +6 h | +12 h | +24 h |
|---|---|---|---|---|---|
| Mumbai NO2, usual level | 13.9 | 13.9 | 14.5 | 14.8 | 14.5 |
| **Mumbai NO2** | **4.6** | **10.3** | **12.6** | **13.4** | **13.3** |
| Delhi NO2, usual level | 20.8 | 20.8 | 21.0 | 21.2 | 20.8 |
| **Delhi NO2** | **5.7** | **13.6** | **16.7** | **18.3** | **18.8** |
| Mumbai PM2.5, usual level | 28.5 | 28.2 | 27.7 | 27.4 | 27.5 |
| **Mumbai PM2.5** | **15.7** | **21.1** | **23.4** | **24.1** | **24.9** |
| Delhi PM2.5, usual level | 67.4 | 66.1 | 66.0 | 67.1 | 66.6 |
| Delhi PM2.5 without weather | 21.2 | 38.5 | 48.9 | 57.6 | 59.0 |
| **Delhi PM2.5** (weather from 6 h on) | **21.2** | **38.5** | **47.8** | **54.3** | **56.0** |

The weather (`weather.py`, Open-Meteo, DWD ICON) comes only from runs published a day or more before the target hour; without it the forecast uses the readings alone. It did not pass for Mumbai or for NO2. Chronos-2 was tested too: alone it passed nowhere, averaged with the trees only for Delhi NO2 (1-5%), so it is not used.

Hours are counted from the latest reading, which arrives about two hours late; part of the +1 h result is an hour that had already begun. `score-live` scores the forecasts the app really made, by hours from then.

---

## 2. Configuration Reference

All settings can be configured via environment variables or `ForecastConfig`:

| Environment Variable | Default | Description |
| :--- | :--- | :--- |
| `FORECAST_INTERVAL` | `30` | Output cadence in minutes ($+30, +60, +90, +120$) |
| `INTERNAL_TIMESTEP` | `300` | Solver internal simulation timestep ($\Delta t$ in seconds) |
| `ENABLE_DYNAMIC_WIND` | `true` | Enable continuous hourly wind interpolation |
| `ENABLE_TERRAIN_EFFECT` | `true` | Enable DEM and slope flow deflection |
| `ENABLE_SOURCE_PERSISTENCE` | `true` | Model continuous industrial and traffic emissions |
| `PHOTOCHEMICAL_LIFETIME_HOURS` | `4.0` | NO₂ chemical lifetime $\tau$ (hours) |
| `DIFFUSION_COEFFICIENT` | `50.0` | Eddy diffusivity $K_h$ ($\text{m}^2/\text{s}$) |

---

## 3. Verification and Automated Testing

Run the test suite with:

```bash
uv run pytest ml_engine/forecasting/tests/test_forecasting.py -v
```
