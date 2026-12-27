# ODySEA — Ocean Dynamics and Sea-Ice Analytics

A research prototype for Antarctic maritime navigation decision support. ODySEA combines sea-ice forecasting, physics-based iceberg drift estimation and risk-aware route comparison with an interactive polar map.

Developed by Team Alchemy for Smart India Hackathon 2026 (PS 26059, NCPOR / MoES).

## Features

- XGBoost residual model for sea-ice forecasting.
- Iceberg trajectory estimation with environmental forcing.
- Risk-aware route alternatives, including safest, fastest and lowest-fuel options.
- Historical voyage replay: Cape Town → Bharati → Maitri seaward approach → Cape Town. Some date windows are explicitly approximate.
- Live environmental data ingestion and saved-snapshot fallback, with provenance metadata.
- React/Leaflet dashboard backed by FastAPI.

## Architecture

```mermaid
flowchart LR
  A[Satellite and ocean data] --> B[Ingestion and preprocessing]
  B --> C[Environmental grids and snapshots]
  C --> D[Forecast and drift models]
  C --> E[Risk-aware routing]
  D --> E
  D --> F[FastAPI]
  E --> F
  F --> G[React / Leaflet dashboard]
```

| Component | Location |
| --- | --- |
| FastAPI endpoints and replay | `src/api/` |
| Environmental ingestion | `src/ingestion/` |
| Drift model | `src/models/` |
| Routing, fuel and geospatial utilities | `odysea_core/` |
| Saved models and snapshot | `models_saved/` |
| Dashboard | `frontend/` |
| Exploratory notebook | `notebooks/` |

## Quick start (local development)

From the repository root, create a Python environment. Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

On Linux/macOS use `.venv/bin/python` instead. In a separate terminal:

```sh
cd frontend
npm ci
npm run dev
```

Open the Vite URL displayed in the terminal. API documentation: http://127.0.0.1:8000/docs. The frontend currently targets the local API at port 8000.

The listed dependencies have not been pinned or verified in a fresh environment. GRIB support additionally requires a working ecCodes library. The original local backend import succeeded with existing datasets; a clean-clone test has not been completed.

## Data and reproducibility

The repository includes trained XGBoost JSON models and a saved environmental snapshot. The saved provenance reports sea ice and ocean data dated 2026-09-10 and weather data dated 2026-09-16; these are **not current** observations.

Data pipelines use sources including NSIDC, University of Bremen AMSR2, Copernicus Marine, ECMWF/ERA5 and the US National Ice Center. Raw data and historical caches are excluded for size. Historical replay requires the processed NetCDF caches listed in `src/api/voyage_config.py` under `data/processed/`, and relevant weather/iceberg inputs. Missing inputs may disable features or trigger fallback behavior.

To refresh live inputs, consult `src/ingestion/refresh_live.py`; it supports ice, icebergs, wind, sst, icemodel and currents. Some providers require an account; configure credentials locally. Rasterio and a functioning ecCodes installation may be needed for the ingestion workflow. Do not commit credentials or redistribute provider data without checking applicable terms.

## Validation and limitations

- The historical voyage is a reconstruction, not a complete observed ship track. Validation utilities compare available position fixes and voyage milestones; they require external validation data.
- Routing and fuel estimates use prototype assumptions. No independently verified operational accuracy or safety guarantee is claimed.
- The frontend login is a local browser-storage demonstration, not production authentication. The API is intended for local research use.
- This is a research prototype, not a certified maritime navigation system. Do not use its recommendations for real-world navigation decisions.

## Credits

Team Alchemy — Abhinav Gunda, Apoorva Lakkakula and Yamini Koritala.
