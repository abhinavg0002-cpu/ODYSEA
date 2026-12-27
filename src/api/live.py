"""ODySEA LIVE mode. Separate from replay: nothing here changes /voyage/plan-all or /voyage/replan.

Install: save as  src/api/live.py  and add these 2 lines at the very bottom of src/api/main.py:
    from src.api.live import install as install_live
    install_live(app)

Endpoints
  GET  /live/status   what live data is on disk, its date and age
  POST /live/plan     {"leg_id":"leg1", "ship_lat":null, "ship_lon":null}
                      Plans a leg with: latest satellite ice -> XGBoost next-day ice forecast,
                      latest iceberg positions + 1-day wind drift, ECMWF gale zones.

Data (written by src/ingestion/refresh_live.py)
  data/live/ice_latest.tif + ice_latest.json   Univ. of Bremen AMSR2 6.25 km sea-ice concentration
  data/raw/iceberg_tracks/*.csv                US National Ice Center (newest file by date in its name)
  data/raw/weather_live/*.grib2                ECMWF open-data 10 m wind
  data/live/sst_latest.nc (optional)           Copernicus ocean temperature; else models_saved/live_sst.npy
"""
import glob
import json
import os
import re
import sys
import time

import numpy as np
from fastapi import HTTPException
from pydantic import BaseModel

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
LIVE_DIR = os.path.join(ROOT, "data", "live")
GALE_MS = 17.2
STORM_CELL_DEG = 2.0       # gale points are merged into 2 x 2 degree storm cells
STORM_RADIUS_NM = 75.0     # prototype buffer around a gale cell, not a regulatory value
MAX_STORMS = 250


class LiveRequest(BaseModel):
    leg_id: str
    ship_lat: float | None = None
    ship_lon: float | None = None
    ice_source: str = "xgboost"  # xgboost | model (Copernicus model forecast of tomorrow's ice)


# ---------------------------------------------------------------- data readers
def _read_json(path):
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:
        return None


def _age_days(date_str):
    try:
        return int((np.datetime64("today") - np.datetime64(str(date_str)[:10])).astype(int))
    except Exception:
        return None


def ice_meta():
    meta = _read_json(os.path.join(LIVE_DIR, "ice_latest.json"))
    if meta is None or not os.path.exists(os.path.join(LIVE_DIR, "ice_latest.tif")):
        return None
    meta["age_days"] = _age_days(meta.get("date"))
    return meta


def sample_ice(lat2d, lon2d):
    """Latest Bremen AMSR2 GeoTIFF sampled (nearest pixel) at the routing grid. Returns fraction 0-1, NaN = no data."""
    import rasterio
    from pyproj import Transformer

    with rasterio.open(os.path.join(LIVE_DIR, "ice_latest.tif")) as ds:
        crs = ds.crs or "EPSG:3412"  # NSIDC south polar stereographic, what Bremen uses
        band = ds.read(1).astype(float)
        x, y = Transformer.from_crs("EPSG:4326", crs, always_xy=True).transform(lon2d.ravel(), lat2d.ravel())
        rows, cols = rasterio.transform.rowcol(ds.transform, x, y)
    rows, cols = np.asarray(rows), np.asarray(cols)
    inside = (rows >= 0) & (rows < band.shape[0]) & (cols >= 0) & (cols < band.shape[1])
    vals = np.full(rows.shape, np.nan)
    vals[inside] = band[rows[inside], cols[inside]]
    raw_max = float(np.nanmax(vals)) if np.isfinite(vals).any() else None
    vals[(vals < 0) | (vals > 100)] = np.nan  # fill / land / pole-hole codes are above 100
    return (vals / 100.0).reshape(lat2d.shape), raw_max


def _land(lat2d, lon2d):
    from global_land_mask import globe
    return globe.is_land(lat2d, ((lon2d + 180.0) % 360.0) - 180.0)


def _interp(lat1d, lon1d, field, lat2d, lon2d):
    from scipy.interpolate import RegularGridInterpolator
    lat1d, lon1d = np.asarray(lat1d, float), np.asarray(lon1d, float)
    lon1d = np.where(lon1d > 180, lon1d - 360, lon1d)
    oi, oj = np.argsort(lat1d), np.argsort(lon1d)
    f = RegularGridInterpolator((lat1d[oi], lon1d[oj]), np.asarray(field, float)[np.ix_(oi, oj)],
                                bounds_error=False, fill_value=np.nan)
    wl = ((lon2d + 180.0) % 360.0) - 180.0
    return f(np.stack([lat2d.ravel(), wl.ravel()], axis=1)).reshape(lat2d.shape)


def load_wind():
    """Newest ECMWF GRIB -> dict(lat, lon, u, v, source, valid_time, age_days) or None."""
    files = [f for f in sorted(glob.glob(os.path.join(ROOT, "data", "raw", "weather_live", "*.grib*")))
             if not f.endswith(".idx")]
    if not files:
        return None
    import xarray as xr
    ds = xr.open_dataset(files[-1], engine="cfgrib",
                         backend_kwargs={"filter_by_keys": {"typeOfLevel": "heightAboveGround"}, "indexpath": ""})
    u, v = ds["u10"].values, ds["v10"].values
    while u.ndim > 2:  # first (analysis) step
        u, v = u[0], v[0]
    valid = None
    try:
        valid = str(np.datetime64(np.atleast_1d(ds["valid_time"].values)[0], "m"))
    except Exception:
        pass
    return {"lat": ds["latitude"].values, "lon": ds["longitude"].values, "u": u, "v": v,
            "source": os.path.basename(files[-1]), "valid_time": valid, "age_days": _age_days(valid)}


def load_sst(m):
    """Prefer data/live/sst_latest.nc, else the saved snapshot. Returns (lat1d, lon1d, field, label)."""
    p = os.path.join(LIVE_DIR, "sst_latest.nc")
    if os.path.exists(p):
        import xarray as xr
        ds = xr.open_dataset(p)
        v = ds["thetao"]
        for d in ("time", "depth"):
            if d in v.dims:
                v = v.isel({d: -1 if d == "time" else 0})
        return ds["latitude"].values, ds["longitude"].values, v.values, f"Copernicus thetao, {str(ds['time'].values[-1])[:10]}"
    prov = getattr(m, "live_provenance", {})
    return m.lat_1d, m.lon_1d, m.live_sst, f"saved snapshot ({json.dumps(prov)[:120]})"


def model_ice_next_day(lat2d, lon2d):
    """Copernicus model siconc for ~tomorrow on the routing grid (fraction 0-1), or (None, reason)."""
    p = os.path.join(LIVE_DIR, "ice_forecast.nc")
    if not os.path.exists(p):
        return None, "data/live/ice_forecast.nc missing (run refresh_live.py icemodel)", None
    import xarray as xr
    ds = xr.open_dataset(p)
    tn = "time" if "time" in ds.coords else "valid_time"
    want = np.datetime64("now") + np.timedelta64(1, "D")
    t = ds[tn].values
    i = int(np.argmin(np.abs((t - want).astype("timedelta64[h]").astype(float))))
    f = ds["siconc"].isel({tn: i}).values.astype(float)
    if np.nanmax(f) > 1.5:  # percent -> fraction
        f = f / 100.0
    la = ds["latitude"].values if "latitude" in ds.coords else ds["lat"].values
    lo = ds["longitude"].values if "longitude" in ds.coords else ds["lon"].values
    return np.clip(_interp(la, lo, f, lat2d, lon2d), 0.0, 1.0), None, str(t[i])[:16]


def newest_icebergs(app):
    fn = next((r.endpoint for r in app.routes if getattr(r, "path", "") == "/hazards/icebergs"), None)
    return fn(date="") if fn else {"icebergs": []}


# ------------------------------------------------------------------- hazards
def storms_from_wind(w, lat_min=-70.0, lat_max=-45.0):
    """Gale points (>=17.2 m/s) -> 2 degree storm cells carrying the cell's peak wind."""
    lat, lon = w["lat"], np.where(w["lon"] > 180, w["lon"] - 360, w["lon"])
    sp = np.hypot(w["u"], w["v"])
    LA, LO = np.meshgrid(lat, lon, indexing="ij")
    ok = np.isfinite(sp) & (sp >= GALE_MS) & (LA >= lat_min) & (LA <= lat_max)
    cells = {}
    for la, lo, s in zip(LA[ok], LO[ok], sp[ok]):
        k = (int(np.floor(la / STORM_CELL_DEG)), int(np.floor(lo / STORM_CELL_DEG)))
        if k not in cells or s > cells[k][2]:
            cells[k] = (la, lo, float(s))
    out = [{"lat": float(la), "lon": float(lo), "radius_nm": STORM_RADIUS_NM, "wind_ms": round(s, 1)}
           for la, lo, s in cells.values()]
    out.sort(key=lambda s: -s["wind_ms"])
    return out[:MAX_STORMS], int(ok.sum())


def drift_bergs(m, bergs, w, days=1.0):
    """Move each iceberg by wind drift only (ocean current term is 0: no current data in this build)."""
    if w is None:
        return []
    out = []
    for b in bergs:
        pt = np.array([[b["lat"], b["lon"]]])
        u = float(_interp(w["lat"], w["lon"], w["u"], pt[:, :1], pt[:, 1:])[0, 0])
        v = float(_interp(w["lat"], w["lon"], w["v"], pt[:, :1], pt[:, 1:])[0, 0])
        if not (np.isfinite(u) and np.isfinite(v)):
            continue
        du, dv = m.compute_drift_velocity(0.0, 0.0, u, v)
        dlat = dv * 86400 * days / 111000.0
        dlon = du * 86400 * days / (111000.0 * max(np.cos(np.radians(b["lat"])), 0.05))
        out.append({"id": b.get("id"), "lat": b["lat"] + dlat, "lon": b["lon"] + dlon,
                    "moved_km": round(float(np.hypot(du, dv)) * 86.4 * days, 1)})
    return out


# ------------------------------------------------------------------ forecast
def forecast_ice(m, ice_now, lat2d, lon2d, w):
    """Next-day ice = today's ice + XGBoost predicted change, per cell. Cells missing a feature keep today's ice."""
    notes = {"applied": False}
    try:
        la, lo, sst, sst_label = load_sst(m)
        sst_g = _interp(la, lo, sst, lat2d, lon2d)
    except Exception as e:
        notes["reason"] = f"no ocean temperature: {e}"
        return ice_now.copy(), notes
    if w is None:
        notes["reason"] = "no wind file"
        return ice_now.copy(), notes
    u = _interp(w["lat"], w["lon"], w["u"], lat2d, lon2d)
    v = _interp(w["lat"], w["lon"], w["v"], lat2d, lon2d)
    X = np.stack([ice_now.ravel(), sst_g.ravel(), u.ravel(), v.ravel()], axis=1)  # same 4 features as training
    ok = ~np.isnan(X).any(axis=1)
    delta = np.zeros(len(X))
    if ok.any():
        delta[ok] = m.seaice_model.predict(X[ok])
    delta = delta.reshape(ice_now.shape)
    fc = np.where(np.isfinite(ice_now), np.clip(ice_now + delta, 0.0, 1.0), np.nan)
    sea = np.isfinite(ice_now)
    notes.update({
        "applied": True,
        "cells_with_all_inputs_pct": round(100.0 * float(ok.sum()) / max(1, int(sea.sum())), 1),
        "mean_abs_change": round(float(np.nanmean(np.abs(fc - ice_now))), 4),
        "max_abs_change": round(float(np.nanmax(np.abs(fc - ice_now))), 3),
        "sst_source": sst_label,
        "caveat": ("XGBoost was trained on July 2023 Copernicus ice only (MAE 0.0263 vs 0.0274 persistence). "
                   "Here it is applied to AMSR2 ice in a different season, so treat the change as experimental."),
    })
    return fc, notes


# ---------------------------------------------------------------------- install
def install(app):
    m = sys.modules[__name__.rsplit(".", 1)[0] + ".main"]
    from src.api import replan as rp

    @app.get("/live/status")
    def status():
        ice, w = ice_meta(), None
        try:
            w = load_wind()
        except Exception as e:
            w = {"error": str(e)}
        b = newest_icebergs(app)
        mods = {}
        for mod in ("rasterio", "pyproj", "global_land_mask", "cfgrib"):
            try:
                __import__(mod)
                mods[mod] = True
            except Exception:
                mods[mod] = False
        return {
            "ice": ice,
            "wind": None if w is None else {k: w.get(k) for k in ("source", "valid_time", "age_days", "error")},
            "icebergs": {"file": b.get("source"), "file_date": b.get("file_date"), "count": len(b.get("icebergs", [])),
                         "age_days": _age_days(b.get("file_date"))},
            "ice_model": (lambda p: None if not os.path.exists(p) else {"file": "data/live/ice_forecast.nc"})(os.path.join(LIVE_DIR, "ice_forecast.nc")),
            "ocean_temperature": "data/live/sst_latest.nc" if os.path.exists(os.path.join(LIVE_DIR, "sst_latest.nc"))
            else "models_saved/live_sst.npy (saved snapshot)",
            "packages": mods,
            "ready": bool(ice) and all(mods.values()),
            "how_to_refresh": "python src\\ingestion\\refresh_live.py",
        }

    @app.post("/live/plan")
    def plan(req: LiveRequest):
        t0 = time.time()
        leg = next((l for l in m.LEGS if l["id"] == req.leg_id), None)
        if not leg:
            raise HTTPException(404, "Unknown leg id")
        meta = ice_meta()
        if not meta:
            raise HTTPException(409, "No live ice file yet. Run: python src\\ingestion\\refresh_live.py")
        cache = m.load_leg_cache(leg["cache_file"])
        if cache is None:
            raise HTTPException(404, "No cached grid for this leg (needed only for the grid geometry)")
        lat2d, lon2d = cache["lat"].values[::2, ::2], cache["lon"].values[::2, ::2]
        warnings = []

        # 1. satellite ice now
        try:
            ice_now, raw_max = sample_ice(lat2d, lon2d)
        except ImportError as e:
            raise HTTPException(500, f"Missing package: {e}. Run: pip install rasterio pyproj")
        ice_now = np.where(_land(lat2d, lon2d), np.nan, ice_now)
        sea = ~_land(lat2d, lon2d) & (lat2d <= -58.0)
        cover = float(np.isfinite(ice_now[sea]).mean()) if sea.any() else 0.0
        if cover < 0.6:
            warnings.append(f"Only {cover:.0%} of sea cells have live ice data. Check the GeoTIFF with refresh_live.py output.")
        if (meta.get("age_days") or 0) > 3:
            warnings.append(f"Live ice is {meta['age_days']} days old.")

        # 2. wind, forecast, icebergs, storms
        try:
            w = load_wind()
        except Exception as e:
            w = None
            warnings.append(f"Wind file could not be read: {e}")
        if w is None:
            warnings.append("No ECMWF wind file: no gale zones, no iceberg drift, no ice forecast.")
        ice_fc, fc_notes = forecast_ice(m, ice_now, lat2d, lon2d, w)
        mdl, why, mdl_time = model_ice_next_day(lat2d, lon2d)
        if mdl is not None:
            mdl = np.where(np.isfinite(ice_now), np.where(np.isfinite(mdl), mdl, ice_now), np.nan)
            fc_notes["model_check"] = {"valid_time": mdl_time, "mean_abs_diff_vs_today": round(float(np.nanmean(np.abs(mdl - ice_now))), 4),
                                       "mean_abs_diff_vs_xgboost": round(float(np.nanmean(np.abs(mdl - ice_fc))), 4)}
            if req.ice_source == "model":
                ice_fc = mdl
                fc_notes.update({"applied": True, "mean_abs_change": round(float(np.nanmean(np.abs(mdl - ice_now))), 4), "source": "Copernicus model forecast (GLOBAL_ANALYSISFORECAST_PHY_001_024)",
                                 "caveat": "Model output, not a satellite measurement. Compare with the satellite ice shown."})
        elif req.ice_source == "model":
            warnings.append(f"Copernicus model ice not used: {why}. Using XGBoost.")
        if not fc_notes["applied"]:
            warnings.append(f"Ice forecast not applied: {fc_notes.get('reason')}. Routing uses today's satellite ice.")

        b = newest_icebergs(app)
        bergs_now = [{"id": x["id"], "lat": x["lat"], "lon": x["lon"]} for x in b.get("icebergs", [])]
        if not bergs_now:
            warnings.append("No iceberg file found.")
        elif (_age_days(b.get("file_date")) or 0) > 10:
            warnings.append(f"Newest iceberg file is from {b.get('file_date')}.")
        bergs_pred = drift_bergs(m, bergs_now, w)
        storms, gale_points = storms_from_wind(w) if w else ([], 0)

        # 3. route
        ship = {"lat": req.ship_lat, "lon": req.ship_lon}
        start = m.resolve_route_point(leg["start"])
        ship = {"lat": start["lat"] if req.ship_lat is None else req.ship_lat,
                "lon": start["lon"] if req.ship_lon is None else req.ship_lon}
        end = m.resolve_route_point(leg["end"])
        split = m.split_route_at_ice_boundary(ship["lat"], ship["lon"], end["lat"], end["lon"])
        try:
            fn = next((r.endpoint for r in app.routes if getattr(r, "path", "") == "/voyage/plan-all"), None)
            tgt = fn().get(req.leg_id, {})["route_point_context"]["end"]["routing_target"] if fn else None
        except Exception:
            tgt = None
        if tgt and split["ice_end"] is not None and split["mode"] in ("ice_only", "open_to_ice"):
            split["ice_end"] = {"lat": tgt["lat"], "lon": tgt["lon"]}

        hazards_b = bergs_now + [{"lat": p["lat"], "lon": p["lon"]} for p in bergs_pred]
        try:
            a = rp.replan_core(m, ice_now, lat2d, lon2d, split, ship, [], [])
            c = rp.replan_core(m, ice_fc, lat2d, lon2d, split, ship, hazards_b, storms)
        except ValueError as exc:
            raise HTTPException(422, f"No feasible corridor on live ice: {exc}")

        # Core engine (v0.3 router): ice ensemble + berg drift + wind + currents inside the routing.
        core_info = None
        if os.environ.get("ODYSEA_LIVE_ENGINE", "core") != "ours" and split["ice_start"] is not None and split["ice_end"] is not None:
            try:
                from src.api import live_core
                members = [f for f in (ice_now, ice_fc, mdl) if f is not None]
                cr = live_core.core_route(m, rp, split, members, lat2d, lon2d, w, hazards_b, _interp)
                wps, met = rp._finish(m, split, cr["ice_route"])
                c["replanned"] = {"waypoints": wps, "metrics": met, "exposure": rp.exposure(m, wps, hazards_b, storms)}
                core_info = cr["info"]
                c["notes"] = list(c["notes"]) + [f"Live route computed by the core engine ({core_info['label']}): ice ensemble of {core_info['members']}, "
                                                  f"{core_info['icebergs_drifted']} icebergs drifted, wind and currents inside the route cost."]
            except Exception as exc:  # fall back to the older engine, and say so
                warnings.append(f"Core engine not used ({type(exc).__name__}: {exc}). Showing the older live router.")

        # 4. map layer: forecast ice cells >= 15 %
        r, cc = np.where(np.isfinite(ice_fc) & (ice_fc >= 0.15))
        cells = {"lat": [round(float(lat2d[i, j]), 3) for i, j in zip(r, cc)],
                 "lon": [round(float(lon2d[i, j]), 3) for i, j in zip(r, cc)],
                 "c": [round(float(ice_fc[i, j]), 2) for i, j in zip(r, cc)]}
        # proof that live numbers are computed on live data: compare with the saved replay plan
        vs_replay = None
        try:
            fn2 = next((r.endpoint for r in app.routes if getattr(r, "path", "") == "/voyage/plan-all"), None)
            rp_route = fn2()[req.leg_id]["routes"]["safest"]
            lv, rv = c["replanned"], rp_route
            lw = [w for w in lv["waypoints"] if w["lat"] <= -60]
            rw = [w for w in rv["waypoints"] if w["lat"] <= -60]
            def _near(w, pts):
                la, lo = np.radians(w["lat"]), np.radians(w["lon"])
                return min(2 * 3440.065 * np.arcsin(np.sqrt(np.sin((np.radians(p["lat"]) - la) / 2) ** 2 + np.cos(la) * np.cos(np.radians(p["lat"])) * np.sin((np.radians(p["lon"]) - lo) / 2) ** 2)) for p in pts)
            same = sum(1 for w in lw if rw and _near(w, rw) <= 30) / max(1, len(lw))
            km = lambda r, k: r["metrics"].get(k)
            vs_replay = {"replay_route": "safest, saved plan",
                         "distance_nm": {"live": km(lv, "total_distance_nm"), "replay": km(rv, "total_distance_nm")},
                         "time_hours": {"live": km(lv, "total_time_hours"), "replay": km(rv, "total_time_hours")},
                         "fuel_tonnes": {"live": km(lv, "total_fuel_tonnes"), "replay": km(rv, "total_fuel_tonnes")},
                         "peak_ice": {"live": km(lv, "max_ice_on_route"), "replay": km(rv, "max_ice_on_route")},
                         "ice_zone_waypoints_within_30nm_of_replay_pct": round(100 * same, 0),
                         "shared_with_replay": "leg end points, the open-ocean great circle north of 60 S, the ship and fuel constants. "
                                               "Different: the ice map, the ice-zone path, icebergs, gales, and everything that depends on them."}
        except Exception as e:
            vs_replay = {"error": str(e)}
        d = lambda x, y: {k: round(y["metrics"][k] - x["metrics"][k], 1)
                          for k in ("total_distance_nm", "total_time_hours", "total_fuel_tonnes")}
        return {
            "mode": "live", "leg": leg["name"], "ship": ship, "computed_in_s": round(time.time() - t0, 1),
            "data": {
                "ice": {"source": meta.get("source"), "date": meta.get("date"), "age_days": meta.get("age_days"),
                        "sea_cells_covered": round(cover, 3), "raw_max_value": raw_max},
                "forecast": fc_notes,
                "icebergs": {"file": b.get("source"), "file_date": b.get("file_date"), "count": len(bergs_now),
                             "drift": "1 day, wind only (ocean current = 0 in this build)"},
                "wind": None if w is None else {"source": w["source"], "valid_time": w["valid_time"],
                                                "gale_points": gale_points, "storm_cells": len(storms)},
            },
            "routes": {
                "today_ice_no_hazards": a["original"],
                "forecast_ice_no_hazards": c["original"],
                "live_planned": c["replanned"],
            },
            "deltas": {"forecast_vs_today": d(a["original"], c["original"]),
                       "hazards_vs_forecast": d(c["original"], c["replanned"])},
            "map": {"ice_cells": cells, "icebergs_now": bergs_now, "icebergs_next_day": bergs_pred, "storms": storms},
            "vs_replay": vs_replay,
            "engine": core_info or "older live router",
            "notes": c["notes"],
            "warnings": warnings,
            "assumptions": ("Prototype hazard buffers: iceberg 20 nm blocked, 20-60 nm penalised; gale cells 75 nm; "
                            "fuel uses the same assumed engine constants as replay. Not regulatory values and not for navigation."),
        }