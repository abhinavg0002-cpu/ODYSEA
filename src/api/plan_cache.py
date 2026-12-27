"""ODySEA extras: cached voyage plans + date-aware hazard layers.

Install: save as  src/api/plan_cache.py   (main.py already imports it at the bottom)

Adds:  GET /voyage/plan-all      (all 3 legs, instant after first compute; ?force=1 recomputes)
       GET /hazards/icebergs     (?date=YYYY-MM-DD picks the NEAREST weekly NIC file and reports the gap)
       GET /hazards/wind         (?date=... uses ERA5 files in data/raw/weather_hist if they cover it,
                                  otherwise the latest ECMWF GRIB, and reports how far off its date is)
       GET /ice/concentration    (?leg_id=leg1 the sea-ice map the router used for that leg, for drawing on the map)
       GET /offline-status       (which data files are on disk, and how old)
"""
import glob
import json
import os
import re
import sys
import threading
import time

import numpy as np
from fastapi import HTTPException

LEGS = ["leg1", "leg2", "leg3"]
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
CACHE_DIR = os.path.join(ROOT, "data", "processed")
GALE_MS = 17.2  # Beaufort 8
DAY = np.timedelta64(1, "D")


def _cache_path(leg):
    return os.path.join(CACHE_DIR, f"plan_cache_{leg}.json")


def _parse_date(s):
    s = re.sub(r"\D", "", str(s))[:8]
    return np.datetime64(f"{s[:4]}-{s[4:6]}-{s[6:8]}")


def _coord(v):
    """NIC coordinates are numbers, but tolerate '65.3S' / '12.1W' text."""
    if isinstance(v, (int, float, np.floating, np.integer)):
        return float(v)
    s = str(v).strip().upper()
    neg = s.endswith(("S", "W"))
    x = float(s.rstrip("NSEW° ").strip())
    return -abs(x) if neg else x


def _wind_points(u, v, lat, lon, step_deg):
    res = abs(float(lat[1] - lat[0])) or 0.25
    stride = max(1, int(round(step_deg / res)))
    lon = np.where(lon > 180, lon - 360, lon)
    pts = []
    for i in range(0, len(lat), stride):
        if lat[i] > -35:
            continue
        for j in range(0, len(lon), stride):
            uu, vv = float(u[i, j]), float(v[i, j])
            if uu != uu or vv != vv:  # NaN
                continue
            sp = float(np.hypot(uu, vv))
            pts.append({"lat": float(lat[i]), "lon": float(lon[j]), "speed": round(sp, 1),
                        "to_deg": round(float(np.degrees(np.arctan2(uu, vv))) % 360, 0), "gale": sp >= GALE_MS})
    return pts


def _land_report(plan, skip_nm=3.0):
    """Sample every displayed route about every 2 nm; land at the port or anchor end points is allowed."""
    try:
        from global_land_mask import globe
    except ImportError:
        return {"checked": False}
    hits, first, n_routes = 0, None, 0
    for r in plan.get("routes", {}).values():
        if not r.get("metrics", {}).get("display"):
            continue
        n_routes += 1
        w = [(p["lat"], p["lon"]) for p in r["waypoints"]]
        for a, b in zip(w, w[1:]):
            nm = max(2, int(np.hypot(b[0] - a[0], (b[1] - a[1]) * np.cos(np.radians(a[0]))) * 60 / 2))
            t = np.linspace(0, 1, nm)
            lat, lon = a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])
            lon = ((lon + 180) % 360) - 180
            near_end = [np.hypot(lat - e[0], (lon - e[1]) * np.cos(np.radians(lat))) * 60 < skip_nm for e in (w[0], w[-1])]
            bad = globe.is_land(lat, lon) & ~(near_end[0] | near_end[1])
            if bad.any():
                hits += int(bad.sum())
                first = first or [round(float(lat[bad][0]), 2), round(float(lon[bad][0]), 2)]
    return {"checked": True, "routes_checked": n_routes, "land_samples": hits, "first_hit": first}


def install(app):
    # Reuse the existing /voyage/plan-leg endpoint so no routing code is duplicated.
    planner = next((r.endpoint for r in app.routes
                    if getattr(r, "path", "").startswith("/voyage/plan-leg")), None)
    if planner is None:
        raise RuntimeError("plan_cache: /voyage/plan-leg route not found in main.py")

    mem, lock = {}, threading.Lock()

    def compute(leg, force=False):
        with lock:
            if leg in mem and not force:
                return mem[leg]
            p = _cache_path(leg)
            if os.path.exists(p) and not force:
                with open(p) as f:
                    mem[leg] = json.load(f)
                return mem[leg]
            try:
                plan = planner(leg)  # slow path, runs once
            except Exception as e:
                plan = {"error": str(e)}
            if "error" in plan:  # plan_leg returns errors as dicts; never cache them
                old = mem.get(leg)
                if old:  # keep showing the last good plan, but say the recompute failed
                    mem[leg] = {**old, "warnings": [*old.get("warnings", []),
                                f"Recompute FAILED: {plan['error']} Showing the earlier saved plan."]}
                    return mem[leg]
                return plan
            lc = _land_report(plan)
            plan["land_check"] = lc
            plan.setdefault("warnings", []).append(
                "Land check not run: install it with  pip install global-land-mask" if not lc["checked"]
                else f"Land check FAILED: {lc['land_samples']} sample points on displayed routes are on land, first near {lc['first_hit']}."
                if lc["land_samples"]
                else "Land check (about 1 km land mask): displayed routes stay off land, apart from the port and anchor end points.")
            os.makedirs(CACHE_DIR, exist_ok=True)
            with open(p, "w") as f:
                json.dump(plan, f)
            mem[leg] = plan
            return plan

    def warm():
        for leg in LEGS:
            try:
                compute(leg)
            except Exception as e:  # keep server alive; report via endpoint
                mem[leg] = {"error": str(e)}

    # shortcut: warms in background on startup; use force=1 to recompute after new data
    threading.Thread(target=warm, daemon=True).start()

    @app.get("/voyage/plan-all")
    def plan_all(force: int = 0):
        out = {}
        for leg in LEGS:
            try:
                out[leg] = compute(leg, bool(force))
            except Exception as e:
                out[leg] = {"error": str(e)}
        return out

    @app.get("/hazards/icebergs")
    def icebergs(date: str = ""):
        import pandas as pd
        items = []
        for f in glob.glob(os.path.join(ROOT, "data", "raw", "iceberg_tracks", "*.csv")):
            m = re.search(r"(\d{8})", os.path.basename(f))
            if m:
                items.append((_parse_date(m.group(1)), f))
        if not items:
            return {"source": None, "file_date": None, "gap_days": None, "icebergs": []}
        items.sort(key=lambda x: x[0])
        if date:
            target = _parse_date(date)
            d, f = min(items, key=lambda x: abs(int((x[0] - target) / DAY)))
            gap = abs(int((d - target) / DAY))
        else:
            (d, f), gap = items[-1], None

        df = pd.read_csv(f)
        pick = lambda *keys: next((c for c in df.columns if any(k in c.lower() for k in keys)), None)
        la, lo, idc = pick("lat"), pick("lon"), pick("iceberg", "name", "id")
        ln, wd = pick("length"), pick("width")
        if not la or not lo:
            raise HTTPException(500, f"No lat/lon column in {df.columns.tolist()}")
        out = []
        for _, r in df.iterrows():
            try:
                lat, lon = _coord(r[la]), _coord(r[lo])
            except (ValueError, TypeError):
                continue
            if lat != lat or lon != lon:
                continue
            size = None
            if ln and wd and r[ln] == r[ln] and r[wd] == r[wd]:
                size = f"{r[ln]:g} x {r[wd]:g} nm"
            out.append({"id": str(r[idc]) if idc else "?", "lat": lat, "lon": lon, "size": size})
        return {"source": os.path.basename(f), "file_date": str(d), "gap_days": gap, "icebergs": out}

    @app.get("/hazards/wind")
    def wind(step_deg: float = 4.0, date: str = ""):
        import xarray as xr
        target = _parse_date(date) if date else None

        # 1) ERA5 reanalysis files for past voyages
        if target is not None:
            for f in sorted(glob.glob(os.path.join(ROOT, "data", "raw", "weather_hist", "*.nc"))):
                try:
                    ds = xr.open_dataset(f)
                    tn = "valid_time" if "valid_time" in ds.coords else "time"
                    times = ds[tn].values.astype("datetime64[D]")
                    if not (times.min() <= target <= times.max()):
                        continue
                    sel = ds.sel({tn: target + np.timedelta64(12, "h")}, method="nearest")
                    u, v = np.squeeze(sel["u10"].values), np.squeeze(sel["v10"].values)
                    while u.ndim > 2:
                        u, v = u[0], v[0]
                    valid = np.datetime64(sel[tn].values, "m")
                    return {"source": os.path.basename(f), "kind": "ERA5 reanalysis", "valid_time": str(valid),
                            "gap_days": abs(int((valid.astype("datetime64[D]") - target) / DAY)),
                            "gale_threshold_ms": GALE_MS,
                            "points": _wind_points(u, v, ds["latitude"].values, ds["longitude"].values, step_deg)}
                except Exception:
                    continue

        # 2) latest ECMWF open-data GRIB (a recent forecast, not valid for past voyages)
        files = sorted(glob.glob(os.path.join(ROOT, "data", "raw", "weather_live", "*.grib*")))
        files = [f for f in files if not f.endswith(".idx")]
        if not files:
            return {"source": None, "points": []}
        try:
            ds = xr.open_dataset(files[-1], engine="cfgrib",
                                 backend_kwargs={"filter_by_keys": {"typeOfLevel": "heightAboveGround"},
                                                 "indexpath": ""})
            u, v = ds["u10"].values, ds["v10"].values
            while u.ndim > 2:  # first forecast step only
                u, v = u[0], v[0]
            valid = None
            try:
                vt = np.atleast_1d(ds["valid_time"].values)[0]
                valid = np.datetime64(vt, "m")
            except Exception:
                pass
            gap = None
            if target is not None and valid is not None:
                gap = abs(int((valid.astype("datetime64[D]") - target) / DAY))
            return {"source": os.path.basename(files[-1]), "kind": "ECMWF forecast",
                    "valid_time": None if valid is None else str(valid), "gap_days": gap,
                    "gale_threshold_ms": GALE_MS,
                    "points": _wind_points(u, v, ds["latitude"].values, ds["longitude"].values, step_deg)}
        except Exception as e:
            return {"source": os.path.basename(files[-1]), "points": [], "error": str(e)}

    @app.get("/ice/concentration")
    def ice_concentration(leg_id: str, step: int = 2):
        m = sys.modules[planner.__module__]  # main.py, so the map shows exactly the ice the router used
        leg = next((l for l in m.LEGS if l["id"] == leg_id), None)
        cache = m.load_leg_cache(leg["cache_file"]) if leg else None
        if cache is None:
            raise HTTPException(404, f"No ice data for {leg_id}")
        win, info = m.select_historical_cache_window(cache, leg)
        agg = leg.get("historical_ice_aggregation", m.DEFAULT_HISTORICAL_ICE_AGGREGATION)
        g = m.aggregate_historical_ice(win, agg)[::step, ::step]
        lat = cache["lat"].values[::step, ::step]
        lon = cache["lon"].values[::step, ::step]
        lon = np.where(lon > 180, lon - 360, lon)
        keep = np.isfinite(g) & (g >= 0.15)  # below 15% is open water for a ship
        try:  # land (the continent and ice shelves) is not sea ice
            from global_land_mask import globe
            keep &= ~globe.is_land(lat, lon)
        except ImportError:
            pass
        return {"leg_id": leg_id, "source": "NSIDC-0051 F17_ICECON", "aggregation": agg,
                "window_start": info.get("window_start"), "window_end": info.get("window_end"),
                "coverage_fraction": info.get("coverage_fraction"), "cell_km": 25 * step,
                "lat": np.round(lat[keep], 2).tolist(), "lon": np.round(lon[keep], 2).tolist(),
                "c": np.round(g[keep] * 100).astype(int).tolist()}

    @app.get("/offline-status")
    def offline_status():
        rows = []
        for sub in ["sea_ice_live", "ocean_live", "weather_live", "weather_hist", "iceberg_tracks", "voyage_cache"]:
            fs = glob.glob(os.path.join(ROOT, "data", "raw", sub, "*"))
            rows.append({"set": sub, "files": len(fs),
                         "newest_age_h": round((time.time() - max(os.path.getmtime(f) for f in fs)) / 3600, 1)
                         if fs else None})
        plans = [leg for leg in LEGS if os.path.exists(_cache_path(leg))]
        return {"datasets": rows, "plans_cached": plans, "offline_ready": len(plans) == 3}