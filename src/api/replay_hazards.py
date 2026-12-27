"""ODySEA replay with REAL date-matched hazards. Adds one endpoint; changes nothing that exists.

Install: save as src/api/replay_hazards.py and add to the bottom of src/api/main.py (after the other installs):
    try:
        from src.api.replay_hazards import install as install_replay_hazards
        install_replay_hazards(app)
    except Exception as e:
        print("Replay hazards not loaded:", e)

GET /voyage/plan-replay-hazards?leg_id=leg1
  1. takes the leg's voyage window, picks its midpoint date
  2. icebergs: the nearest weekly National Ice Center file (used only if within 14 days), plus a 1-day drift
     (wind + ocean current if data/raw/ocean_hist/*.nc exists, else wind only)
  3. wind: ERA5 for that date (used only if within 3 days); gale points (>= 17.2 m/s) become 75 nm storm cells
  4. runs the existing /voyage/replan logic from the leg start, so ice is the same date-matched median as the normal plan
Returns the same shape as /voyage/replan plus a "data" block saying what was used and what was missing.
Limit: hazards are taken at ONE date (the window midpoint), not moved along with the ship.
"""
import glob
import os
import sys

import numpy as np
from fastapi import HTTPException

from src.api.replan import Pt, ReplanRequest, Storm

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
GALE_MS, CELL_DEG, RADIUS_NM = 17.2, 2.0, 75.0
BERG_MAX_GAP_DAYS, WIND_MAX_GAP_DAYS = 14, 3


def _day(v):
    return np.datetime64(str(v)[:10])


def _storms(points):
    cells = {}
    for p in points:
        if p.get("gale") and -70 <= p["lat"] <= -45:
            k = (int(np.floor(p["lat"] / CELL_DEG)), int(np.floor(p["lon"] / CELL_DEG)))
            if k not in cells or p["speed"] > cells[k]["speed"]:
                cells[k] = p
    return [Storm(lat=p["lat"], lon=p["lon"], radius_nm=RADIUS_NM, wind_ms=p["speed"])
            for p in sorted(cells.values(), key=lambda p: -p["speed"])[:250]]


def _current_at(lat, lon, day):
    """Ocean current (u, v) in m/s from data/raw/ocean_hist/*.nc (uo, vo), nearest cell and day. (0, 0) if none."""
    files = sorted(glob.glob(os.path.join(ROOT, "data", "raw", "ocean_hist", "*.nc")))
    if not files:
        return 0.0, 0.0, False
    import xarray as xr
    for f in files:
        try:
            ds = xr.open_dataset(f)
            t = ds["time"].values.astype("datetime64[D]")
            if not (t.min() <= day <= t.max()):
                continue
            sel = ds.sel(time=str(day) + "T12:00", method="nearest")
            if "depth" in sel.dims:
                sel = sel.isel(depth=0)
            sel = sel.sel(latitude=lat, longitude=((lon + 180) % 360) - 180, method="nearest")
            u, v = float(sel["uo"]), float(sel["vo"])
            if np.isfinite(u) and np.isfinite(v):
                return u, v, True
        except Exception:
            continue
    return 0.0, 0.0, False


def _core_replay(m, leg, req, bergs, pred, storms, wind_pts, mid, res, used, warnings):
    """Re-plan the ice zone with the v0.3 core router, using the SAME date-matched replay inputs.
    Ice ensemble = up to 5 real observed days from the leg window (not a forecast)."""
    from src.api import live_core, replan as rp
    from src.api.live import _interp
    cache = m.load_leg_cache(leg["cache_file"])
    window, _ = m.select_historical_cache_window(cache, leg)
    lat2d, lon2d = cache["lat"].values[::2, ::2], cache["lon"].values[::2, ::2]
    arr = np.asarray(window.values if hasattr(window, "values") else window, dtype=float)
    if arr.ndim != 3:
        raise ValueError(f"window has shape {arr.shape}, expected (days, y, x)")
    idx = np.unique(np.linspace(0, arr.shape[0] - 1, min(5, arr.shape[0])).round().astype(int))
    members = [np.clip(arr[i][::2, ::2], 0.0, 1.0) for i in idx]
    end = m.resolve_route_point(leg["end"])
    split = m.split_route_at_ice_boundary(req.ship_lat, req.ship_lon, end["lat"], end["lon"])
    if split["ice_start"] is None or split["ice_end"] is None:
        raise ValueError("this leg has no ice-zone part")
    w = None
    if wind_pts:
        la = np.array(sorted({p["lat"] for p in wind_pts})); lo = np.array(sorted({p["lon"] for p in wind_pts}))
        u = np.zeros((len(la), len(lo))); v = np.zeros_like(u)
        for p in wind_pts:
            i = int(np.searchsorted(la, p["lat"])); j = int(np.searchsorted(lo, p["lon"]))
            u[i, j] = p["speed"] * np.sin(np.radians(p["to_deg"])); v[i, j] = p["speed"] * np.cos(np.radians(p["to_deg"]))
        w = {"lat": la, "lon": lo, "u": u, "v": v}
    files = sorted(glob.glob(os.path.join(ROOT, "data", "raw", "ocean_hist", "*.nc")))
    day = np.datetime64(mid)
    cur_file = None
    if files:
        import xarray as xr
        for f in files:
            try:
                t = xr.open_dataset(f)["time"].values.astype("datetime64[D]")
                if t.min() <= day <= t.max():
                    cur_file = f; break
            except Exception:
                pass
    cr = live_core.core_route(m, rp, split, members, lat2d, lon2d, w, bergs + pred, _interp, cur_file, mid)
    wps, met = rp._finish(m, split, cr["ice_route"])
    hz = bergs + pred
    new = {"waypoints": wps, "metrics": met, "exposure": rp.exposure(m, wps, hz, [s.dict() for s in storms])}
    used["engine"] = cr["info"]
    used["engine"]["ice"] = f"{len(members)} real observed days from the leg window (ensemble of observations, not a forecast)"
    warnings.append("Replay ran on the v0.3 core engine. The normal replay route is kept in 'normal_replay' for comparison.")
    out = dict(res); out["normal_replay"] = res["replanned"]; out["replanned"] = new
    out["delta"] = {k: round(new["metrics"][k] - res["original"]["metrics"][k], 1)
                    for k in ("total_distance_nm", "total_time_hours", "total_fuel_tonnes")}
    return out


def install(app):
    m = sys.modules[__name__.rsplit(".", 1)[0] + ".main"]
    ep = lambda path: next((r.endpoint for r in app.routes if getattr(r, "path", "") == path), None)

    @app.get("/voyage/plan-replay-hazards")
    def plan(leg_id: str, ship_lat: float | None = None, ship_lon: float | None = None, engine: str = "ours"):
        leg = next((l for l in m.LEGS if l["id"] == leg_id), None)
        if not leg:
            raise HTTPException(404, "Unknown leg id")
        a = leg.get("historical_window_start") or leg.get("fallback_window_start")
        b = leg.get("historical_window_end") or leg.get("fallback_window_end")
        if not a or not b:
            raise HTTPException(422, "This leg has no voyage window configured")
        a, b = _day(a), _day(b)
        mid = str(a + (b - a) // 2)
        warnings, used = [], {"hazard_date": mid, "window": [str(a), str(b)]}

        # icebergs
        bergs_raw = ep("/hazards/icebergs")(date=mid)
        gap = bergs_raw.get("gap_days")
        bergs = []
        if bergs_raw.get("icebergs") and gap is not None and gap <= BERG_MAX_GAP_DAYS:
            bergs = bergs_raw["icebergs"]
        else:
            warnings.append(f"No iceberg file within {BERG_MAX_GAP_DAYS} days of {mid} "
                            f"(nearest: {bergs_raw.get('file_date')}). Icebergs NOT used. Download the weekly NIC file near that date.")
        used["icebergs"] = {"file": bergs_raw.get("source"), "file_date": bergs_raw.get("file_date"), "gap_days": gap,
                            "count_used": len(bergs)}

        # wind
        w = ep("/hazards/wind")(step_deg=1.0, date=mid)
        wgap = w.get("gap_days")
        storms, wind_pts = [], []
        if w.get("kind") == "ERA5 reanalysis" and wgap is not None and wgap <= WIND_MAX_GAP_DAYS:
            wind_pts = w["points"]
            storms = _storms(wind_pts)
        else:
            warnings.append(f"No ERA5 wind for {mid} on disk. Gales NOT used. Download the ERA5 month covering it "
                            "(data/raw/weather_hist/era5_YYYYMM.nc).")
        used["wind"] = {"source": w.get("source"), "kind": w.get("kind"), "valid_time": w.get("valid_time"),
                        "gap_days": wgap, "gale_cells_used": len(storms)}

        # iceberg 1-day drift: wind (+ current when available)
        pred, cur_used = [], False
        if bergs and wind_pts:
            lat = np.array([p["lat"] for p in wind_pts]); lon = np.array([p["lon"] for p in wind_pts])
            for bg in bergs:
                i = int(np.argmin((lat - bg["lat"]) ** 2 + ((lon - bg["lon"]) * np.cos(np.radians(bg["lat"]))) ** 2))
                p = wind_pts[i]
                uw, vw = p["speed"] * np.sin(np.radians(p["to_deg"])), p["speed"] * np.cos(np.radians(p["to_deg"]))
                uc, vc, ok = _current_at(bg["lat"], bg["lon"], np.datetime64(mid))
                cur_used = cur_used or ok
                du, dv = m.compute_drift_velocity(uc, vc, float(uw), float(vw))
                pred.append({"lat": bg["lat"] + dv * 86400 / 111000.0,
                             "lon": bg["lon"] + du * 86400 / (111000.0 * max(np.cos(np.radians(bg["lat"])), 0.05))})
        used["iceberg_drift"] = {"predicted": len(pred), "ocean_current_used": cur_used,
                                 "note": "1 day; wind + ocean current" if cur_used else "1 day; wind only (no ocean current file)"}
        if bergs and not wind_pts:
            warnings.append("Iceberg drift skipped (needs wind for the date). Icebergs are used at their listed positions.")

        start = m.resolve_route_point(leg["start"])
        req = ReplanRequest(
            leg_id=leg_id,
            ship_lat=start["lat"] if ship_lat is None else ship_lat,
            ship_lon=start["lon"] if ship_lon is None else ship_lon,
            icebergs=[Pt(lat=x["lat"], lon=x["lon"]) for x in bergs] + [Pt(lat=x["lat"], lon=x["lon"]) for x in pred],
            storms=storms,
        )
        res = ep("/voyage/replan")(req)
        if engine == "core":
            try:
                res = _core_replay(m, leg, req, bergs, pred, storms, wind_pts, mid, res, used, warnings)
            except Exception as exc:  # keep the normal replay result and say why
                warnings.append(f"Core engine not used ({type(exc).__name__}: {exc}). Showing the normal replay router.")
        res["data"] = used
        res["warnings"] = warnings
        res["map"] = {"storms": [s.dict() for s in storms], "icebergs_now": [{"lat": x["lat"], "lon": x["lon"], "id": x["id"]} for x in bergs],
                      "icebergs_next_day": pred}
        return res