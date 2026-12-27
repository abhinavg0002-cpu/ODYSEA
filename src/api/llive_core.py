"""Core routing engine for Live mode (from the v0.3 project), used by live.py.

Ice ensemble [satellite now, forecast, optional Copernicus model] -> chance constraint,
iceberg Monte-Carlo drift (wind + ocean current) -> exposure field, wind (gale/storm costs),
ocean currents (speed/time/fuel). Runs on a 0.5 deg grid over the ice zone only.
shortcut: no longitude wrap-around (legs stay inside -180..180), upgrade if a leg crosses 180.
"""
import os
import numpy as np
from scipy.interpolate import griddata
from odysea_core.geo import Grid
from odysea_core.routing import plan, RoutingGraph
from odysea_core.drift import drift_ensemble, exposure_field

LIVE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data", "live")
PREFER = ("Balanced", "Safest", "Fastest", "Lowest fuel")


def _to_grid(field, lat2d, lon2d, G):
    ok = np.isfinite(field)
    pts = np.c_[lat2d[ok], lon2d[ok]]
    if len(pts) == 0:
        return np.full(G.shape, np.nan)
    out = griddata(pts, field[ok], (G.LAT, G.LON), method="nearest")
    # cells farther than ~1 degree from any data stay blocked (NaN), never open water
    from scipy.spatial import cKDTree
    d, _ = cKDTree(pts).query(np.c_[G.LAT.ravel(), G.LON.ravel()])
    out = out.astype(float); out.ravel()[d > 1.0] = np.nan
    return out


def _currents(G, path=None, day=None):
    p = path or os.path.join(LIVE_DIR, "currents_latest.nc")
    if not os.path.exists(p):
        return None, None, "no data/live/currents_latest.nc (run refresh_live.py currents)"
    import xarray as xr
    ds = xr.open_dataset(p)
    la = "latitude" if "latitude" in ds.coords else "lat"
    lo = "longitude" if "longitude" in ds.coords else "lon"
    out = []
    for v in ("uo", "vo"):
        da = ds[v]
        if day is not None and "time" in da.dims:
            da = da.sel(time=str(day) + "T12:00", method="nearest")
        for d in ("depth", "time"):
            if d in da.dims:
                da = da.isel({d: -1 if d == "time" else 0})
        out.append(da.interp({la: ("p", G.LAT.ravel()), lo: ("p", G.LON.ravel())}).values.reshape(G.shape))
    return out[0], out[1], "Copernicus analysis/forecast surface currents, " + os.path.basename(p)


def core_route(m, rp, split, members, lat2d, lon2d, w, bergs, interp, cur_path=None, cur_day=None):
    """members: list of 2D ice fields on lat2d/lon2d. Returns dict(ice_route, info) or raises."""
    s, e = split["ice_start"], split["ice_end"]
    lo_min = max(-180.0, min(s["lon"], e["lon"]) - 10); lo_max = min(180.0, max(s["lon"], e["lon"]) + 10)
    la_max = min(-55.0, max(s["lat"], e["lat"]) + 2)
    G = Grid(np.arange(-80.0, la_max + 1e-6, 0.5), np.arange(np.floor(lo_min), np.ceil(lo_max) + 1e-6, 0.5))
    ens = np.stack([_to_grid(f, lat2d, lon2d, G) for f in members])
    wind = u = v = None
    if w is not None:
        u = np.nan_to_num(interp(w["lat"], w["lon"], w["u"], G.LAT, G.LON)); v = np.nan_to_num(interp(w["lat"], w["lon"], w["v"], G.LAT, G.LON))
        wind = np.hypot(u, v)
    cu, cv, csrc = _currents(G, cur_path, cur_day)
    bp, nb = None, 0
    if bergs and u is not None:
        inside = [b for b in bergs if G.lat[0] <= b["lat"] <= G.lat[-1] and G.lon[0] <= b["lon"] <= G.lon[-1]][:150]
        trs = [drift_ensemble(G, b["lat"], b["lon"], u, v, cu, cv, hours=48, n=100) for b in inside]
        bp = exposure_field(G, trs) if trs else None; nb = len(trs)
    res = plan(G, (s["lat"], s["lon"]), (e["lat"], e["lon"]), ens, wind, bp, graph=RoutingGraph(G),
               current_u=cu, current_v=cv)
    if not res.get("routes"):
        raise ValueError(res.get("note") or "no route")
    byl = {r.get("label"): r for r in res["routes"]}
    r = next((byl[k] for k in PREFER if k in byl), res["routes"][0])
    mm = r["m"]
    wps = [{"lat": float(a), "lon": float(b)} for a, b in zip(r["lat"], r["lon"])]
    ice_route = {"waypoints": [{"lat": s["lat"], "lon": s["lon"]}] + wps + [{"lat": e["lat"], "lon": e["lon"]}],
                 "metrics": {"time_hours": round(mm["hours"], 1), "fuel_tonnes": round(mm["fuel_t"], 1),
                             "max_ice_on_route": round(mm["max_ice"], 3)}}
    info = {"engine": "core (v0.3 router)", "members": len(members), "p_block": 0.25,
            "icebergs_drifted": nb, "currents": csrc, "wind": wind is not None,
            "label": r.get("label"), "alternatives": [{"label": x.get("label"), "nm": round(x["m"]["distance_nm"]), "h": round(x["m"]["hours"]),
                                                       "fuel_t": round(x["m"]["fuel_t"], 1)} for x in res["routes"]],
            "p10_p90_hours": [round(v_) for v_ in mm["hours_p10_p90"]], "p10_p90_fuel_t": [round(v_, 1) for v_ in mm["fuel_p10_p90"]],
            "p_exceed_limit": round(mm["p_exceed_limit"], 3)}
    return {"ice_route": ice_route, "info": info}