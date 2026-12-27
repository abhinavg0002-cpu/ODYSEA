"""ODySEA replanning: re-route from the ship's CURRENT position around hazards.

Install: save as  src/api/replan.py  (main.py already has the 2 lines that import it).

POST /voyage/replan  body:
  {"leg_id":"leg1","ship_lat":-62.0,"ship_lon":48.0,
   "icebergs":[{"lat":-64,"lon":55}],
   "storms":[{"lat":-66,"lon":62,"radius_nm":120,"wind_ms":24}],
   "ice_scale":1.0}
Hazards are scenario objects supplied by the caller (placed on the map or from files).
Prototype buffers, NOT regulatory values: iceberg 20 nm blocked, 20-60 nm penalised;
wind 12 m/s starts to cost, >=17.2 m/s (gale) full cost, >=24.5 m/s (storm) 1.5x.
"""
import sys
from typing import List

import numpy as np
from fastapi import HTTPException
from pydantic import BaseModel

BERG_BLOCK_NM = 20.0
BERG_CAUTION_NM = 60.0
FRESH_MS, GALE_MS, STORM_MS = 12.0, 17.2, 24.5


class Pt(BaseModel):
    lat: float
    lon: float


class Storm(BaseModel):
    lat: float
    lon: float
    radius_nm: float = 120.0
    wind_ms: float = 22.0


class ReplanRequest(BaseModel):
    leg_id: str
    ship_lat: float
    ship_lon: float
    icebergs: List[Pt] = []
    storms: List[Storm] = []
    ice_scale: float = 1.0  # what-if: 1.2 = ice 20% more concentrated than the replay


def severity(wind_ms):
    if wind_ms < FRESH_MS:
        return 0.0
    if wind_ms < GALE_MS:
        return (wind_ms - FRESH_MS) / (GALE_MS - FRESH_MS)
    return min(1.5, 1.0 + 0.5 * (wind_ms - GALE_MS) / (STORM_MS - GALE_MS))


def berg_h(d_nm):
    d = np.asarray(d_nm, dtype=float)
    ramp = np.clip((BERG_CAUTION_NM - d) / (BERG_CAUTION_NM - BERG_BLOCK_NM), 0.0, 1.0)
    return np.where(d <= BERG_BLOCK_NM, 10.0, ramp)


def _grid_dist_nm(lat_g, lon_g, lat, lon):
    la, lo = np.radians(lat_g), np.radians(lon_g)
    tl, tn = np.radians(lat), np.radians(lon)
    a = np.sin((la - tl) / 2) ** 2 + np.cos(tl) * np.cos(la) * np.sin((lo - tn) / 2) ** 2
    return 2 * 3440.065 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def hazard_grid(lat_g, lon_g, bergs, storms):
    """0 = clear. Iceberg core = 10 (blocked). Storm = severity inside its radius."""
    h = np.zeros(lat_g.shape, dtype=float)
    for b in bergs:
        h = np.maximum(h, berg_h(_grid_dist_nm(lat_g, lon_g, b["lat"], b["lon"])))
    for s in storms:
        d = _grid_dist_nm(lat_g, lon_g, s["lat"], s["lon"])
        h = np.maximum(h, np.where(d <= s["radius_nm"], severity(s["wind_ms"]), 0.0))
    return h


def exposure(m, waypoints, bergs, storms, step_nm=5.0):
    """Walk the route in ~5 nm steps and measure what it actually crosses."""
    closest, caution, gale, blocked = None, 0.0, 0.0, False
    for a, b in zip(waypoints[:-1], waypoints[1:]):
        seg = m.haversine_nm(a["lat"], a["lon"], b["lat"], b["lon"])
        n = max(1, int(seg // step_nm) + 1)
        for i in range(n):
            p = m.great_circle_point(a["lat"], a["lon"], b["lat"], b["lon"], (i + 0.5) / n)
            ds = seg / n
            for bg in bergs:
                d = m.haversine_nm(p["lat"], p["lon"], bg["lat"], bg["lon"])
                closest = d if closest is None else min(closest, d)
                blocked = blocked or d <= BERG_BLOCK_NM
                if d <= BERG_CAUTION_NM:
                    caution += ds
            for s in storms:
                if s["wind_ms"] >= GALE_MS and m.haversine_nm(p["lat"], p["lon"], s["lat"], s["lon"]) <= s["radius_nm"]:
                    gale += ds
    return {
        "closest_iceberg_nm": None if closest is None else round(closest, 1),
        "within_iceberg_caution_nm": round(caution, 1),
        "gale_distance_nm": round(gale, 1),
        "passes_inside_iceberg_block": blocked,
    }


def _finish(m, split, ice_route):
    wps = m.join_waypoint_segments(split["pre_ice_waypoints"], ice_route["waypoints"], split["post_ice_waypoints"])
    mm = ice_route["metrics"]

    def open_part(w):
        d = m.path_distance_nm(w)
        return m.estimate_fuel_and_time(d, 0.0, avg_ice_thickness_m=0.0,
                                        base_speed_knots=m.VESSEL["open_water_speed_knots"])

    pre, post = open_part(split["pre_ice_waypoints"]), open_part(split["post_ice_waypoints"])
    return wps, {
        "total_distance_nm": round(m.path_distance_nm(wps), 1),
        "total_time_hours": round(mm["time_hours"] + pre["time_hours"] + post["time_hours"], 1),
        "total_fuel_tonnes": round(mm["fuel_tonnes"] + pre["fuel_tonnes"] + post["fuel_tonnes"], 1),
        "max_ice_on_route": mm["max_ice_on_route"],
    }


def _pick(routes):
    # Least hazard first, then least ice risk, then time.
    return min(routes.values(), key=lambda r: (r["metrics"].get("hazard_exposure_nm", 0.0),
                                               r["metrics"]["integrated_ice_risk"],
                                               r["metrics"]["time_hours"]))


def replan_core(m, ice_grid, lat2d, lon2d, split, ship, bergs, storms):
    """Plan twice from the ship's position: ignoring hazards, then avoiding them."""
    notes = []
    if split["mode"] == "open_ocean_only":
        wps = split["pre_ice_waypoints"]
        est = m.estimate_fuel_and_time(m.path_distance_nm(wps), 0.0, avg_ice_thickness_m=0.0,
                                       base_speed_knots=m.VESSEL["open_water_speed_knots"])
        one = {"waypoints": wps, "metrics": {"total_distance_nm": round(m.path_distance_nm(wps), 1),
                                              "total_time_hours": est["time_hours"],
                                              "total_fuel_tonnes": est["fuel_tonnes"], "max_ice_on_route": 0.0},
               "exposure": exposure(m, wps, bergs, storms)}
        notes.append("Remaining route is open ocean only: it is a great circle and is not weather-routed yet.")
        return {"original": one, "replanned": one, "notes": notes}

    s, e = split["ice_start"], split["ice_end"]
    haz = hazard_grid(lat2d, lon2d, bergs, storms)

    def plan(hz):
        return _pick(m.plan_leg_variants(ice_grid, lat2d, lon2d, s["lat"], s["lon"], e["lat"], e["lon"],
                                         hazard_grid=hz)["routes"])

    out = {}
    for name, hz in (("original", None), ("replanned", haz)):
        wps, met = _finish(m, split, plan(hz))
        out[name] = {"waypoints": wps, "metrics": met, "exposure": exposure(m, wps, bergs, storms)}

    pre_open = m.path_distance_nm(split["pre_ice_waypoints"]) > 0 or m.path_distance_nm(split["post_ice_waypoints"]) > 0
    if pre_open and out["replanned"]["exposure"]["passes_inside_iceberg_block"]:
        notes.append("A hazard lies on the open-ocean part of the route (north of 60S), which is a great circle and "
                     "is not weather-routed yet. Only the ice-zone part is re-routed.")
    if out["original"]["exposure"] == out["replanned"]["exposure"]:
        notes.append("The hazards do not affect this route, so no change was needed.")
    return {**out, "notes": notes}


def install(app):
    m = sys.modules[__name__.rsplit(".", 1)[0] + ".main"]

    def cached_target(leg_id):
        fn = next((r.endpoint for r in app.routes if getattr(r, "path", "") == "/voyage/plan-all"), None)
        try:
            return fn().get(leg_id, {})["route_point_context"]["end"]["routing_target"] if fn else None
        except Exception:
            return None

    @app.post("/voyage/replan")
    def replan(req: ReplanRequest):
        leg = next((l for l in m.LEGS if l["id"] == req.leg_id), None)
        if not leg:
            raise HTTPException(404, "Unknown leg id")
        cache = m.load_leg_cache(leg["cache_file"])
        if cache is None:
            raise HTTPException(404, "No cached ice data for this leg")
        window, _ = m.select_historical_cache_window(cache, leg)
        ice = m.aggregate_historical_ice(window, leg.get("historical_ice_aggregation", m.DEFAULT_HISTORICAL_ICE_AGGREGATION))
        ice = np.clip(ice[::2, ::2] * float(req.ice_scale), 0.0, 1.0)
        lat2d, lon2d = cache["lat"].values[::2, ::2], cache["lon"].values[::2, ::2]

        end = m.resolve_route_point(leg["end"])
        split = m.split_route_at_ice_boundary(req.ship_lat, req.ship_lon, end["lat"], end["lon"])
        tgt = cached_target(req.leg_id)  # keeps Leg II's grid-supported approach point
        if tgt and split["ice_end"] is not None and split["mode"] in ("ice_only", "open_to_ice"):
            split["ice_end"] = {"lat": tgt["lat"], "lon": tgt["lon"]}

        bergs = [b.dict() for b in req.icebergs]
        storms = [s.dict() for s in req.storms]
        try:
            res = replan_core(m, ice, lat2d, lon2d, split, {"lat": req.ship_lat, "lon": req.ship_lon}, bergs, storms)
        except ValueError as exc:  # no feasible corridor
            raise HTTPException(422, str(exc))

        o, n = res["original"]["metrics"], res["replanned"]["metrics"]
        res["delta"] = {k: round(n[k] - o[k], 1) for k in ("total_distance_nm", "total_time_hours", "total_fuel_tonnes")}
        res["leg"] = leg["name"]
        res["ship"] = {"lat": req.ship_lat, "lon": req.ship_lon}
        res["assumptions"] = (f"Prototype buffers: iceberg {BERG_BLOCK_NM:.0f} nm blocked, {BERG_BLOCK_NM:.0f}-"
                              f"{BERG_CAUTION_NM:.0f} nm penalised; wind cost starts {FRESH_MS} m/s, gale {GALE_MS} m/s. "
                              "Not regulatory values. Hazards are scenario inputs.")
        return res