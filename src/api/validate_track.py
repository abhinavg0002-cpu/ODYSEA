"""ODySEA validation against what the ship really did.

Install: save as src/api/validate_track.py and add to the bottom of src/api/main.py:
    try:
        from src.api.validate_track import install as install_validate
        install_validate(app)
    except Exception as e:
        print("Validation not loaded:", e)

Data you provide (folder data/validation/):
  leg1_actual_fixes.csv   columns: lat,lon,time_utc,source   one row per real ship position (AIS, noon reports...)
  events.json             dated milestones of the real voyage (the file shipped with this module is already filled
                          with the public ones, each with its source)

GET /validate/track?leg_id=leg1
  1. Position error: for every real fix, distance to the nearest point of each of OUR routes (nautical miles),
     plus mean / max / share within 25, 50 and 100 nm. With 10+ fixes also the worst gap from our route to the real
     track and the length ratio.
  2. Timing: how long our model needs to reach 60 S and to finish the leg, against the real dated milestones.
No single "accuracy %": with few fixes it would be meaningless, so every number says how many fixes it rests on.
"""
import csv
import json
import math
import os
import sys

import numpy as np
from fastapi import HTTPException

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
VAL = os.path.join(ROOT, "data", "validation")
R_NM = 3440.065


def _hav(la1, lo1, la2, lo2):
    p1, p2 = np.radians(la1), np.radians(la2)
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(lo2 - lo1) / 2) ** 2
    return 2 * R_NM * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def _densify(wps, step_nm=2.0):
    out = []
    for a, b in zip(wps[:-1], wps[1:]):
        n = max(1, int(_hav(a["lat"], a["lon"], b["lat"], b["lon"]) // step_nm))
        la1, lo1, la2, lo2 = map(np.radians, (a["lat"], a["lon"], b["lat"], b["lon"]))
        p = np.array([np.cos(la1) * np.cos(lo1), np.cos(la1) * np.sin(lo1), np.sin(la1)])
        q = np.array([np.cos(la2) * np.cos(lo2), np.cos(la2) * np.sin(lo2), np.sin(la2)])
        om = math.acos(float(np.clip(p @ q, -1, 1)))
        for k in range(n):
            t = k / n
            v = p if om < 1e-9 else (math.sin((1 - t) * om) * p + math.sin(t * om) * q) / math.sin(om)
            out.append((math.degrees(math.asin(v[2])), math.degrees(math.atan2(v[1], v[0]))))
    out.append((wps[-1]["lat"], wps[-1]["lon"]))
    return np.array(out)


def _read_fixes(leg_id):
    p = os.path.join(VAL, f"{leg_id}_actual_fixes.csv")
    if not os.path.exists(p):
        return []
    with open(p, newline="") as f:
        return [{"lat": float(r["lat"]), "lon": float(r["lon"]), "time_utc": r.get("time_utc", ""), "source": r.get("source", "")}
                for r in csv.DictReader(f) if r.get("lat") and r.get("lon") and not r["lat"].startswith("#")]


def _length(pts):
    return float(_hav(pts[:-1, 0], pts[:-1, 1], pts[1:, 0], pts[1:, 1]).sum())


def position_metrics(route_pts, fixes):
    fx = np.array([[f["lat"], f["lon"]] for f in fixes])
    d = np.array([_hav(la, lo, route_pts[:, 0], route_pts[:, 1]).min() for la, lo in fx])
    out = {"fixes_used": len(fx), "mean_error_nm": round(float(d.mean()), 1), "max_error_nm": round(float(d.max()), 1),
           "within_25_nm_pct": round(100 * float((d <= 25).mean()), 0), "within_50_nm_pct": round(100 * float((d <= 50).mean()), 0),
           "within_100_nm_pct": round(100 * float((d <= 100).mean()), 0), "per_fix_error_nm": [round(float(x), 1) for x in d]}
    if len(fx) >= 10:
        real = fx
        back = np.array([_hav(la, lo, real[:, 0], real[:, 1]).min() for la, lo in route_pts[::5]])
        out["our_route_worst_gap_to_real_track_nm"] = round(float(back.max()), 1)
        out["length_ratio_ours_over_real"] = round(_length(route_pts) / _length(real), 3)
    return out


def install(app):
    m = sys.modules[__name__.rsplit(".", 1)[0] + ".main"]

    @app.get("/validate/track")
    def validate(leg_id: str):
        fn = next((r.endpoint for r in app.routes if getattr(r, "path", "") == "/voyage/plan-all"), None)
        plan = (fn() if fn else {}).get(leg_id)
        if not plan or "routes" not in plan:
            raise HTTPException(404, "No plan for this leg")
        fixes = _read_fixes(leg_id)
        ev_path = os.path.join(VAL, "events.json")
        events = json.load(open(ev_path)).get(leg_id, {}) if os.path.exists(ev_path) else {}
        speed = float(m.VESSEL["open_water_speed_knots"])

        out = {"leg_id": leg_id, "real_fixes": len(fixes), "routes": {}, "timing": None}
        for key, r in plan["routes"].items():
            pts = _densify(r["waypoints"])
            entry = {"our_distance_nm": r["metrics"].get("total_distance_nm") or round(_length(pts), 1)}
            entry["position"] = position_metrics(pts, fixes) if fixes else None
            out["routes"][key] = entry
        # timing, using the 'safest' route
        base = plan["routes"].get("safest") or next(iter(plan["routes"].values()))
        wps = base["waypoints"]
        dist_to_60, total = 0.0, 0.0
        hit = False
        for a, b in zip(wps[:-1], wps[1:]):
            seg = float(_hav(a["lat"], a["lon"], b["lat"], b["lon"]))
            total += seg
            if not hit:
                if b["lat"] <= -60:
                    hit = True
                    dist_to_60 += seg * max(0.0, min(1.0, (a["lat"] + 60) / (a["lat"] - b["lat"]))) if a["lat"] > -60 else 0.0
                else:
                    dist_to_60 += seg
        tm = base["metrics"]
        our_total_h = tm.get("total_time_hours") or tm.get("time_hours")
        if events and events.get("depart_utc"):
            t0 = np.datetime64(events["depart_utc"])
            hrs = lambda k: None if not events.get(k) else round(float((np.datetime64(events[k]) - t0) / np.timedelta64(1, "h")), 1)
            out["timing"] = {
                "departure": events["depart_utc"],
                "real_hours_to_60S": hrs("enter_antarctic_waters_utc"),
                "our_hours_to_60S_at_open_water_speed": round(dist_to_60 / speed, 1) if hit else None,
                "our_distance_to_60S_nm": round(dist_to_60, 0) if hit else None,
                "real_hours_to_arrival": hrs("arrive_utc"),
                "our_total_hours": our_total_h,
                "assumption": events.get("assumption"), "sources": events.get("sources", []),
            }
        return out