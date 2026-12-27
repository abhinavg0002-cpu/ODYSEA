from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import numpy as np
from sklearn import metrics
import xgboost as xgb
import itertools
import os
import sys
import json
import networkx as nx
from math import radians, sin, cos, sqrt, atan2, degrees
from pathlib import Path


app = FastAPI(title="Antarctic Navigation Decision Support API")

ICE_ZONE_BOUNDARY_LAT = -60.0  # south of this, use ice-aware routing; north of this, open ocean

# Routing-quality controls for historical voyage caches.
# These are computational settings, not regulatory navigation limits.
ENDPOINT_SNAP_REROUTE_NM = 20.0
FULL_GRID_MAX_CELLS_FOR_ENDPOINT_REFINEMENT = 250_000

# Historical replay controls. The route geometry is generated from a
# time-windowed environmental field instead of blindly using cache[time=0].
# The aggregation choice is deliberately explicit because it is a modelling
# decision, not a measurement.
DEFAULT_HISTORICAL_ICE_AGGREGATION = "median"
HISTORICAL_DATE_TOLERANCE_DAYS = 2


app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "..", "..", "models_saved")
sys.path.append(os.path.join(BASE_DIR, "..", "models"))


# --- Load live snapshot data ---

lat_1d = np.load(
    os.path.join(MODELS_DIR, "live_lat_grid.npy")
)   # 1D: just latitude values

lon_1d = np.load(
    os.path.join(MODELS_DIR, "live_lon_grid.npy")
)   # 1D: just longitude values

live_ice = np.load(os.path.join(MODELS_DIR, "live_ice.npy"))
live_sst = np.load(os.path.join(MODELS_DIR, "live_sst.npy"))
live_u10 = np.load(os.path.join(MODELS_DIR, "live_u10.npy"))
live_v10 = np.load(os.path.join(MODELS_DIR, "live_v10.npy"))


with open(os.path.join(MODELS_DIR, "live_provenance.json")) as f:
    live_provenance = json.load(f)


# --- Offline voyage cache (pre-downloaded before departure) ---

VOYAGE_CACHE_DIR = os.path.join(
    BASE_DIR,
    "..",
    "..",
    "data",
    "raw",
    "voyage_cache"
)


PROCESSED_DIR = os.path.join(BASE_DIR, "..", "..", "data", "processed")

def load_leg_cache(leg_filename):
    """Load a real historical leg's combined sea-ice data (already regridded to lat/lon)."""
    path = os.path.join(PROCESSED_DIR, leg_filename)
    if not os.path.exists(path):
        return None
    import xarray as xr
    ds = xr.open_dataset(path)
    return ds


def expected_season_start_date(season_text):
    """Parse a simple season label such as 'March 2024 (real historical)'."""
    import re

    match = re.search(r"\b(January|February|March|April|May|June|July|August|September|October|November|December)\s+(\d{4})\b", str(season_text))
    if not match:
        return None

    month_names = {
        "January": 1, "February": 2, "March": 3, "April": 4,
        "May": 5, "June": 6, "July": 7, "August": 8,
        "September": 9, "October": 10, "November": 11, "December": 12,
    }

    return f"{int(match.group(2)):04d}-{month_names[match.group(1)]:02d}-01"


def _iso_datetime(value):
    """Normalize a configured date/datetime to numpy datetime64[ns]."""
    if value in (None, "", "unknown"):
        return None
    try:
        return np.datetime64(str(value), "ns")
    except Exception:
        return None


def _time_iso(value):
    """Return a compact ISO timestamp/date for API metadata."""
    try:
        s = str(value)
        return s.replace("T", " ")[:19]
    except Exception:
        return str(value)


def select_historical_cache_window(cache, leg):
    """
    Select the environmental time window configured for a historical replay.

    Priority:
      1. exact configured historical_window_start/end
      2. fallback_window_start/end (explicitly approximate)
      3. the complete cache if no window exists

    If the requested window is absent from the cache, the nearest available
    snapshot is used and the fallback is surfaced in metadata/warnings.
    """
    times = np.asarray(cache.time.values)
    if times.size == 0:
        raise ValueError("Historical cache contains no time steps.")

    start = _iso_datetime(leg.get("historical_window_start"))
    end = _iso_datetime(leg.get("historical_window_end"))
    window_status = leg.get("historical_window_status", "exact")
    source_window_type = "configured"

    if start is None or end is None:
        start = _iso_datetime(leg.get("fallback_window_start"))
        end = _iso_datetime(leg.get("fallback_window_end"))
        window_status = leg.get(
            "fallback_window_status",
            "approximate_reconstruction"
        )
        source_window_type = "fallback"

    if start is not None and end is not None:
        if end < start:
            start, end = end, start

        times_ns = times.astype("datetime64[ns]")
        mask = (times_ns >= start) & (times_ns <= end)

        if np.any(mask):
            selected_indices = np.flatnonzero(mask)
            selected = cache.isel(time=selected_indices)
            # Coverage: how many of the requested calendar days actually have data.
            requested_days = int(
                (end.astype("datetime64[D]") - start.astype("datetime64[D]"))
                / np.timedelta64(1, "D")
            ) + 1
            covered_days = int(
                len(np.unique(times_ns[mask].astype("datetime64[D]")))
            )
            return selected, {
                "requested_days": requested_days,
                "covered_days": covered_days,
                "coverage_fraction": round(
                    covered_days / max(requested_days, 1), 3
                ),
                "window_start": str(start)[:19],
                "window_end": str(end)[:19],
                "window_status": window_status,
                "window_source": source_window_type,
                "requested_window_available": True,
                "selected_time_count": int(len(selected_indices)),
                "selected_first_time": _time_iso(times[selected_indices[0]]),
                "selected_last_time": _time_iso(times[selected_indices[-1]]),
            }

        # The cache does not contain the requested historical window. Pick
        # the nearest snapshot to the midpoint rather than silently using the
        # first cache time.
        midpoint = start + (end - start) / 2
        distance = np.abs(times_ns - midpoint)
        nearest_index = int(np.argmin(distance))
        selected = cache.isel(time=[nearest_index])
        return selected, {
            "window_start": str(start)[:19],
            "window_end": str(end)[:19],
            "window_status": "requested_window_missing_nearest_snapshot_used",
            "window_source": source_window_type,
            "requested_window_available": False,
            "selected_time_count": 1,
            "selected_first_time": _time_iso(times[nearest_index]),
            "selected_last_time": _time_iso(times[nearest_index]),
            "nearest_snapshot_distance_hours": round(
                float(abs(distance[nearest_index]) / np.timedelta64(1, "h")),
                1
            ),
        }

    selected = cache
    return selected, {
        "window_start": None,
        "window_end": None,
        "window_status": "full_cache_used_no_window_configured",
        "window_source": "full_cache",
        "requested_window_available": True,
        "selected_time_count": int(times.size),
        "selected_first_time": _time_iso(times[0]),
        "selected_last_time": _time_iso(times[-1]),
    }


def mask_land_cells(field, cache_window):
    """Set grid cells whose centre is on land to NaN so routing snaps to the sea, not the coast."""
    try:
        from global_land_mask import globe
        lat = np.asarray(cache_window["lat"].values, dtype=float)
        lon = np.asarray(cache_window["lon"].values, dtype=float)
        if lat.shape != field.shape:
            return field
        return np.where(globe.is_land(lat, ((lon + 180.0) % 360.0) - 180.0), np.nan, field)
    except Exception:  # package missing or no lat/lon: keep the unmasked field
        return field


def aggregate_historical_ice(cache_window, aggregation="median"):
    return mask_land_cells(_aggregate_historical_ice(cache_window, aggregation), cache_window)


def _aggregate_historical_ice(cache_window, aggregation="median"):
    """
    Convert a time-varying historical ice field into the static 2-D field used
    by the current graph router. This keeps the router architecture stable
    while making the historical replay date-aware.
    """
    values = np.asarray(cache_window["F17_ICECON"].values, dtype=float)
    if values.ndim == 2:
        return np.array(values, copy=True)
    if values.ndim != 3:
        raise ValueError(
            "F17_ICECON must have dimensions (time, y, x) or (y, x)."
        )

    clean = np.clip(values, 0.0, 1.0)
    agg = str(aggregation or DEFAULT_HISTORICAL_ICE_AGGREGATION).lower()

    if agg == "mean":
        return np.nanmean(clean, axis=0)
    if agg == "median":
        return np.nanmedian(clean, axis=0)
    if agg in {"p75", "75th", "quantile75"}:
        return np.nanquantile(clean, 0.75, axis=0)
    if agg in {"p90", "90th", "quantile90"}:
        return np.nanquantile(clean, 0.90, axis=0)
    if agg == "max":
        return np.nanmax(clean, axis=0)

    raise ValueError(
        f"Unsupported historical ice aggregation '{aggregation}'. "
        "Use mean, median, p75, p90, or max."
    )


def temporal_ice_diagnostics(cache_window, aggregation):
    """Return compact statistics describing the replay time window."""
    values = np.asarray(cache_window["F17_ICECON"].values, dtype=float)
    if values.ndim == 2:
        valid = np.isfinite(values)
        return {
            "aggregation": "single_snapshot",
            "time_step_count": 1,
            "mean_ice_domain": round(float(np.nanmean(values)), 4),
            "ice_domain_std": 0.0,
            "coverage_fraction": round(float(valid.mean()), 4),
        }

    valid = np.isfinite(values)
    return {
        "aggregation": aggregation,
        "time_step_count": int(values.shape[0]),
        "mean_ice_domain": round(float(np.nanmean(values)), 4),
        "ice_domain_std": round(float(np.nanstd(values)), 4),
        "coverage_fraction": round(float(valid.mean()), 4),
    }

leg1_cache = load_leg_cache("leg1_dec2023_combined.nc")

if leg1_cache is not None:
    print(
        f"Offline cache loaded for Leg I: {len(leg1_cache.time)} days, "
        f"{leg1_cache.time.values[0]} to {leg1_cache.time.values[-1]}"
    )
else:
    print("WARNING: No offline cache found for Leg I")


# Full-resolution 2D lat/lon grids (needed for iceberg position lookups)

full_lat_grid, full_lon_grid = np.meshgrid(
    lat_1d,
    lon_1d,
    indexing="ij"
)


# Downsampled grid, used only for route-finding
# (routing doesn't need full satellite resolution)

route_ice_grid = live_ice[::8, ::8]

route_lat_1d = lat_1d[::8]
route_lon_1d = lon_1d[::8]

route_lat_grid, route_lon_grid = np.meshgrid(
    route_lat_1d,
    route_lon_1d,
    indexing="ij"
)


print(f"Route grid downsampled to shape: {route_ice_grid.shape}")
print("Live snapshot loaded. Provenance:", live_provenance)


seaice_model = xgb.XGBRegressor()

seaice_model.load_model(
    os.path.join(
        MODELS_DIR,
        "seaice_forecast_xgb_residual.json"
    )
)


print("All models and data loaded successfully")


# ============================================================
# ROUTE / GENERAL HELPERS
# ============================================================

def great_circle_point(
    start_lat,
    start_lon,
    end_lat,
    end_lon,
    fraction
):
    """Return one point at a fraction along the great-circle arc."""
    phi1, phi2 = radians(start_lat), radians(end_lat)
    lam1, lam2 = radians(start_lon), radians(end_lon)

    sin_half_dlat = sin((phi2 - phi1) / 2.0)
    sin_half_dlon = sin((lam2 - lam1) / 2.0)

    hav = (
        sin_half_dlat ** 2
        + cos(phi1) * cos(phi2) * sin_half_dlon ** 2
    )

    d = 2.0 * atan2(
        sqrt(max(0.0, hav)),
        sqrt(max(0.0, 1.0 - hav))
    )

    if d == 0.0:
        return {
            "lat": float(start_lat),
            "lon": float(start_lon)
        }

    sin_d = sin(d)
    f = min(max(float(fraction), 0.0), 1.0)

    a = sin((1.0 - f) * d) / sin_d
    b = sin(f * d) / sin_d

    x = (
        a * cos(phi1) * cos(lam1)
        + b * cos(phi2) * cos(lam2)
    )
    y = (
        a * cos(phi1) * sin(lam1)
        + b * cos(phi2) * sin(lam2)
    )
    z = a * sin(phi1) + b * sin(phi2)

    return {
        "lat": degrees(atan2(z, sqrt(x * x + y * y))),
        "lon": degrees(atan2(y, x))
    }


def great_circle_waypoints(
    start_lat,
    start_lon,
    end_lat,
    end_lon,
    num_points=20
):
    """Return intermediate points along the great-circle arc."""
    if num_points <= 0:
        return [
            {
                "lat": float(start_lat),
                "lon": float(start_lon)
            },
            {
                "lat": float(end_lat),
                "lon": float(end_lon)
            }
        ]

    points = [
        great_circle_point(
            start_lat,
            start_lon,
            end_lat,
            end_lon,
            i / num_points
        )
        for i in range(num_points + 1)
    ]

    # Preserve the exact requested endpoints rather than tiny floating-point
    # deviations introduced by spherical interpolation.
    points[0] = {
        "lat": float(start_lat),
        "lon": float(start_lon)
    }
    points[-1] = {
        "lat": float(end_lat),
        "lon": float(end_lon)
    }

    return points


def great_circle_boundary_point(
    start_lat,
    start_lon,
    end_lat,
    end_lon,
    boundary_lat=ICE_ZONE_BOUNDARY_LAT
):
    """
    Find the great-circle intersection with a latitude boundary.

    A binary search is used on the spherical interpolation fraction so the
    open-ocean/ice-zone transition does not jump back across the boundary.
    """
    start_lat = float(start_lat)
    end_lat = float(end_lat)
    boundary_lat = float(boundary_lat)

    if abs(start_lat - boundary_lat) < 1e-10:
        return {
            "lat": boundary_lat,
            "lon": float(start_lon)
        }

    if abs(end_lat - boundary_lat) < 1e-10:
        return {
            "lat": boundary_lat,
            "lon": float(end_lon)
        }

    if (start_lat - boundary_lat) * (end_lat - boundary_lat) > 0:
        raise ValueError(
            "The requested segment does not cross the configured ice boundary."
        )

    lo, hi = 0.0, 1.0
    start_above = start_lat > boundary_lat

    for _ in range(60):
        mid = (lo + hi) / 2.0
        p = great_circle_point(
            start_lat,
            start_lon,
            end_lat,
            end_lon,
            mid
        )

        if (p["lat"] > boundary_lat) == start_above:
            lo = mid
        else:
            hi = mid

    intersection = great_circle_point(
        start_lat,
        start_lon,
        end_lat,
        end_lon,
        (lo + hi) / 2.0
    )

    # Clamp the latitude exactly to the requested boundary so downstream
    # routing never produces tiny numerical excursions such as -60.00000001°.
    intersection["lat"] = boundary_lat
    return intersection


def dedupe_waypoints(waypoints, tolerance_nm=0.001):
    """Remove consecutive duplicate/near-duplicate geographic waypoints."""
    if not waypoints:
        return []

    result = [waypoints[0]]

    for point in waypoints[1:]:
        previous = result[-1]
        if haversine_nm(
            previous["lat"],
            previous["lon"],
            point["lat"],
            point["lon"]
        ) > tolerance_nm:
            result.append(point)

    return result


def join_waypoint_segments(*segments):
    """Join route segments without duplicating shared boundary points."""
    combined = []

    for segment in segments:
        if not segment:
            continue

        if not combined:
            combined.extend(segment)
            continue

        if haversine_nm(
            combined[-1]["lat"],
            combined[-1]["lon"],
            segment[0]["lat"],
            segment[0]["lon"]
        ) <= 0.001:
            combined.extend(segment[1:])
        else:
            combined.extend(segment)

    return dedupe_waypoints(combined)


from src.api.voyage_config import STATIONS, LEGS, VESSEL

from math import radians, sin, cos, sqrt, atan2 as _atan2


def haversine_nm(lat1, lon1, lat2, lon2):
    R = 3440.065
    dlat, dlon = radians(lat2 - lat1), radians(lon2 - lon1)
    a = (
        sin(dlat / 2) ** 2
        + cos(radians(lat1))
        * cos(radians(lat2))
        * sin(dlon / 2) ** 2
    )
    return R * 2 * _atan2(sqrt(a), sqrt(max(0.0, 1 - a)))


def path_distance_nm(waypoints):
    total = 0.0

    for i in range(len(waypoints) - 1):
        total += haversine_nm(
            waypoints[i]["lat"],
            waypoints[i]["lon"],
            waypoints[i + 1]["lat"],
            waypoints[i + 1]["lon"]
        )

    return total


# NCPOR's public documentation describes the vessel reaching "off Bharati".
# Its Bharati OMRC tender also documents a ship anchor point near the fuel farm.
# This is treated as a historical anchor-point proxy, not a guaranteed current
# operational berth/anchorage.
ROUTE_POINT_OVERRIDES = {
    "bharati": {
        "lat": -(69.0 + 24.31 / 60.0),
        "lon": 76.0 + 11.84 / 60.0,
        "name": "Bharati historical ship-anchor-point proxy",
        "type": "historical_ship_anchor_proxy",
        "source": "NCPOR Bharati OMRC tender; ship anchor point near fuel farm",
        "source_url": "https://ncpor.res.in/upload/tenders/TD-22062017.PDF"
    }
}


def resolve_route_point(point_key):
    """Resolve a configured station/anchorage to the point used by routing."""
    if point_key in ROUTE_POINT_OVERRIDES:
        point = dict(ROUTE_POINT_OVERRIDES[point_key])
        point["config_key"] = point_key
        return point

    if point_key not in STATIONS:
        raise KeyError(f"Unknown route point: {point_key}")

    point = dict(STATIONS[point_key])
    point["config_key"] = point_key
    point["type"] = point.get("type", "configured_station_or_anchorage")
    return point


# ============================================================
# VESSEL-AWARE FUEL MODEL
# ============================================================
#
# Publicly documented facts used here:
# - Russian Maritime Register lists MV Vasiliy Golovnin as diesel-electric,
#   with machinery shown as 2(5730), length 163.90 m, breadth 22.46 m,
#   DWT 10,700 t, and speed 15.9 kn.
# - NCPOR's bunker tender documents a 1,800 MT MGO bunker stem at Cape Town.
#
# The exact vessel SFOC curve, propulsion-generator efficiency, auxiliary
# hotel load, fuel-tank capacity, onboard fuel at departure, and reserve policy
# are not established here. Those values therefore remain explicit, configurable
# prototype assumptions and must not be presented as certified vessel data.
FUEL_PROFILE = {
    "fuel_type": "MGO",
    "documented_bunker_stem_mt": 1800.0,
    "fuel_capacity_mt": None,
    "current_fuel_mt": None,
    "minimum_reserve_mt": None,

    # Public-register machinery interpretation for the prototype:
    # 2 x 5,730 kW = 11,460 kW total rated machinery power.
    "rated_engine_power_kw": 11460.0,

    # Optional observed heavy-ice operating speed from voyage records.
    # This is exposed as a configurable cap; the threshold for applying the
    # cap remains an explicit prototype assumption below.
    "heavy_ice_speed_knots": 5.0,
    "heavy_ice_concentration_threshold": 0.90,

    # Prototype assumptions — replace with vessel/operator data when available.
    "sfoc_g_per_kwh": 195.0,
    "cruise_load_fraction": 0.82,
    "max_engine_load_fraction": 0.95,
    "hotel_load_kw": 500.0,
    "propulsion_efficiency": 0.92,

    # Ice increases propulsion power demand. The coefficient is transparent
    # and configurable; it is not a certified resistance calculation.
    "ice_power_coefficient": 1.8,
    "reference_ice_thickness_m": 1.2,

    "model_name": "Vessel-aware propulsion energy prototype v2.1",
    "assumption_status": (
        "Rated machinery power is public-register based; SFOC, hotel load, "
        "efficiency, ice-power coefficient and fuel-capacity fields are "
        "prototype assumptions or unknown."
    )
}


def get_fuel_profile():
    """Merge optional vessel overrides from voyage_config with FUEL_PROFILE."""
    profile = dict(FUEL_PROFILE)

    key_map = {
        "engine_power_kw": "rated_engine_power_kw",
        "sfoc_g_per_kwh": "sfoc_g_per_kwh",
        "cruise_load_fraction": "cruise_load_fraction",
        "hotel_load_kw": "hotel_load_kw",
        "propulsion_efficiency": "propulsion_efficiency",
        "fuel_capacity_mt": "fuel_capacity_mt",
        "current_fuel_mt": "current_fuel_mt",
        "minimum_reserve_mt": "minimum_reserve_mt",
        "heavy_ice_speed_knots": "heavy_ice_speed_knots",
    }

    for vessel_key, profile_key in key_map.items():
        if vessel_key in VESSEL and VESSEL[vessel_key] is not None:
            profile[profile_key] = float(VESSEL[vessel_key])

    return profile


def fuel_feasibility(estimated_fuel_tonnes):
    """
    Assess fuel feasibility only when actual capacity/onboard-fuel/reserve
    values are configured. Never infer tank capacity from a bunker stem.
    """
    profile = get_fuel_profile()

    capacity = profile.get("fuel_capacity_mt")
    current = profile.get("current_fuel_mt")
    reserve = profile.get("minimum_reserve_mt")

    if current is None and capacity is not None:
        current = capacity

    if current is None or reserve is None:
        return {
            "status": "not_evaluable",
            "reason": (
                "Current onboard fuel and minimum reserve are not configured. "
                "The documented 1,800 MT Cape Town bunker stem is not treated "
                "as vessel tank capacity."
            )
        }

    remaining = current - estimated_fuel_tonnes
    reserve_margin = remaining - reserve

    return {
        "status": (
            "feasible"
            if reserve_margin >= 0.0
            else "insufficient_reserve"
        ),
        "starting_fuel_mt": round(float(current), 1),
        "estimated_consumption_mt": round(
            float(estimated_fuel_tonnes), 1
        ),
        "estimated_remaining_fuel_mt": round(
            float(remaining), 1
        ),
        "minimum_reserve_mt": round(
            float(reserve), 1
        ),
        "reserve_margin_mt": round(
            float(reserve_margin), 1
        )
    }


def _ice_power_factor(avg_ice, avg_ice_thickness_m, profile):
    """
    Transparent prototype ice-power multiplier.

    The current route grid supplies sea-ice concentration. When a measured
    ice-thickness field is unavailable, the caller's explicit thickness
    assumption is used.
    """
    ice = max(0.0, min(float(avg_ice), 1.0))
    thickness = max(0.0, float(avg_ice_thickness_m))

    reference = max(
        float(profile["reference_ice_thickness_m"]),
        0.1
    )

    thickness_ratio_sq = (
        thickness / reference
    ) ** 2

    factor = 1.0 + (
        float(profile["ice_power_coefficient"])
        * ice
        * thickness_ratio_sq
    )

    return max(1.0, float(factor))


def lindqvist_speed_penalty(
    ice_concentration,
    ice_thickness_m,
    vessel_beam_m
):
    """
    Simplified, Lindqvist-inspired ice resistance approximation.
    NOT the full published Lindqvist (1989) formula.

    This retains the project's existing transparent prototype relationship
    between concentration, assumed thickness, and vessel beam.
    """
    ice_concentration = max(
        0.0,
        min(float(ice_concentration), 1.0)
    )
    ice_thickness_m = max(
        0.0,
        float(ice_thickness_m)
    )
    vessel_beam_m = max(
        1.0,
        float(vessel_beam_m)
    )

    if ice_concentration <= 0.0:
        return 1.0

    resistance_factor = (
        (ice_thickness_m ** 2)
        * (vessel_beam_m / 20.0)
        * ice_concentration
    )

    speed_penalty = 1.0 / (
        1.0 + resistance_factor * 2.0
    )

    return max(
        min(float(speed_penalty), 1.0),
        0.05
    )


def estimate_fuel_and_time(
    distance_nm,
    avg_ice,
    avg_ice_thickness_m=1.2,
    base_speed_knots=None
):
    """
    Vessel-aware fuel and time estimate.

    Model:
      ice-related attainable speed
        -> cubic speed/power relationship
        -> ice power multiplier
        -> propulsion + hotel electrical demand
        -> SFOC
        -> fuel tonnes.

    This is a transparent prototype engineering model, not a certified voyage
    consumption calculation.
    """
    profile = get_fuel_profile()

    if base_speed_knots is None:
        base_speed_knots = float(
            VESSEL.get(
                "open_water_speed_knots",
                14.5
            )
        )

    base_speed_knots = max(
        2.0,
        min(
            float(base_speed_knots),
            float(
                VESSEL.get(
                    "maximum_speed_knots",
                    base_speed_knots
                )
            )
        )
    )

    # Burden-based speed (same model as the v0.3 core): speed falls linearly
    # from open-water speed to heavy-ice speed as ice burden goes 0 -> 1.
    _thr = float(profile.get("heavy_ice_concentration_threshold", 0.90))
    _v_heavy = float(profile.get("heavy_ice_speed_knots") or 5.0)
    _eff = max(0.0, min(float(avg_ice), 1.0)) * (float(avg_ice_thickness_m) / 1.2)
    ice_burden = min(1.0, (_eff / _thr) ** 2)
    attainable_speed_knots = max(
        2.0,
        base_speed_knots - (base_speed_knots - min(_v_heavy, base_speed_knots)) * ice_burden
    )
    speed_penalty = attainable_speed_knots / base_speed_knots

    heavy_ice_threshold = float(
        profile.get(
            "heavy_ice_concentration_threshold",
            0.90
        )
    )
    heavy_ice_speed = profile.get(
        "heavy_ice_speed_knots"
    )

    heavy_ice_cap_applied = False

    if (
        heavy_ice_speed is not None
        and float(avg_ice) >= heavy_ice_threshold
    ):
        attainable_speed_knots = min(
            attainable_speed_knots,
            float(heavy_ice_speed)
        )
        heavy_ice_cap_applied = True

    time_hours = (
        float(distance_nm) / attainable_speed_knots
        if distance_nm > 0
        else 0.0
    )

    # First-order cubic relation between speed and propulsion demand.
    speed_fraction = max(
        0.20,
        min(
            1.0,
            attainable_speed_knots / base_speed_knots
        )
    )
    speed_power_fraction = speed_fraction ** 3

    ice_factor = _ice_power_factor(
        avg_ice,
        avg_ice_thickness_m,
        profile
    )

    # FIX: a ship slowed by ice is resistance-limited, so engine load RISES
    # with ice (cruise -> max load as speed drops). The old cubic term made
    # heavy ice cheaper per nm than open water.
    _cruise = float(profile["cruise_load_fraction"])
    _max = float(profile["max_engine_load_fraction"])
    propulsion_load_fraction = _cruise + (_max - _cruise) * ice_burden

    propulsion_load_fraction = max(
        0.15,
        min(
            float(profile["max_engine_load_fraction"]),
            propulsion_load_fraction
        )
    )

    rated_power_kw = float(
        profile["rated_engine_power_kw"]
    )

    propulsion_power_kw = (
        rated_power_kw
        * propulsion_load_fraction
    )

    propulsion_efficiency = max(
        0.50,
        min(
            1.0,
            float(profile["propulsion_efficiency"])
        )
    )

    hotel_load_kw = max(
        0.0,
        float(profile["hotel_load_kw"])
    )

    total_fuel_energy_input_kw = (
        propulsion_power_kw / propulsion_efficiency
        + hotel_load_kw
    )

    sfoc_g_per_kwh = max(
        100.0,
        float(profile["sfoc_g_per_kwh"])
    )

    fuel_rate_tonnes_per_hour = (
        total_fuel_energy_input_kw
        * sfoc_g_per_kwh
        / 1_000_000.0
    )

    fuel_tonnes = (
        fuel_rate_tonnes_per_hour
        * time_hours
    )

    return {
        "time_hours": round(time_hours, 1),
        "fuel_tonnes": round(fuel_tonnes, 1),
        "fuel_rate_tph": round(
            fuel_rate_tonnes_per_hour,
            3
        ),
        "attainable_speed_knots": round(
            attainable_speed_knots,
            2
        ),
        "speed_penalty": round(
            float(speed_penalty),
            4
        ),
        "heavy_ice_speed_knots": (
            round(float(heavy_ice_speed), 2)
            if heavy_ice_speed is not None
            else None
        ),
        "heavy_ice_cap_applied": heavy_ice_cap_applied,
        "rated_engine_power_kw": round(
            rated_power_kw,
            1
        ),
        "estimated_propulsion_power_kw": round(
            propulsion_power_kw,
            1
        ),
        "estimated_engine_load_fraction": round(
            propulsion_load_fraction,
            3
        ),
        "hotel_load_kw": round(
            hotel_load_kw,
            1
        ),
        "estimated_sfc_g_per_kwh": round(
            sfoc_g_per_kwh,
            1
        ),
        "ice_power_factor": round(
            ice_factor,
            3
        ),
        "fuel_type": profile["fuel_type"],
        "fuel_model": profile["model_name"],
        "fuel_assumption_status": profile["assumption_status"],
        "fuel_feasibility": fuel_feasibility(
            fuel_tonnes
        )
    }

# --- Route optimization helpers ---

NAVIGABLE_ICE_LIMIT = 0.80

# Hazard layer (icebergs, gale cells) used by /voyage/replan. Prototype values:
# cells at or above HAZARD_BLOCK are removed from the graph; below it, the
# hazard value adds HAZARD_WEIGHT x distance to the edge cost.
HAZARD_BLOCK = 5.0
HAZARD_WEIGHT = 6.0

# Multiple penalties create candidate corridors. These are candidate-generation
# parameters, not "official" route modes and not regulatory limits.
ROUTE_ICE_PENALTIES = [0, 1, 2, 4, 8, 16, 32, 64]

# A candidate is considered Pareto-optimal when no other feasible candidate is
# at least as good on all tracked cost dimensions and strictly better on one.
PARETO_METRICS = (
    "distance_nm",
    "time_hours",
    "fuel_tonnes",
    "integrated_ice_risk",
    "max_ice_on_route",
    "high_ice_distance_nm",
    "hazard_exposure_nm",
)


def is_navigable(
    risk_grid,
    r,
    c,
    lat_grid_2d=None,
    enforce_ice_zone=False
):
    val = risk_grid[r, c]

    if not np.isfinite(val) or val >= NAVIGABLE_ICE_LIMIT:
        return False

    if enforce_ice_zone and lat_grid_2d is not None:
        # Small numerical tolerance keeps the exact -60° boundary usable
        # while preventing the ice-grid path from bouncing back north.
        if float(lat_grid_2d[r, c]) > ICE_ZONE_BOUNDARY_LAT + 1e-6:
            return False

    return True


def step_distance_nm(lat1, lon1, lat2, lon2):
    return haversine_nm(lat1, lon1, lat2, lon2)


# Land check for grid edges (pip install global-land-mask). Without that package the
# router still works but does not check the coastline, and says so in plan warnings.
# shortcut: GLOBE ~1 km land mask counts ice shelves as land; upgrade to a charted coastline.
_NEIGHBORS8 = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]
_LAND_EDGE_CACHE = {}


def land_edge_flags(lat2d, lon2d, samples=8):
    """flags[(dr, dc)][r, c] is True when the straight edge from cell (r, c) to (r+dr, c+dc) touches land."""
    try:
        from global_land_mask import globe
    except ImportError:
        return None
    lat2d = np.asarray(lat2d, dtype=float)
    lon2d = np.asarray(lon2d, dtype=float)
    key = (lat2d.shape, round(float(np.nansum(lat2d)), 3), round(float(np.nansum(lon2d)), 3))
    if key in _LAND_EDGE_CACHE:
        return _LAND_EDGE_CACHE[key]
    rows, cols = lat2d.shape
    t = np.linspace(0.0, 1.0, samples)[:, None, None]
    flags = {}
    for dr, dc in _NEIGHBORS8:
        ar = slice(max(0, -dr), rows - max(0, dr))
        ac = slice(max(0, -dc), cols - max(0, dc))
        br = slice(ar.start + dr, ar.stop + dr)
        bc = slice(ac.start + dc, ac.stop + dc)
        la, lb = lat2d[ar, ac], lat2d[br, bc]
        oa, ob = lon2d[ar, ac], lon2d[br, bc]
        dlon = ((ob - oa + 180.0) % 360.0) - 180.0
        lat_s = la + t * (lb - la)
        lon_s = ((oa + t * dlon + 180.0) % 360.0) - 180.0
        ok = np.isfinite(lat_s) & np.isfinite(lon_s)
        land = np.zeros(lat_s.shape, dtype=bool)
        land[ok] = globe.is_land(lat_s[ok], lon_s[ok])
        full = np.zeros((rows, cols), dtype=bool)
        full[ar, ac] = land.any(axis=0)
        flags[(dr, dc)] = full
    _LAND_EDGE_CACHE[key] = flags
    return flags


def build_route_graph(
    risk_grid,
    lat_grid_2d,
    lon_grid_2d,
    ice_penalty,
    hazard_grid=None
):
    """
    Build a navigation graph restricted to the Antarctic ice-routing zone.

    The edge cost uses true geographic segment distance and a concentration
    penalty. Nodes north of the configured -60° boundary are excluded so an
    ice-zone route cannot bounce back into open ocean.
    """
    G = nx.Graph()
    rows, cols = risk_grid.shape

    if hazard_grid is not None:
        # Blocked hazard cells (iceberg core) become non-navigable (NaN).
        risk_grid = np.where(
            hazard_grid >= HAZARD_BLOCK, np.nan, risk_grid
        )

    neighbors = _NEIGHBORS8
    land_flags = land_edge_flags(lat_grid_2d, lon_grid_2d)

    for r in range(rows):
        for c in range(cols):
            if not is_navigable(
                risk_grid,
                r,
                c,
                lat_grid_2d=lat_grid_2d,
                enforce_ice_zone=True
            ):
                continue

            for dr, dc in neighbors:
                nr, nc = r + dr, c + dc

                if land_flags is not None and land_flags[(dr, dc)][r, c]:
                    continue

                if not (
                    0 <= nr < rows
                    and 0 <= nc < cols
                ):
                    continue

                if not is_navigable(
                    risk_grid,
                    nr,
                    nc,
                    lat_grid_2d=lat_grid_2d,
                    enforce_ice_zone=True
                ):
                    continue

                distance_nm = step_distance_nm(
                    float(lat_grid_2d[r, c]),
                    float(lon_grid_2d[r, c]),
                    float(lat_grid_2d[nr, nc]),
                    float(lon_grid_2d[nr, nc])
                )

                ice_a = float(risk_grid[r, c])
                ice_b = float(risk_grid[nr, nc])
                edge_ice = max(ice_a, ice_b)

                edge_hazard = 0.0

                if hazard_grid is not None:
                    edge_hazard = float(
                        min(
                            max(
                                hazard_grid[r, c],
                                hazard_grid[nr, nc]
                            ),
                            2.0
                        )
                    )

                cost = distance_nm * (
                    1.0
                    + ice_penalty * (edge_ice ** 2)
                    + HAZARD_WEIGHT * edge_hazard
                )

                G.add_edge(
                    (r, c),
                    (nr, nc),
                    weight=float(cost),
                    distance_nm=float(distance_nm),
                    ice=float(edge_ice),
                    hazard=edge_hazard
                )

    return G


def latlon_to_cell(
    lat,
    lon,
    risk_grid,
    lat_grid_2d,
    lon_grid_2d,
    max_search_cells=5000,
    enforce_ice_zone=True
):
    """
    Snap to the nearest navigable grid cell using true great-circle distance.

    This replaces degree-space Euclidean snapping, which can distort distance
    near Antarctica and can select a poor endpoint.
    """
    lat = float(lat)
    lon = float(lon)

    lat_r = np.radians(lat_grid_2d)
    lon_r = np.radians(lon_grid_2d)
    target_lat_r = np.radians(lat)
    target_lon_r = np.radians(lon)

    dlat = lat_r - target_lat_r
    dlon = lon_r - target_lon_r

    a = (
        np.sin(dlat / 2.0) ** 2
        + np.cos(target_lat_r)
        * np.cos(lat_r)
        * np.sin(dlon / 2.0) ** 2
    )

    dist_nm_grid = 2.0 * 3440.065 * np.arcsin(
        np.sqrt(np.clip(a, 0.0, 1.0))
    )

    valid = (
        np.isfinite(risk_grid)
        & (risk_grid < NAVIGABLE_ICE_LIMIT)
    )

    if enforce_ice_zone:
        valid &= (
            lat_grid_2d <= ICE_ZONE_BOUNDARY_LAT + 1e-6
        )

    dist_nm_grid = np.where(
        valid,
        dist_nm_grid,
        np.inf
    )

    flat_order = np.argsort(
        dist_nm_grid.ravel()
    )

    checked = 0

    for idx in flat_order:
        if checked >= max_search_cells:
            break

        distance_nm = dist_nm_grid.ravel()[idx]

        if not np.isfinite(distance_nm):
            break

        r, c = np.unravel_index(
            idx,
            dist_nm_grid.shape
        )

        return int(r), int(c), float(distance_nm)

    raise ValueError(
        "No navigable cell found near this location "
        "within the configured search range."
    )


def evaluate_path(
    path,
    graph,
    risk_grid,
    lat_grid_2d,
    lon_grid_2d,
    start_lat,
    start_lon,
    end_lat,
    end_lon
):
    """
    Evaluate the complete ice-zone route geometry.

    The exact requested start/end coordinates are included in the returned
    route. Snap connectors are therefore counted in distance, time, and fuel,
    preventing component totals from silently using different geometries.
    """
    if not path:
        raise ValueError("Cannot evaluate an empty route path.")

    cell_waypoints = [
        {
            "lat": float(lat_grid_2d[r, c]),
            "lon": float(lon_grid_2d[r, c])
        }
        for r, c in path
    ]

    waypoints = join_waypoint_segments(
        [
            {
                "lat": float(start_lat),
                "lon": float(start_lon)
            }
        ],
        cell_waypoints,
        [
            {
                "lat": float(end_lat),
                "lon": float(end_lon)
            }
        ]
    )

    distance_nm = 0.0
    integrated_ice_risk = 0.0
    ice_distance_nm = 0.0
    high_ice_distance_nm = 0.0
    segment_ices = []

    # Start connector: use the first navigable cell's ice value.
    first_r, first_c = path[0]

    if len(waypoints) >= 2:
        connector_nm = haversine_nm(
            float(start_lat),
            float(start_lon),
            float(lat_grid_2d[first_r, first_c]),
            float(lon_grid_2d[first_r, first_c])
        )

        if connector_nm > 0.0:
            connector_ice = float(
                risk_grid[first_r, first_c]
            )

            distance_nm += connector_nm
            integrated_ice_risk += connector_ice * connector_nm
            segment_ices.append(connector_ice)

            if connector_ice > 0:
                ice_distance_nm += connector_nm

            if connector_ice >= 0.70:
                high_ice_distance_nm += connector_nm

    # Graph segments.
    for i in range(len(path) - 1):
        a = path[i]
        b = path[i + 1]
        edge = graph[a][b]

        d_nm = float(edge["distance_nm"])
        ice = float(edge["ice"])

        distance_nm += d_nm
        integrated_ice_risk += ice * d_nm
        segment_ices.append(ice)

        if ice > 0:
            ice_distance_nm += d_nm

        if ice >= 0.70:
            high_ice_distance_nm += d_nm

    # End connector: use the final navigable cell's ice value.
    last_r, last_c = path[-1]

    end_connector_nm = haversine_nm(
        float(lat_grid_2d[last_r, last_c]),
        float(lon_grid_2d[last_r, last_c]),
        float(end_lat),
        float(end_lon)
    )

    if end_connector_nm > 0.0:
        connector_ice = float(
            risk_grid[last_r, last_c]
        )

        distance_nm += end_connector_nm
        integrated_ice_risk += connector_ice * end_connector_nm
        segment_ices.append(connector_ice)

        if connector_ice > 0:
            ice_distance_nm += end_connector_nm

        if connector_ice >= 0.70:
            high_ice_distance_nm += end_connector_nm

    hazard_exposure_nm = sum(
        float(graph[path[i]][path[i + 1]].get("hazard", 0.0))
        * float(graph[path[i]][path[i + 1]]["distance_nm"])
        for i in range(len(path) - 1)
    )

    mean_ice = (
        integrated_ice_risk / distance_nm
        if distance_nm > 0
        else 0.0
    )

    max_ice = (
        max(segment_ices)
        if segment_ices
        else 0.0
    )

    fuel_time = estimate_fuel_and_time(
        distance_nm,
        mean_ice
    )

    metrics_out = {
        "distance_nm": round(distance_nm, 1),
        "ice_route_distance_nm": round(distance_nm, 1),
        "time_hours": fuel_time["time_hours"],
        "fuel_tonnes": fuel_time["fuel_tonnes"],
        "fuel_rate_tph": fuel_time["fuel_rate_tph"],
        "attainable_speed_knots": fuel_time["attainable_speed_knots"],
        "estimated_propulsion_power_kw": fuel_time[
            "estimated_propulsion_power_kw"
        ],
        "estimated_engine_load_fraction": fuel_time[
            "estimated_engine_load_fraction"
        ],
        "estimated_sfc_g_per_kwh": fuel_time[
            "estimated_sfc_g_per_kwh"
        ],
        "ice_power_factor": fuel_time["ice_power_factor"],
        "fuel_type": fuel_time["fuel_type"],
        "fuel_model": fuel_time["fuel_model"],
        "fuel_feasibility": fuel_time["fuel_feasibility"],
        "mean_ice_on_route": round(float(mean_ice), 3),
        "max_ice_on_route": round(float(max_ice), 3),
        "high_ice_distance_nm": round(high_ice_distance_nm, 1),
        "hazard_exposure_nm": round(hazard_exposure_nm, 1),
        "integrated_ice_risk": round(integrated_ice_risk, 2),
        "ice_zone_distance_nm": round(ice_distance_nm, 1),
        "start_connector_distance_nm": round(
            haversine_nm(
                start_lat,
                start_lon,
                float(lat_grid_2d[first_r, first_c]),
                float(lon_grid_2d[first_r, first_c])
            ),
            2
        ),
        "end_connector_distance_nm": round(
            end_connector_nm,
            2
        ),
        "fuel_model": (
            "Vessel-aware prototype energy estimate; not engine/SFC-certified."
        )
    }

    return waypoints, metrics_out


def _candidate_signature(path):
    """Compact signature used to remove duplicate corridors."""
    if not path:
        return ()

    stride = max(
        1,
        len(path) // 40
    )

    return tuple(path[::stride])


def generate_candidate_paths(
    risk_grid,
    lat_grid_2d,
    lon_grid_2d,
    start_lat,
    start_lon,
    end_lat,
    end_lon,
    hazard_grid=None
):
    """
    Generate multiple feasible corridors using several risk penalties.

    Candidate generation and candidate evaluation are deliberately separated:
    no route receives a "safest/fastest/fuel" label until all candidates have
    been measured on the same route metrics.
    """
    start_r, start_c, start_snap_nm = latlon_to_cell(
        start_lat,
        start_lon,
        risk_grid,
        lat_grid_2d,
        lon_grid_2d,
        enforce_ice_zone=True
    )

    end_r, end_c, end_snap_nm = latlon_to_cell(
        end_lat,
        end_lon,
        risk_grid,
        lat_grid_2d,
        lon_grid_2d,
        enforce_ice_zone=True
    )

    start_cell = (start_r, start_c)
    end_cell = (end_r, end_c)

    candidates = []
    seen = set()

    for ice_penalty in ROUTE_ICE_PENALTIES:
        G = build_route_graph(
            risk_grid,
            lat_grid_2d,
            lon_grid_2d,
            ice_penalty,
            hazard_grid=hazard_grid
        )

        try:
            path = nx.shortest_path(
                G,
                source=start_cell,
                target=end_cell,
                weight="weight"
            )
        except (
            nx.NetworkXNoPath,
            nx.NodeNotFound
        ):
            continue

        sig = _candidate_signature(path)

        if sig in seen:
            continue

        seen.add(sig)

        waypoints, route_metrics = evaluate_path(
            path,
            G,
            risk_grid,
            lat_grid_2d,
            lon_grid_2d,
            start_lat,
            start_lon,
            end_lat,
            end_lon
        )

        route_metrics[
            "ice_penalty_used_for_candidate"
        ] = ice_penalty

        candidates.append({
            "path": path,
            "waypoints": waypoints,
            "metrics": route_metrics,
            "graph": G
        })

    if not candidates:
        raise ValueError(
            "No feasible corridor exists between the requested points "
            "under the current navigability and ice-zone constraints."
        )

    return (
        candidates,
        start_cell,
        end_cell,
        start_snap_nm,
        end_snap_nm
    )


def dominates(candidate_a, candidate_b):
    """
    Return True when candidate_a is no worse than candidate_b on every
    tracked metric and strictly better on at least one.
    """
    a = candidate_a["metrics"]
    b = candidate_b["metrics"]

    no_worse = all(
        a[key] <= b[key] + 1e-9
        for key in PARETO_METRICS
    )

    strictly_better = any(
        a[key] < b[key] - 1e-9
        for key in PARETO_METRICS
    )

    return no_worse and strictly_better


def pareto_front(candidates):
    """Return the non-dominated feasible candidate corridors."""
    front = []

    for candidate in candidates:
        if any(
            dominates(other, candidate)
            for other in candidates
            if other is not candidate
        ):
            continue

        front.append(candidate)

    return front


def normalized_balanced_score(candidate, candidates):
    """
    Calculate an equal-weight normalized score across the Pareto set.

    Lower is better. This is a presentation/selection aid, not a physical
    law and not a claimed operational policy.
    """
    if len(candidates) == 1:
        return 0.0

    values = {
        key: np.array(
            [c["metrics"][key] for c in candidates],
            dtype=float
        )
        for key in PARETO_METRICS
    }

    candidate_metrics = candidate["metrics"]
    score = 0.0

    for key, arr in values.items():
        minimum = float(np.min(arr))
        maximum = float(np.max(arr))

        if maximum - minimum <= 1e-12:
            normalized = 0.0
        else:
            normalized = (
                candidate_metrics[key] - minimum
            ) / (
                maximum - minimum
            )

        score += normalized

    return float(score / len(PARETO_METRICS))


def _normalized_metric_map(candidates):
    """Return min-max normalized Pareto metrics for role assignment."""
    metrics = list(PARETO_METRICS)

    arrays = {
        key: np.asarray(
            [float(c["metrics"][key]) for c in candidates],
            dtype=float
        )
        for key in metrics
    }

    normalized = {}

    for idx, candidate in enumerate(candidates):
        normalized[idx] = {}

        for key in metrics:
            values = arrays[key]
            value = float(candidate["metrics"][key])
            lo = float(np.min(values))
            hi = float(np.max(values))

            if hi - lo <= 1e-12:
                normalized[idx][key] = 0.0
            else:
                normalized[idx][key] = (
                    value - lo
                ) / (
                    hi - lo
                )

    return normalized


def choose_route_variants(candidates):
    """
    Select distinct route variants from the Pareto frontier.

    A candidate can be assigned to only one displayed route mode when enough
    geometrically distinct Pareto routes exist. This prevents the same route
    from being shown simultaneously as Safest, Fastest, Fuel-efficient, and
    Balanced.

    The assignment is solved jointly across all requested modes instead of
    greedily selecting one metric at a time. If fewer distinct Pareto routes
    exist than requested modes, remaining modes may reuse a route, but that
    reuse is explicitly reported.
    """
    front = pareto_front(candidates)

    if not front:
        front = list(candidates)

    # Group exact/near-exact route signatures so two internal graph candidates
    # with the same geometry cannot masquerade as separate displayed routes.
    representative_by_signature = {}

    for candidate in front:
        signature = _candidate_signature(candidate["path"])

        if signature not in representative_by_signature:
            representative_by_signature[signature] = candidate
            continue

        # Keep the candidate with the better raw score across the principal
        # metrics when two internal candidates have the same route geometry.
        current = representative_by_signature[signature]

        current_key = (
            float(current["metrics"]["integrated_ice_risk"]),
            float(current["metrics"]["time_hours"]),
            float(current["metrics"]["fuel_tonnes"]),
            float(current["metrics"]["distance_nm"])
        )
        new_key = (
            float(candidate["metrics"]["integrated_ice_risk"]),
            float(candidate["metrics"]["time_hours"]),
            float(candidate["metrics"]["fuel_tonnes"]),
            float(candidate["metrics"]["distance_nm"])
        )

        if new_key < current_key:
            representative_by_signature[signature] = candidate

    distinct_front = list(
        representative_by_signature.values()
    )

    # Preserve deterministic ordering.
    distinct_front.sort(
        key=lambda x: (
            float(x["metrics"]["integrated_ice_risk"]),
            float(x["metrics"]["time_hours"]),
            float(x["metrics"]["fuel_tonnes"]),
            float(x["metrics"]["distance_nm"])
        )
    )

    normalized = _normalized_metric_map(
        distinct_front
    )

    def role_score(index, role):
        n = normalized[index]

        if role == "safest":
            return (
                0.70 * n["integrated_ice_risk"]
                + 0.15 * n["max_ice_on_route"]
                + 0.10 * n["high_ice_distance_nm"]
                + 0.05 * n["time_hours"]
            )

        if role == "fastest":
            return (
                0.70 * n["time_hours"]
                + 0.15 * n["distance_nm"]
                + 0.10 * n["fuel_tonnes"]
                + 0.05 * n["integrated_ice_risk"]
            )

        if role == "fuel_efficient":
            return (
                0.70 * n["fuel_tonnes"]
                + 0.15 * n["time_hours"]
                + 0.10 * n["distance_nm"]
                + 0.05 * n["integrated_ice_risk"]
            )

        # Balanced.
        return float(
            np.mean([
                n["distance_nm"],
                n["time_hours"],
                n["fuel_tonnes"],
                n["integrated_ice_risk"]
            ])
        )

    roles = (
        "safest",
        "fastest",
        "fuel_efficient",
        "balanced"
    )

    assignment = {}
    assignment_objective = None
    reuse_required = False

    count = len(distinct_front)

    if count >= len(roles):
        # Exhaustive assignment is tiny for the project-sized candidate set
        # (normally <= 8 routes) and guarantees joint optimization.
        best_total = float("inf")
        best_perm = None

        for perm in itertools.permutations(
            range(count),
            len(roles)
        ):
            total = sum(
                role_score(index, role)
                for role, index in zip(roles, perm)
            )

            if total < best_total:
                best_total = total
                best_perm = perm

        assignment = {
            role: index
            for role, index in zip(roles, best_perm)
        }
        assignment_objective = float(best_total)

    elif count > 0:
        # Use every distinct route once before allowing any reuse.
        ranked_roles = {
            role: sorted(
                range(count),
                key=lambda i: role_score(i, role)
            )
            for role in roles
        }

        used = set()

        # Prioritize role specificity so the most important metric gets the
        # first opportunity to claim an unused route.
        role_order = (
            "safest",
            "fastest",
            "fuel_efficient",
            "balanced"
        )

        for role in role_order:
            available = [
                i for i in ranked_roles[role]
                if i not in used
            ]

            if available:
                assignment[role] = available[0]
                used.add(available[0])
            else:
                # Reuse is explicitly marked below.
                assignment[role] = ranked_roles[role][0]
                reuse_required = True

        assignment_objective = float(
            sum(
                role_score(
                    assignment[role],
                    role
                )
                for role in roles
            )
        )

    if not assignment:
        raise ValueError(
            "No feasible Pareto route is available for variant selection."
        )

    # These are role-oriented labels. Because displayed routes are required
    # to remain geometrically distinct, a role is not necessarily the absolute
    # raw-metric winner when that winner has already been assigned elsewhere.
    selection_basis = {
        "safest": (
            "Safety-oriented distinct assignment with the strongest "
            "ice-risk profile among the available Pareto alternatives."
        ),
        "fastest": (
            "Time-oriented distinct assignment with the strongest "
            "travel-time profile among the available unused Pareto alternatives."
        ),
        "fuel_efficient": (
            "Fuel-oriented distinct assignment with the strongest "
            "estimated-fuel profile among the available unused Pareto alternatives."
        ),
        "balanced": (
            "Balanced distinct assignment minimizing normalized distance, "
            "time, estimated fuel, and integrated ice risk."
        )
    }

    results = {}

    for role in roles:
        candidate = distinct_front[
            assignment[role]
        ]

        m = dict(candidate["metrics"])

        m["display_name"] = {
            "safest": "Safety-oriented",
            "fastest": "Time-oriented",
            "fuel_efficient": "Fuel-oriented",
            "balanced": "Balanced"
        }[role]

        m["selection_basis"] = selection_basis[role]

        # Report the candidate's objective metrics honestly. These positions
        # describe where the selected route sits among the Pareto set; they do
        # not claim that every role is the absolute global minimum.
        role_metric_key = {
            "safest": "integrated_ice_risk",
            "fastest": "time_hours",
            "fuel_efficient": "fuel_tonnes",
            "balanced": None
        }[role]

        if role_metric_key is not None:
            ordered = sorted(
                range(len(distinct_front)),
                key=lambda i: float(
                    distinct_front[i]["metrics"][role_metric_key]
                )
            )
            selected_index = assignment[role]

            m["raw_metric_rank_among_pareto"] = (
                ordered.index(selected_index) + 1
            )
            m["raw_metric_population_size"] = len(
                distinct_front
            )

        m["pareto_optimal"] = any(
            candidate is item
            for item in front
        )
        m["selected_distinct_route"] = True

        if reuse_required:
            # This flag is refined below after comparing route signatures.
            m["route_reused_for_variant"] = False

        results[role] = {
            "waypoints": candidate["waypoints"],
            "metrics": m
        }

    # Determine exactly whether any displayed modes share the same geometry.
    displayed_signatures = {}

    for role, index in assignment.items():
        signature = _candidate_signature(
            distinct_front[index]["path"]
        )

        displayed_signatures.setdefault(
            signature,
            []
        ).append(role)

    selected_distinct_count = len(
        displayed_signatures
    )

    if selected_distinct_count < len(roles):
        for modes in displayed_signatures.values():
            if len(modes) > 1:
                for role in modes:
                    results[role]["metrics"][
                        "selected_distinct_route"
                    ] = False
                    results[role]["metrics"][
                        "route_reused_for_variant"
                    ] = True

    unique_candidate_count = len(
        representative_by_signature
    )

    pareto_route_count = len(
        distinct_front
    )

    return (
        results,
        unique_candidate_count,
        pareto_route_count,
        selected_distinct_count,
        assignment_objective
    )

def plan_leg_variants(
    risk_grid,
    lat_grid_2d,
    lon_grid_2d,
    start_lat,
    start_lon,
    end_lat,
    end_lon,
    hazard_grid=None
):
    (
        candidates,
        start_cell,
        end_cell,
        start_snap_nm,
        end_snap_nm
    ) = generate_candidate_paths(
        risk_grid,
        lat_grid_2d,
        lon_grid_2d,
        start_lat,
        start_lon,
        end_lat,
        end_lon,
        hazard_grid=hazard_grid
    )

    (
        results,
        unique_route_count,
        pareto_route_count,
        selected_distinct_route_count,
        assignment_objective
    ) = choose_route_variants(candidates)

    start_snapped_point = {
        "lat": float(lat_grid_2d[start_cell[0], start_cell[1]]),
        "lon": float(lon_grid_2d[start_cell[0], start_cell[1]])
    }
    end_snapped_point = {
        "lat": float(lat_grid_2d[end_cell[0], end_cell[1]]),
        "lon": float(lon_grid_2d[end_cell[0], end_cell[1]])
    }

    return {
        "routes": results,
        "candidate_count": len(candidates),
        "unique_corridor_count": unique_route_count,
        "pareto_route_count": pareto_route_count,
        "selected_distinct_route_count": selected_distinct_route_count,
        "variant_assignment_objective": round(
            assignment_objective,
            4
        ),
        "variant_selection_policy": (
            "Distinct role-oriented Pareto assignment; metric ranks are "
            "reported explicitly and labels are not guaranteed raw-metric minima."
        ),
        "start_snap_distance_nm": round(
            start_snap_nm,
            2
        ),
        "end_snap_distance_nm": round(
            end_snap_nm,
            2
        ),
        "start_cell": list(start_cell),
        "end_cell": list(end_cell),
        "start_snapped_point": start_snapped_point,
        "end_snapped_point": end_snapped_point
    }


def split_route_at_ice_boundary(
    start_lat,
    start_lon,
    end_lat,
    end_lon
):
    """
    Split a requested voyage into open-ocean and ice-zone portions.

    Returns a single ice-routing segment when an ice zone is involved and
    preserves the exact great-circle boundary point. No linear latitude
    interpolation is used.
    """
    start_in_ice = (
        float(start_lat) <= ICE_ZONE_BOUNDARY_LAT
    )
    end_in_ice = (
        float(end_lat) <= ICE_ZONE_BOUNDARY_LAT
    )

    if not start_in_ice and not end_in_ice:
        return {
            "mode": "open_ocean_only",
            "pre_ice_waypoints": great_circle_waypoints(
                start_lat,
                start_lon,
                end_lat,
                end_lon
            ),
            "ice_start": None,
            "ice_end": None,
            "post_ice_waypoints": []
        }

    if start_in_ice and end_in_ice:
        return {
            "mode": "ice_only",
            "pre_ice_waypoints": [],
            "ice_start": {
                "lat": float(start_lat),
                "lon": float(start_lon)
            },
            "ice_end": {
                "lat": float(end_lat),
                "lon": float(end_lon)
            },
            "post_ice_waypoints": []
        }

    if not start_in_ice and end_in_ice:
        boundary = great_circle_boundary_point(
            start_lat,
            start_lon,
            end_lat,
            end_lon
        )

        return {
            "mode": "open_to_ice",
            "pre_ice_waypoints": great_circle_waypoints(
                start_lat,
                start_lon,
                boundary["lat"],
                boundary["lon"]
            ),
            "ice_start": boundary,
            "ice_end": {
                "lat": float(end_lat),
                "lon": float(end_lon)
            },
            "post_ice_waypoints": []
        }

    # start is in the ice zone and end is north of the boundary.
    boundary = great_circle_boundary_point(
        start_lat,
        start_lon,
        end_lat,
        end_lon
    )

    return {
        "mode": "ice_to_open",
        "pre_ice_waypoints": [],
        "ice_start": {
            "lat": float(start_lat),
            "lon": float(start_lon)
        },
        "ice_end": boundary,
        "post_ice_waypoints": great_circle_waypoints(
            boundary["lat"],
            boundary["lon"],
            end_lat,
            end_lon
        )
    }


# Cape Town: leave and enter by sea, not across the Cape Peninsula.
# shortcut: hand-picked offshore waypoints (approximate, not a charted track) and no
# land-mask check anywhere else; upgrade by testing routes against a coastline dataset.
CAPE_APPROACH = [(-33.87, 18.43), (-33.85, 18.28), (-34.30, 18.15), (-35.00, 18.50)]
_split_great_circle = split_route_at_ice_boundary


def _near_cape_town(lat, lon):
    return abs(float(lat) + 33.92) < 0.2 and abs(float(lon) - 18.42) < 0.2


def split_route_at_ice_boundary(start_lat, start_lon, end_lat, end_lon):
    sea = CAPE_APPROACH[-1]
    pts = [{"lat": a, "lon": b} for a, b in CAPE_APPROACH]
    if _near_cape_town(start_lat, start_lon):
        r = _split_great_circle(sea[0], sea[1], end_lat, end_lon)
        if r["pre_ice_waypoints"]:
            r["pre_ice_waypoints"] = (
                [{"lat": float(start_lat), "lon": float(start_lon)}] + pts[:-1] + r["pre_ice_waypoints"]
            )
        return r
    if _near_cape_town(end_lat, end_lon):
        r = _split_great_circle(start_lat, start_lon, sea[0], sea[1])
        if r["post_ice_waypoints"]:
            r["post_ice_waypoints"] = (
                r["post_ice_waypoints"] + pts[::-1][1:] + [{"lat": float(end_lat), "lon": float(end_lon)}]
            )
        return r
    return _split_great_circle(start_lat, start_lon, end_lat, end_lon)


def add_open_ocean_metrics(
    route_metrics,
    open_ocean_waypoints
):
    """
    Add open-ocean metrics to an already-evaluated ice-zone route.

    The total distance is recalculated from the final combined geometry and
    must agree with the sum of the two components.
    """
    open_distance_nm = path_distance_nm(
        open_ocean_waypoints
    )

    open_estimate = estimate_fuel_and_time(
        open_distance_nm,
        0.0,
        avg_ice_thickness_m=0.0,
        base_speed_knots=VESSEL["open_water_speed_knots"]
    )

    route_metrics = dict(route_metrics)

    route_metrics["open_ocean_distance_nm"] = round(
        open_distance_nm,
        1
    )

    route_metrics["total_distance_nm"] = round(
        route_metrics["distance_nm"]
        + open_distance_nm,
        1
    )

    route_metrics["total_time_hours"] = round(
        route_metrics["time_hours"]
        + open_estimate["time_hours"],
        1
    )

    route_metrics["total_fuel_tonnes"] = round(
        route_metrics["fuel_tonnes"]
        + open_estimate["fuel_tonnes"],
        1
    )

    return route_metrics


def finalize_total_route_metrics(
    route_metrics,
    complete_waypoints,
    open_ocean_waypoints,
    warnings
):
    """Use one final route geometry as the authoritative total distance."""
    open_distance_nm = path_distance_nm(
        open_ocean_waypoints
    )

    ice_distance_nm = float(
        route_metrics["distance_nm"]
    )

    combined_distance_nm = path_distance_nm(
        complete_waypoints
    )

    component_sum_nm = (
        open_distance_nm
        + ice_distance_nm
    )

    accounting_error_nm = abs(
        combined_distance_nm
        - component_sum_nm
    )

    route_metrics = dict(route_metrics)

    route_metrics["total_distance_nm"] = round(
        combined_distance_nm,
        1
    )

    route_metrics["distance_components_sum_nm"] = round(
        component_sum_nm,
        1
    )

    route_metrics["distance_accounting_error_nm"] = round(
        accounting_error_nm,
        3
    )

    if accounting_error_nm > 0.05:
        warnings.append(
            "Distance accounting check exceeded 0.05 NM. "
            "Review route segment joins before using the result."
        )

    return route_metrics

# ============================================================
# REQUEST MODELS
# ============================================================

class ForecastRequest(BaseModel):
    day_index: int = 0
    # kept for compatibility; no longer changes which data is used

from iceberg_drift import compute_drift_velocity

class TrajectoryRequest(BaseModel):
    start_lat: float
    start_lon: float
    days: int = 7


class RouteRequest(BaseModel):
    start_lat: float
    start_lon: float
    end_lat: float
    end_lon: float
    date: str


# ============================================================
# GENERAL ENDPOINTS
# ============================================================

@app.get("/")
def root():
    return {
        "status": "API is running",
        "message": "Antarctic Navigation Decision Support System"
    }


@app.get("/provenance")
def get_provenance():
    return live_provenance


# ============================================================
# OFFLINE VOYAGE ENDPOINT
# ============================================================

@app.get("/voyage/offline-status")
def offline_status():

    status = {}

    for leg in LEGS:
        cache = load_leg_cache(leg["cache_file"])

        if cache is not None:
            status[leg["name"]] = {
                "cached": True,
                "cache_file": leg["cache_file"],
                "coverage_start": str(cache.time.values[0])[:10],
                "coverage_end": str(cache.time.values[-1])[:10],
                "mode": (
                    "OFFLINE — using pre-downloaded historical data; "
                    "no internet required for this cached leg"
                )
            }
        else:
            status[leg["name"]] = {
                "cached": False,
                "cache_file": leg["cache_file"],
                "mode": (
                    "NOT CACHED — download/convert the configured "
                    "historical leg before offline planning"
                )
            }

    return status


# ============================================================
# SEA-ICE FORECAST ENDPOINT
# ============================================================

@app.post("/forecast/seaice")
def forecast_seaice(req: ForecastRequest):

    ice_yesterday = live_ice
    sst_yesterday = live_sst
    u10_yesterday = live_u10
    v10_yesterday = live_v10

    X = np.stack([
        ice_yesterday.flatten(),
        sst_yesterday.flatten(),
        u10_yesterday.flatten(),
        v10_yesterday.flatten(),
    ], axis=1)

    valid = ~np.isnan(X).any(axis=1)

    delta_pred = np.full(
        ice_yesterday.size,
        np.nan
    )

    delta_pred[valid] = seaice_model.predict(
        X[valid]
    )

    delta_pred = delta_pred.reshape(
        ice_yesterday.shape
    )

    forecast = np.clip(
        ice_yesterday + delta_pred,
        0,
        1
    )

    return {
        "forecast_grid": np.nan_to_num(
            forecast,
            nan=-1
        ).tolist(),
        "provenance": live_provenance
    }


# ============================================================
# VOYAGE LEG PLANNING
# ============================================================

@app.get("/voyage/plan-leg/{leg_id}")
def plan_leg(leg_id: str):
    leg = next(
        (l for l in LEGS if l["id"] == leg_id),
        None
    )

    if not leg:
        return {"error": "Unknown leg id"}

    cache = load_leg_cache(leg["cache_file"])

    if cache is None:
        return {
            "error": (
                f"No cached data for {leg['name']}. "
                "Run the historical download/conversion first."
            )
        }

    # Select the configured historical replay window before routing.
    # This prevents a multi-day voyage from defaulting to cache[time=0].
    try:
        cache_window, temporal_window = select_historical_cache_window(
            cache,
            leg
        )
        ice_aggregation = leg.get(
            "historical_ice_aggregation",
            DEFAULT_HISTORICAL_ICE_AGGREGATION
        )
        ice_grid_full = aggregate_historical_ice(
            cache_window,
            ice_aggregation
        )
        temporal_diagnostics = temporal_ice_diagnostics(
            cache_window,
            ice_aggregation
        )
    except ValueError as exc:
        return {
            "error": f"Historical replay data selection failed: {exc}"
        }

    lat_2d = cache["lat"].values
    lon_2d = cache["lon"].values

    # Downsample historical environmental data for graph routing.
    ice_grid = ice_grid_full[::2, ::2]
    lat_2d_small = lat_2d[::2, ::2]
    lon_2d_small = lon_2d[::2, ::2]

    start = resolve_route_point(leg["start"])
    end = resolve_route_point(leg["end"])

    split = split_route_at_ice_boundary(
        start["lat"],
        start["lon"],
        end["lat"],
        end["lon"]
    )

    warnings = []
    open_ocean_waypoints = split["pre_ice_waypoints"]

    if split["mode"] == "open_ocean_only":
        complete_waypoints = split["pre_ice_waypoints"]

        open_metrics = estimate_fuel_and_time(
            path_distance_nm(complete_waypoints),
            0.0,
            avg_ice_thickness_m=0.0,
            base_speed_knots=VESSEL["open_water_speed_knots"]
        )

        return {
            "leg": leg["name"],
            "season": leg["season"],
            "data_date": str(cache.time.values[0])[:10],
            "vessel": VESSEL["name"],
            "routing_method": "Great-circle open-ocean route",
            "routes": {
                "open_ocean": {
                    "waypoints": complete_waypoints,
                    "metrics": {
                        "total_distance_nm": round(
                            path_distance_nm(
                                complete_waypoints
                            ),
                            1
                        ),
                        "total_time_hours": open_metrics["time_hours"],
                        "total_fuel_tonnes": open_metrics["fuel_tonnes"],
                        "fuel_model": (
                            "Vessel-aware prototype energy estimate; not engine/SFC-certified."
                        )
                    }
                }
            },
            "warnings": [
                "No ice-zone segment was required for this request."
            ]
        }

    if split["ice_start"] is None or split["ice_end"] is None:
        return {
            "error": (
                "Unable to construct a valid ice-zone segment for this leg."
            )
        }

    cache_data_date = temporal_window["selected_first_time"][:10]
    expected_data_date = expected_season_start_date(leg.get("season", ""))

    try:
        planned = plan_leg_variants(
            ice_grid,
            lat_2d_small,
            lon_2d_small,
            split["ice_start"]["lat"],
            split["ice_start"]["lon"],
            split["ice_end"]["lat"],
            split["ice_end"]["lon"]
        )

        # Leg II is particularly sensitive to the coastal/anchorage endpoint.
        # If the coarse routing grid puts that endpoint more than 20 NM away,
        # retry with the full historical grid when its size is computationally
        # reasonable. This improves endpoint fidelity without inventing a new
        # anchorage coordinate.
        endpoint_snap_nm = max(
            float(planned["start_snap_distance_nm"]),
            float(planned["end_snap_distance_nm"])
        )

        full_grid_cells = int(ice_grid_full.size)

        if (
            leg.get("id") == "leg2"
            and endpoint_snap_nm > ENDPOINT_SNAP_REROUTE_NM
            and full_grid_cells <= FULL_GRID_MAX_CELLS_FOR_ENDPOINT_REFINEMENT
        ):
            refined_planned = plan_leg_variants(
                ice_grid_full,
                lat_2d,
                lon_2d,
                split["ice_start"]["lat"],
                split["ice_start"]["lon"],
                split["ice_end"]["lat"],
                split["ice_end"]["lon"]
            )

            refined_snap_nm = max(
                float(refined_planned["start_snap_distance_nm"]),
                float(refined_planned["end_snap_distance_nm"])
            )

            if refined_snap_nm < endpoint_snap_nm:
                planned = refined_planned
                warnings.append(
                    "Leg II endpoint refinement used the full historical grid "
                    "because the coarse routing grid exceeded the configured "
                    f"{ENDPOINT_SNAP_REROUTE_NM:.0f} NM endpoint-snap threshold."
                )
    except ValueError as e:
        return {
            "leg": leg["name"],
            "season": leg["season"],
            "data_date": cache_data_date,
            "error": str(e)
        }

    # For the Maitri leg, a station/anchorage reference can sit well outside
    # the environmental routing grid. Do not force a 40+ NM synthetic
    # connector through an unsupported area. Instead, route to the nearest
    # grid-supported seaward approach point and keep the configured station
    # coordinate as a separate reference marker.
    original_requested_end = {
        "lat": float(split["ice_end"]["lat"]),
        "lon": float(split["ice_end"]["lon"]),
    }
    original_end_snap_nm = float(planned["end_snap_distance_nm"])
    routing_endpoint_was_adjusted = False

    if (
        leg.get("id") == "leg2"
        and original_end_snap_nm > ENDPOINT_SNAP_REROUTE_NM
    ):
        routing_end = planned["end_snapped_point"]
        refined_route_end = {
            "lat": float(routing_end["lat"]),
            "lon": float(routing_end["lon"]),
        }

        try:
            planned_adjusted = plan_leg_variants(
                ice_grid_full if full_grid_cells <= FULL_GRID_MAX_CELLS_FOR_ENDPOINT_REFINEMENT else ice_grid,
                lat_2d if full_grid_cells <= FULL_GRID_MAX_CELLS_FOR_ENDPOINT_REFINEMENT else lat_2d_small,
                lon_2d if full_grid_cells <= FULL_GRID_MAX_CELLS_FOR_ENDPOINT_REFINEMENT else lon_2d_small,
                split["ice_start"]["lat"],
                split["ice_start"]["lon"],
                refined_route_end["lat"],
                refined_route_end["lon"]
            )
            planned = planned_adjusted
            split["ice_end"] = refined_route_end
            routing_endpoint_was_adjusted = True
            warnings.append(
                "Leg II route endpoint was moved to the nearest grid-supported "
                "seaward approach point because the configured Maitri reference "
                f"was {original_end_snap_nm:.1f} NM outside the navigable environmental grid."
            )
        except ValueError:
            warnings.append(
                "Leg II endpoint refinement to the grid-supported seaward "
                "approach point failed; the configured reference endpoint was retained."
            )

    routes = planned["routes"]

    post_ice_waypoints = split["post_ice_waypoints"]

    open_ocean_distance_nm = path_distance_nm(
        open_ocean_waypoints
    )

    post_ocean_distance_nm = path_distance_nm(
        post_ice_waypoints
    )

    for mode, route in routes.items():
        route["waypoints"] = join_waypoint_segments(
            open_ocean_waypoints,
            route["waypoints"],
            post_ice_waypoints
        )

        m = route["metrics"]

        if post_ice_waypoints:
            post_metrics = estimate_fuel_and_time(
                post_ocean_distance_nm,
                0.0,
                avg_ice_thickness_m=0.0,
                base_speed_knots=VESSEL["open_water_speed_knots"]
            )

            m["open_ocean_distance_nm"] = round(
                open_ocean_distance_nm
                + post_ocean_distance_nm,
                1
            )

            m["total_time_hours"] = round(
                m["time_hours"]
                + post_metrics["time_hours"]
                + estimate_fuel_and_time(
                    open_ocean_distance_nm,
                    0.0,
                    avg_ice_thickness_m=0.0,
                    base_speed_knots=VESSEL["open_water_speed_knots"]
                )["time_hours"],
                1
            )

            m["total_fuel_tonnes"] = round(
                m["fuel_tonnes"]
                + post_metrics["fuel_tonnes"]
                + estimate_fuel_and_time(
                    open_ocean_distance_nm,
                    0.0,
                    avg_ice_thickness_m=0.0,
                    base_speed_knots=VESSEL["open_water_speed_knots"]
                )["fuel_tonnes"],
                1
            )
        else:
            m["open_ocean_distance_nm"] = round(
                open_ocean_distance_nm,
                1
            )

            open_metrics = estimate_fuel_and_time(
                open_ocean_distance_nm,
                0.0,
                avg_ice_thickness_m=0.0,
                base_speed_knots=VESSEL["open_water_speed_knots"]
            )

            m["total_time_hours"] = round(
                m["time_hours"]
                + open_metrics["time_hours"],
                1
            )

            m["total_fuel_tonnes"] = round(
                m["fuel_tonnes"]
                + open_metrics["fuel_tonnes"],
                1
            )

        # Final geometry is authoritative for the total distance.
        m = finalize_total_route_metrics(
            m,
            route["waypoints"],
            join_waypoint_segments(
                open_ocean_waypoints,
                post_ice_waypoints
            ),
            warnings
        )

        route["metrics"] = m

    if float(temporal_window.get("coverage_fraction", 1.0)) < 0.8:
        warnings.append(
            "Partial historical coverage: the cache holds "
            f"{temporal_window.get('covered_days')} of "
            f"{temporal_window.get('requested_days')} requested days "
            f"({temporal_window.get('selected_first_time', '')[:10]} to "
            f"{temporal_window.get('selected_last_time', '')[:10]}). "
            "The route reflects only those days; download the missing days "
            "for a full-window replay."
        )

    if not temporal_window.get("requested_window_available", True):
        warnings.append(
            "The requested historical replay window was not present in the "
            "cache; the nearest available environmental snapshot was used. "
            "Rebuild the cache with the configured dates for a true windowed replay."
        )

    if temporal_window.get("window_status") == "approximate_reconstruction":
        warnings.append(
            "This leg uses an explicitly marked approximate historical "
            "reconstruction window because an exact public sailing timestamp "
            "was not verified."
        )

    if expected_data_date and not cache_data_date.startswith(expected_data_date[:7]):
        warnings.append(
            "Historical cache month does not match the leg season label: "
            f"leg={leg['season']}, selected_cache={cache_data_date}. "
            "The API reports the selected environmental date verbatim."
        )

    # When the environment yields only one geometry, do not present four
    # role labels as though four alternatives were discovered. Keep the four
    # compatibility keys for the existing frontend, but mark only one route
    # as displayable and give it a neutral name. For 2-3 geometries, duplicate
    # aliases are likewise hidden while distinct routes remain displayable.
    displayed_signatures = {}
    for mode, route in routes.items():
        # Waypoints are dict objects, so build a hashable geographic signature
        # rather than passing them into the grid-cell signature helper.
        waypoint_points = route.get("waypoints", [])
        stride = max(1, len(waypoint_points) // 40)
        signature = tuple(
            (
                round(float(point["lat"]), 5),
                round(float(point["lon"]), 5)
            )
            for point in waypoint_points[::stride]
        )
        displayed_signatures.setdefault(signature, []).append(mode)

    for signature, modes in displayed_signatures.items():
        for index, mode in enumerate(modes):
            metrics = routes[mode]["metrics"]
            metrics["display"] = (index == 0)

            if planned["selected_distinct_route_count"] == 1:
                metrics["display_name"] = "Feasible corridor"
                metrics["selection_basis"] = (
                    "Only one distinct feasible route geometry was found in "
                    "the available environmental grid; no safety/time/fuel "
                    "variant distinction is claimed."
                )

    if planned["unique_corridor_count"] < 3:
        warnings.append(
            "The current environmental grid produced fewer than three "
            "distinct feasible corridors. Route variants are not fabricated."
        )

    if planned["pareto_route_count"] < 3:
        warnings.append(
            "Fewer than three candidate corridors are Pareto-optimal. "
            "Some displayed variants may share a corridor because the environment did not provide enough distinct Pareto alternatives."
        )

    if planned["selected_distinct_route_count"] < len(routes):
        warnings.append(
            "Fewer distinct route geometries were available than displayed "
            "route modes; reused modes are explicitly flagged in route metrics."
        )

    for mode, route in routes.items():
        max_ice = route["metrics"]["max_ice_on_route"]

        if max_ice > 0.70:
            warnings.append(
                f"{mode} route passes through heavy ice "
                f"(concentration {max_ice:.0%})"
            )

    warnings.append(
        "Fuel uses a vessel-aware prototype energy model with public-register "
        "rated machinery power and explicit SFOC/load assumptions; exact "
        "vessel SFOC, fuel capacity, onboard fuel and reserve policy remain "
        "unverified."
    )

    warnings.append(
        "NAVIGABLE_ICE_LIMIT=0.80 is a prototype computational filter, "
        "not an operational ice-class or Polar Code limit."
    )

    if end.get("type") == "historical_ship_anchor_proxy":
        warnings.append(
            "Bharati routing uses a historical NCPOR ship-anchor-point proxy "
            "near the fuel farm; verify the current operational anchorage "
            "before treating it as a real navigation waypoint."
        )

    station_reference_distance_nm = haversine_nm(
        original_requested_end["lat"],
        original_requested_end["lon"],
        float(split["ice_end"]["lat"]),
        float(split["ice_end"]["lon"])
    )

    route_point_context = {
        "start": {
            "name": start.get("name", leg["start"]),
            "lat": start["lat"],
            "lon": start["lon"],
            "type": start.get("type"),
            "routing_snap": planned.get("start_snapped_point"),
            "routing_snap_distance_nm": planned["start_snap_distance_nm"]
        },
        "end": {
            "name": end.get("name", leg["end"]),
            "lat": end["lat"],
            "lon": end["lon"],
            "type": end.get("type"),
            "source": end.get("source"),
            "source_url": end.get("source_url"),
            "reference_endpoint": original_requested_end,
            "routing_target": split["ice_end"],
            "routing_target_type": (
                "grid_supported_seaward_approach_proxy"
                if routing_endpoint_was_adjusted
                else "configured_route_endpoint"
            ),
            "routing_endpoint_was_adjusted": routing_endpoint_was_adjusted,
            "station_reference_connector_distance_nm": round(
                station_reference_distance_nm,
                2
            ),
            "routing_snap": planned.get("end_snapped_point"),
            "routing_snap_distance_nm": planned["end_snap_distance_nm"]
        }
    }

    if (
        not routing_endpoint_was_adjusted
        and original_end_snap_nm > ENDPOINT_SNAP_REROUTE_NM
    ):
        warnings.append(
            "The configured end point is more than "
            f"{ENDPOINT_SNAP_REROUTE_NM:.0f} NM from the nearest navigable "
            "routing-grid cell. Treat the final approach as a computational "
            "proxy and verify the seaward anchorage/approach before operational use."
        )

    return {
        "leg": leg["name"],
        "season": leg["season"],
        "data_date": cache_data_date,
        "cache_data_date": cache_data_date,
        "expected_season_start_date": expected_data_date,
        "historical_replay": {
            "window_start": temporal_window["window_start"],
            "window_end": temporal_window["window_end"],
            "window_status": temporal_window["window_status"],
            "window_source": temporal_window["window_source"],
            "requested_window_available": temporal_window["requested_window_available"],
            "selected_time_count": temporal_window["selected_time_count"],
            "selected_first_time": temporal_window["selected_first_time"],
            "selected_last_time": temporal_window["selected_last_time"],
            "requested_days": temporal_window.get("requested_days"),
            "covered_days": temporal_window.get("covered_days"),
            "coverage_fraction": temporal_window.get("coverage_fraction"),
            "ice_aggregation": ice_aggregation,
            "ice_diagnostics": temporal_diagnostics,
        },
        "vessel": VESSEL["name"],
        "fuel_model": {
            "name": FUEL_PROFILE["model_name"],
            "fuel_type": FUEL_PROFILE["fuel_type"],
            "rated_engine_power_kw": get_fuel_profile()[
                "rated_engine_power_kw"
            ],
            "open_water_speed_knots": VESSEL.get(
                "open_water_speed_knots"
            ),
            "heavy_ice_speed_knots": get_fuel_profile().get(
                "heavy_ice_speed_knots"
            ),
            "documented_bunker_stem_mt": FUEL_PROFILE[
                "documented_bunker_stem_mt"
            ],
            "fuel_capacity_mt": FUEL_PROFILE[
                "fuel_capacity_mt"
            ],
            "current_fuel_mt": FUEL_PROFILE[
                "current_fuel_mt"
            ],
            "minimum_reserve_mt": FUEL_PROFILE[
                "minimum_reserve_mt"
            ],
            "assumption_status": FUEL_PROFILE[
                "assumption_status"
            ]
        },
        "route_point_context": route_point_context,
        "open_ocean_note": (
            "Great-circle routing is used outside the configured -60°S "
            "ice-routing boundary; the environmental graph is restricted "
            "to the south side of that boundary."
        ),
        "routing_method": (
            "Candidate-corridor generation using multiple ice-risk "
            "penalties, followed by common-metric evaluation and "
            "Pareto-front route selection."
        ),
        "candidate_count": planned["candidate_count"],
        "unique_corridor_count": planned["unique_corridor_count"],
        "pareto_route_count": planned["pareto_route_count"],
        "selected_distinct_route_count": planned["selected_distinct_route_count"],
        "displayable_route_count": sum(
            1 for route in routes.values()
            if route["metrics"].get("display", True)
        ),
        "snap_distances_nm": {
            "start": planned["start_snap_distance_nm"],
            "end": planned["end_snap_distance_nm"]
        },
        "routes": routes,
        "warnings": list(dict.fromkeys(warnings))
    }

# ============================================================
# ICEBERG TRAJECTORY
# ============================================================

@app.post("/iceberg/trajectory")
def iceberg_trajectory(req: TrajectoryRequest):

    lat_pos = req.start_lat
    lon_pos = req.start_lon

    trajectory = [
        (lat_pos, lon_pos)
    ]

    meters_per_degree_lat = 111000
    seconds_per_day = 86400

    # Using the single live snapshot for every day
    # (no multi-day ocean/wind archive anymore)

    dist = (
        (full_lat_grid - lat_pos) ** 2
        + (full_lon_grid - lon_pos) ** 2
    )

    y_idx, x_idx = np.unravel_index(
        np.argmin(dist),
        dist.shape
    )

    for day in range(req.days):

        u_current = 0.0
        # placeholder: live snapshot has no separate
        # current-only day-by-day archive

        v_current = 0.0

        u_wind = float(
            live_u10[y_idx, x_idx]
        )

        v_wind = float(
            live_v10[y_idx, x_idx]
        )

        if np.isnan(u_wind):
            break

        drift_u, drift_v = compute_drift_velocity(
            u_current,
            v_current,
            u_wind,
            v_wind
        )

        meters_per_degree_lon = (
            meters_per_degree_lat
            * np.cos(np.radians(lat_pos))
        )

        lat_pos += (
            drift_v * seconds_per_day
        ) / meters_per_degree_lat

        lon_pos += (
            drift_u * seconds_per_day
        ) / meters_per_degree_lon

        trajectory.append(
            (lat_pos, lon_pos)
        )

    return {
        "trajectory": trajectory
    }


# ============================================================
# ROUTE ENDPOINT
# ============================================================

@app.post("/route")
def calculate_route(req: RouteRequest):

    split = split_route_at_ice_boundary(
        req.start_lat,
        req.start_lon,
        req.end_lat,
        req.end_lon
    )

    if split["mode"] == "open_ocean_only":
        waypoints = split["pre_ice_waypoints"]
        distance_nm = path_distance_nm(waypoints)
        estimate = estimate_fuel_and_time(
            distance_nm,
            0.0,
            avg_ice_thickness_m=0.0,
            base_speed_knots=VESSEL["open_water_speed_knots"]
        )

        return {
            "start": {
                "lat": req.start_lat,
                "lon": req.start_lon
            },
            "end": {
                "lat": req.end_lat,
                "lon": req.end_lon
            },
            "date": req.date,
            "routing_method": "Great-circle open-ocean route",
            "waypoints": waypoints,
            "metrics": {
                "total_distance_nm": round(
                    distance_nm,
                    1
                ),
                "total_time_hours": estimate["time_hours"],
                "total_fuel_tonnes": estimate["fuel_tonnes"],
                "fuel_model": (
                    "Approximate prototype estimate; "
                    "not engine/SFC-certified."
                ),
                "risk_reduction_percent": None,
                "distance_change_percent": None,
                "comparison_note": (
                    "No Antarctic ice-grid comparison is used for "
                    "an open-ocean-only request."
                )
            },
            "routes": {
                "open_ocean": {
                    "waypoints": waypoints,
                    "metrics": {
                        "total_distance_nm": round(
                            distance_nm,
                            1
                        ),
                        "total_time_hours": estimate["time_hours"],
                        "total_fuel_tonnes": estimate["fuel_tonnes"],
                        "fuel_model": (
                            "Vessel-aware prototype energy estimate; not engine/SFC-certified."
                        )
                    }
                }
            },
            "warnings": []
        }

    try:
        planned = plan_leg_variants(
            route_ice_grid,
            route_lat_grid,
            route_lon_grid,
            split["ice_start"]["lat"],
            split["ice_start"]["lon"],
            split["ice_end"]["lat"],
            split["ice_end"]["lon"]
        )
    except ValueError as e:
        return {"error": str(e)}

    pre_ice_waypoints = split["pre_ice_waypoints"]
    post_ice_waypoints = split["post_ice_waypoints"]

    routes = planned["routes"]
    warnings = []

    pre_open_distance_nm = path_distance_nm(
        pre_ice_waypoints
    )

    post_open_distance_nm = path_distance_nm(
        post_ice_waypoints
    )

    pre_open_estimate = estimate_fuel_and_time(
        pre_open_distance_nm,
        0.0,
        avg_ice_thickness_m=0.0,
        base_speed_knots=VESSEL["open_water_speed_knots"]
    )

    post_open_estimate = estimate_fuel_and_time(
        post_open_distance_nm,
        0.0,
        avg_ice_thickness_m=0.0,
        base_speed_knots=VESSEL["open_water_speed_knots"]
    )

    open_segments_for_metrics = join_waypoint_segments(
        pre_ice_waypoints,
        post_ice_waypoints
    )

    for mode, route in routes.items():
        route["waypoints"] = join_waypoint_segments(
            pre_ice_waypoints,
            route["waypoints"],
            post_ice_waypoints
        )

        m = route["metrics"]

        m["open_ocean_distance_nm"] = round(
            pre_open_distance_nm
            + post_open_distance_nm,
            1
        )

        m["total_time_hours"] = round(
            m["time_hours"]
            + pre_open_estimate["time_hours"]
            + post_open_estimate["time_hours"],
            1
        )

        m["total_fuel_tonnes"] = round(
            m["fuel_tonnes"]
            + pre_open_estimate["fuel_tonnes"]
            + post_open_estimate["fuel_tonnes"],
            1
        )

        m = finalize_total_route_metrics(
            m,
            route["waypoints"],
            open_segments_for_metrics,
            warnings
        )

        route["metrics"] = m

    if planned["unique_corridor_count"] < 3:
        warnings.append(
            "Fewer than three distinct feasible corridors were found; "
            "the system does not fabricate route diversity."
        )

    if planned["pareto_route_count"] < 3:
        warnings.append(
            "Fewer than three candidate corridors are Pareto-optimal. "
            "Some displayed variants may share a corridor because the environment did not provide enough distinct Pareto alternatives."
        )

    warnings.append(
        "Fuel is a prototype estimate and is not based on certified "
        "engine power/SFC or vessel fuel-capacity data."
    )

    warnings.append(
        "NAVIGABLE_ICE_LIMIT=0.80 is a prototype computational filter, "
        "not an operational ice-class or Polar Code limit."
    )

    # Backward-compatible fields for the current React frontend:
    # the safest route remains available at top level while all variants
    # are exposed under "routes".
    default_route = routes["safest"]

    return {
        "start": {
            "lat": req.start_lat,
            "lon": req.start_lon
        },
        "end": {
            "lat": req.end_lat,
            "lon": req.end_lon
        },
        "date": req.date,
        "routing_method": (
            "Multi-corridor candidate generation over a "
            "navigability-constrained Antarctic environmental grid, "
            "followed by Pareto-front route selection."
        ),
        "candidate_count": planned["candidate_count"],
        "unique_corridor_count": planned["unique_corridor_count"],
        "pareto_route_count": planned["pareto_route_count"],
        "selected_distinct_route_count": planned["selected_distinct_route_count"],
        "snap_distances_nm": {
            "start": planned["start_snap_distance_nm"],
            "end": planned["end_snap_distance_nm"]
        },
        "waypoints": default_route["waypoints"],
        "metrics": {
            **default_route["metrics"],
            "risk_reduction_percent": None,
            "distance_change_percent": None,
            "comparison_note": (
                "Not reported: the previous straight-cell comparison "
                "was not a physically valid baseline."
            )
        },
        "routes": routes,
        "note": (
            "The open-ocean/ice transition is computed as a single "
            "great-circle intersection with the configured -60°S boundary; "
            "the ice-grid graph is restricted south of that boundary."
        ),
        "warnings": list(dict.fromkeys(warnings))
    }
from src.api.plan_cache import install
install(app)

from src.api.replan import install as install_replan
install_replan(app)

try:
    from src.api import live
    live.install(app)
except Exception as e:
    print("live not loaded:", e)
try:
    from src.api import replay_hazards
    replay_hazards.install(app)
except Exception as e:
    print("replay_hazards not loaded:", e)
try:
    from src.api import validate_track
    validate_track.install(app)
except Exception as e:
    print("validate_track not loaded:", e)