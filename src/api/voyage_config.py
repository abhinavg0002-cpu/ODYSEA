"""OdySEA historical-replay voyage configuration.

Exact dates are used only where publicly verified.
Fallback windows are explicitly marked as approximate reconstruction windows.
"""

STATIONS = {
    "cape_town": {
        "lat": -33.9249,
        "lon": 18.4241,
        "name": "Cape Town",
    },

    "bharati": {
        "lat": -69.4068,
        "lon": 76.1953,
        "name": "Bharati Station",
    },

    "maitri_anchorage": {
        "lat": -70.5,
        "lon": 11.8,
        "name": "India Bay / Lazarev Sea (Maitri seaward approach reference)",
        "type": "seaward_approach_reference",
    },
}


LEGS = [
    {
        "id": "leg1",
        "name": "Cape Town -> Bharati",
        "start": "cape_town",
        "end": "bharati",
        "cache_file": "leg1_dec2023_combined.nc",
        "season": "43rd ISEA (December 2023 - January 2024)",

        # Publicly documented voyage window
        "historical_window_start": "2023-12-23",
        "historical_window_end": "2024-01-16",

        "historical_window_status": "documented_voyage_window",
        "historical_ice_aggregation": "median",
    },

    {
        "id": "leg2",
        "name": "Bharati -> Maitri",
        "start": "bharati",
        "end": "maitri_anchorage",
        "cache_file": "leg2_mar2024_combined.nc",
        "season": "43rd ISEA (February - March 2024)",

        # Exact Bharati departure timestamp is not verified.
        # Therefore use an explicitly approximate reconstruction window.
        "historical_window_start": None,
        "historical_window_end": None,

        "fallback_window_start": "2024-02-25",
        "fallback_window_end": "2024-03-07",

        "fallback_window_status": "approximate_reconstruction",
        "historical_window_status": "approximate_reconstruction",

        "historical_ice_aggregation": "median",
    },

    {
        "id": "leg3",
        "name": "Maitri -> Cape Town",
        "start": "maitri_anchorage",
        "end": "cape_town",
        "cache_file": "leg3_apr2024_combined.nc",
        "season": "43rd ISEA (March 2024)",

        # Exact departure/arrival timestamps are not verified.
        "historical_window_start": None,
        "historical_window_end": None,

        "fallback_window_start": "2024-03-10",
        "fallback_window_end": "2024-03-31",

        "fallback_window_status": "approximate_reconstruction",
        "historical_window_status": "approximate_reconstruction",

        "historical_ice_aggregation": "median",
    },
]


VESSEL = {
    "name": "MV Vasiliy Golovnin",
    "beam_m": 22.4,
    "length_m": 163.9,
    "displacement_tonnes": 10700,
    "engine_power_kw": 11460,
    "open_water_speed_knots": 12.8,
    "heavy_ice_speed_knots": 5.0,

    "confidence": (
        "REAL VERIFIED: dimensions/DWT/engines from vessel registry and "
        "AAD charter announcement; speeds are averaged from real logged "
        "Antarctic voyage sitreps, not a manufacturer spec."
    ),
}