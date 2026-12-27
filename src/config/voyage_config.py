# Real NCPOR expedition data — verified coordinates and operational calendar

STATIONS = {
    "cape_town": {"lat": -33.9249, "lon": 18.4241, "name": "Cape Town (departure port)"},
    "bharati": {"lat": -69.4068, "lon": 76.1953, "name": "Bharati Station (North Grovnes Island)"},
    "maitri_anchorage": {"lat": -70.5, "lon": 11.8, "name": "India Bay / Lazarev Sea (Maitri's ship anchorage — station itself is 80km inland)"},
}

VOYAGE_LEGS = [
    {
        "name": "Leg I: Cape Town -> Bharati",
        "start": "cape_town",
        "end": "bharati",
        "typical_duration_days": (10, 12),
        "typical_departure": "mid-December",
        "typical_arrival": "first/second week of January",
    },
    {
        "name": "Leg II: Bharati -> Maitri",
        "start": "bharati",
        "end": "maitri_anchorage",
        "typical_duration_days": (5, 7),
        "typical_departure": "late February",
        "typical_arrival": "first week of March",
    },
    {
        "name": "Leg III: Maitri -> Cape Town",
        "start": "maitri_anchorage",
        "end": "cape_town",
        "typical_duration_days": (8, 12),
        "typical_departure": "last week of March",
        "typical_arrival": "April",
    },
]