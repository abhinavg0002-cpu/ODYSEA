import earthaccess

earthaccess.login()

# Real historical December (Leg I season) — any past year works, using 2023
results = earthaccess.search_data(
    short_name="NSIDC-0051",
    temporal=("2023-12-15", "2023-12-25"),
    bounding_box=(-180, -90, 180, -60)
)
print(f"Leg I (Dec 2023): Found {len(results)} files")
earthaccess.download(results, "./data/raw/historical_nsidc/leg1_dec2023")

# Real historical late Feb/early March (Leg II season)
results2 = earthaccess.search_data(
    short_name="NSIDC-0051",
    temporal=("2024-02-25", "2024-03-07"),
    bounding_box=(-180, -90, 180, -60)
)
print(f"Leg II (Mar 2024): Found {len(results2)} files")
earthaccess.download(results2, "./data/raw/historical_nsidc/leg2_mar2024")

# Real historical late March/April (Leg III season)
results3 = earthaccess.search_data(
    short_name="NSIDC-0051",
    temporal=("2024-03-20", "2024-04-01")
    ,
    bounding_box=(-180, -90, 180, -60)
)
print(f"Leg III (Apr 2024): Found {len(results3)} files")
earthaccess.download(results3, "./data/raw/historical_nsidc/leg3_apr2024")