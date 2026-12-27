"""Fill the missing days of each historical voyage window (NSIDC-0051, small daily files).

Save as: src/ingestion/download_missing_voyage_days.py
Run from the project root with the backend STOPPED:
    .\\venv313\\Scripts\\activate
    python src\\ingestion\\download_missing_voyage_days.py
"""
import glob
import os
import shutil

import earthaccess
import numpy as np
import xarray as xr
from pyproj import Transformer

RAW = os.path.join("data", "raw", "historical_nsidc")
OUT = os.path.join("data", "processed")

# Windows come from src/api/voyage_config.py. Leg II is already complete (25 Feb - 7 Mar).
JOBS = [
    {"folder": "leg1_dec2023", "start": "2023-12-23", "end": "2024-01-16", "out": "leg1_dec2023_combined.nc"},
    {"folder": "leg3_apr2024", "start": "2024-03-10", "end": "2024-03-31", "out": "leg3_apr2024_combined.nc"},
]

earthaccess.login()
to_lonlat = Transformer.from_crs("EPSG:3412", "EPSG:4326", always_xy=True)

for job in JOBS:
    folder = os.path.join(RAW, job["folder"])
    os.makedirs(folder, exist_ok=True)

    # 1) download only this window; files already on disk are skipped by earthaccess
    found = earthaccess.search_data(
        short_name="NSIDC-0051",
        temporal=(job["start"], job["end"]),
        bounding_box=(-180, -90, 180, -60),
    )
    print(f"{job['folder']}: {len(found)} daily files in {job['start']} .. {job['end']}")
    earthaccess.download(found, folder)

    # 2) merge every file in the folder, but keep only the configured window
    files = sorted(glob.glob(os.path.join(folder, "*.nc")))
    ds = xr.open_mfdataset(files, combine="by_coords")
    var = next(v for v in ds.data_vars if v.endswith("_ICECON"))
    ds = ds.sel(time=slice(job["start"], job["end"]))[[var]]

    xx, yy = np.meshgrid(ds["x"].values, ds["y"].values)
    lon, lat = to_lonlat.transform(xx, yy)
    ds = ds.assign_coords(lon=(("y", "x"), lon), lat=(("y", "x"), lat)).load()
    ds.close()

    days = np.unique(ds.time.values.astype("datetime64[D]"))
    print(f"  merged {len(days)} days: {days[0]} .. {days[-1]}  (variable {var})")
    if var != "F17_ICECON":
        # the backend reads F17_ICECON by name, so rename rather than break it
        ds = ds.rename({var: "F17_ICECON"})

    # 3) keep a backup of the old file, then write the new one
    target = os.path.join(OUT, job["out"])
    if os.path.exists(target):
        shutil.copy(target, target + ".bak")
    ds.to_netcdf(target)
    print(f"  saved {target}")

print("Done. Start the backend and open /voyage/plan-all?force=1")