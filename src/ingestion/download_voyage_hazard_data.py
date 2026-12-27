"""Download iceberg positions and wind for the SAME dates as the three voyage legs.

Save as: src/ingestion/download_voyage_hazard_data.py
Run from the project root (venv active), backend stopped or not, either is fine:
    python src\\ingestion\\download_voyage_hazard_data.py

Part A  US National Ice Center weekly iceberg positions, from NOAA PolarWatch (ERDDAP), Dec 2023 - Apr 2024.
        Written as data/raw/iceberg_tracks/AntarcticIcebergs_YYYYMMDD.csv, same columns as your July 2023 files.
Part B  ERA5 10 m wind (reanalysis, 6-hourly, 0.5 degree) for each voyage window, from the Copernicus CDS.
        Written to data/raw/weather_hist/era5_*.nc. Small files (a few MB). CDS may queue the request for a while.
"""
import io
import os
import urllib.error
import urllib.parse
import urllib.request

import pandas as pd

BERG_DIR = os.path.join("data", "raw", "iceberg_tracks")
WIND_DIR = os.path.join("data", "raw", "weather_hist")

BASE = "https://polarwatch.noaa.gov/erddap/tabledap/usnic_weekly_iceberg.csv"
COLS = "time,Iceberg,length_nm,width_nm,latitude,longitude,Remarks"


def fetch(query):
    url = BASE + "?" + urllib.parse.quote(query, safe="=&,(),\"")
    try:
        return urllib.request.urlopen(url, timeout=180).read().decode("utf-8")
    except urllib.error.HTTPError as e:
        print("  server said:", e.code, e.read().decode("utf-8", "replace")[:300])
        raise


# (year, month, days) covering each voyage window from voyage_config.py.
# Leg I 23 Dec 2023 - 16 Jan 2024 | Leg II 25 Feb - 7 Mar 2024 | Leg III 10 - 31 Mar 2024
WIND_JOBS = [
    (2023, 12, range(23, 32)),
    (2024, 1, range(1, 17)),
    (2024, 2, range(25, 30)),
    (2024, 3, list(range(1, 8)) + list(range(10, 32))),
]


def convert(csv_text, outdir):
    """ERDDAP CSV (row 2 holds units) -> one NIC-style CSV per week. Returns the files written."""
    df = pd.read_csv(io.StringIO(csv_text), skiprows=[1])
    for col in ("length_nm", "width_nm"):
        df[col] = pd.to_numeric(df[col], errors="coerce").where(lambda s: s != 127)  # 127 = fill value
    df["date"] = pd.to_datetime(df["time"]).dt.strftime("%Y%m%d")
    os.makedirs(outdir, exist_ok=True)
    written = []
    for date, g in df.groupby("date"):
        path = os.path.join(outdir, f"AntarcticIcebergs_{date}.csv")
        pd.DataFrame({
            "Iceberg": g["Iceberg"], "Length (NM)": g["length_nm"], "Width (NM)": g["width_nm"],
            "Latitude": g["latitude"], "Longitude": g["longitude"], "Remarks": g["Remarks"],
        }).to_csv(path, index=False)
        written.append(path)
    return written


def part_a():
    print("Part A: downloading NIC iceberg positions ...")
    # 1) which weekly dates exist from Dec 2023 on? (so we can say what is really available)
    dates = fetch("time&time>=2023-12-01T00:00:00Z&distinct()").splitlines()[2:]
    print(f"  dates available since 2023-12-01: {len(dates)}", dates[:3], "...", dates[-2:])
    if not dates:
        print("  NOAA has no weekly iceberg files for Dec 2023 onwards. Tell me and I will switch source.")
        return
    text = fetch(f"{COLS}&time>=2023-12-01T00:00:00Z&time<=2024-04-12T00:00:00Z")
    files = convert(text, BERG_DIR)
    print(f"  wrote {len(files)} weekly files into {BERG_DIR}")


def part_b():
    try:
        import cdsapi
    except ImportError:
        raise SystemExit("  cdsapi is not installed. Run:  pip install cdsapi   then run this script again.")
    os.makedirs(WIND_DIR, exist_ok=True)
    client = cdsapi.Client()
    for year, month, days in WIND_JOBS:
        target = os.path.join(WIND_DIR, f"era5_{year}{month:02d}.nc")
        if os.path.exists(target):
            print(f"  {target} exists, skipping")
            continue
        req = {
            "product_type": "reanalysis",
            "variable": ["10m_u_component_of_wind", "10m_v_component_of_wind"],
            "year": str(year), "month": f"{month:02d}", "day": [f"{d:02d}" for d in days],
            "time": ["00:00", "06:00", "12:00", "18:00"],
            "area": [-30, 0, -80, 100],  # N, W, S, E
            "grid": [0.5, 0.5],
        }
        print(f"Part B: requesting ERA5 {year}-{month:02d} (may wait in the CDS queue) ...")
        try:
            client.retrieve("reanalysis-era5-single-levels", {**req, "data_format": "netcdf", "download_format": "unarchived"}, target)
        except Exception:  # older cdsapi versions use the 'format' key
            client.retrieve("reanalysis-era5-single-levels", {**req, "format": "netcdf"}, target)
        print(f"  saved {target}")


if __name__ == "__main__":
    for step in (part_a, part_b):
        try:
            step()
        except Exception as exc:  # run the other part even if one fails
            print(f"  {step.__name__} failed: {exc}")
    print("Done. Restart the backend and reload the app.")