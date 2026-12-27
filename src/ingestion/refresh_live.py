"""Refresh the LIVE data used by ODySEA Live mode. Run on your laptop, whenever you want fresh data:

    python src\\ingestion\\refresh_live.py            (all five steps)
    python src\\ingestion\\refresh_live.py ice wind   (only some: ice, icebergs, wind, sst, icemodel, currents)

One-time installs:  pip install rasterio pyproj requests ecmwf-opendata copernicusmarine

Each step is independent: if one fails, the others still run and the summary says which one failed.
It only WRITES new files under data/live, data/raw/iceberg_tracks and data/raw/weather_live.
It never touches the replay files (data/processed, data/raw/weather_hist, models_saved).

Sources
  ice       University of Bremen AMSR2 6.25 km daily sea-ice concentration (GeoTIFF), tries today back 8 days
  icebergs  US National Ice Center weekly Antarctic iceberg positions (current file)
  wind      ECMWF open data IFS 10 m wind, AWS mirror (analysis + 24 h)
  sst       Copernicus Marine ocean temperature forecast, surface (needs: copernicusmarine login)
  icemodel  Copernicus Marine global analysis+forecast ice concentration, thickness, drift (10-day model forecast)
"""
import datetime as dt
import json
import os
import sys
import urllib.request

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
LIVE = os.path.join(ROOT, "data", "live")
BERGS = os.path.join(ROOT, "data", "raw", "iceberg_tracks")
WIND = os.path.join(ROOT, "data", "raw", "weather_live")
for d in (LIVE, BERGS, WIND):
    os.makedirs(d, exist_ok=True)
UA = {"User-Agent": "ODySEA-research-prototype"}
results = {}


def get(url, dest, timeout=90):
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r, open(dest, "wb") as f:
        f.write(r.read())
    return os.path.getsize(dest)


def step_ice():
    import numpy as np
    import rasterio

    today = dt.date.today()
    last_err = None
    for back in range(0, 9):
        day = today - dt.timedelta(days=back)
        for ver in ("v5.4", "v5.5", "v5.3"):
            mon = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"][day.month - 1]
            url = (f"https://data.seaice.uni-bremen.de/amsr2/asi_daygrid_swath/s6250/{day.year}/{mon}/Antarctic/"
                   f"asi-AMSR2-s6250-{day:%Y%m%d}-{ver}.tif")
            tmp = os.path.join(LIVE, "ice_tmp.tif")
            try:
                get(url, tmp)
                with rasterio.open(tmp) as ds:
                    band = ds.read(1)
                    print(f"  ice file {day} {ver}: size {ds.width}x{ds.height}, crs {ds.crs}, dtype {ds.dtypes[0]}")
                    print(f"  value range {band.min()} .. {band.max()}; values above 100 (land/missing codes): "
                          f"{sorted(set(np.unique(band[band > 100]).tolist()))[:6]}")
                    if ds.crs is None:
                        print("  WARNING: no CRS in the GeoTIFF; live.py will assume EPSG:3412")
                os.replace(tmp, os.path.join(LIVE, "ice_latest.tif"))
                with open(os.path.join(LIVE, "ice_latest.json"), "w") as f:
                    json.dump({"date": str(day), "source": "Univ. of Bremen AMSR2 ASI 6.25 km " + ver, "url": url}, f)
                return f"ice for {day}" + ("" if back == 0 else f" ({back} days old: today's file is not published yet)")
            except Exception as e:  # not published yet, wrong version name, or no network
                last_err = f"{type(e).__name__}: {e}"
    raise RuntimeError(f"no Bremen file in the last 8 days. Last error: {last_err}")


def step_icebergs():
    dest = os.path.join(BERGS, f"nic_live_{dt.date.today():%Y%m%d}.csv")
    get("https://usicecenter.gov/File/DownloadCurrent?pId=134", dest)
    head = open(dest, "rb").read(400)
    if head.lstrip().startswith((b"%PDF", b"<")):
        os.remove(dest)
        raise RuntimeError("that link did not return a CSV. Open https://usicecenter.gov/Products/AntarcIcebergs, "
                           f"download the 'Iceberg CSV File' and save it into {BERGS} as nic_YYYYMMDD.csv (today's date)")
    print("  first line:", head.decode("utf-8", "ignore").splitlines()[0][:160])
    return f"icebergs -> {os.path.basename(dest)}"


def step_wind():
    from ecmwf.opendata import Client
    target = os.path.join(WIND, "ecmwf_latest.grib2")
    res = Client(source="azure").retrieve(type="fc", param=["10u", "10v"], step=[0, 24], target=target)
    return f"wind -> {os.path.basename(target)} (forecast run {getattr(res, 'datetime', '')})"


def step_sst():
    import copernicusmarine as cm
    end = dt.date.today()
    kw = dict(dataset_id="cmems_mod_glo_phy-thetao_anfc_0.083deg_P1D-m", variables=["thetao"],
              minimum_longitude=-180, maximum_longitude=180, minimum_latitude=-80, maximum_latitude=-45,
              minimum_depth=0, maximum_depth=1, start_datetime=f"{end - dt.timedelta(days=2)}T00:00:00",
              end_datetime=f"{end}T00:00:00", output_filename="sst_latest.nc", output_directory=LIVE)
    try:
        cm.subset(overwrite=True, **kw)
    except TypeError:  # older copernicusmarine versions
        cm.subset(force_download=True, **kw)
    return "sst -> sst_latest.nc"


def step_icemodel():
    """Copernicus global analysis+forecast: ice concentration, thickness, drift. Model output (not satellite), 10-day forecast, works in summer."""
    import copernicusmarine as cm
    d0 = dt.date.today()
    kw = dict(dataset_id="cmems_mod_glo_phy_anfc_0.083deg_P1D-m", variables=["siconc", "sithick", "usi", "vsi"],
              minimum_longitude=-180, maximum_longitude=180, minimum_latitude=-80, maximum_latitude=-45,
              start_datetime=f"{d0}T00:00:00", end_datetime=f"{d0 + dt.timedelta(days=3)}T00:00:00",
              output_filename="ice_forecast.nc", output_directory=LIVE)
    try:
        cm.subset(overwrite=True, **kw)
    except TypeError:
        cm.subset(force_download=True, **kw)
    return "icemodel -> ice_forecast.nc (siconc, sithick, usi, vsi, today +3 days)"


def step_currents():
    """Copernicus analysis+forecast surface currents (uo, vo) used by the core router and iceberg drift."""
    import copernicusmarine as cm
    d0 = dt.date.today()
    kw = dict(dataset_id="cmems_mod_glo_phy-cur_anfc_0.083deg_P1D-m", variables=["uo", "vo"],
              minimum_longitude=-180, maximum_longitude=180, minimum_latitude=-80, maximum_latitude=-45,
              minimum_depth=0, maximum_depth=1, start_datetime=f"{d0}T00:00:00",
              end_datetime=f"{d0 + dt.timedelta(days=1)}T00:00:00", output_filename="currents_latest.nc", output_directory=LIVE)
    try:
        cm.subset(overwrite=True, **kw)
    except TypeError:
        cm.subset(force_download=True, **kw)
    return "currents -> currents_latest.nc (uo, vo)"


STEPS = {"ice": step_ice, "icebergs": step_icebergs, "wind": step_wind, "sst": step_sst, "icemodel": step_icemodel, "currents": step_currents}

if __name__ == "__main__":
    wanted = [a for a in sys.argv[1:] if a in STEPS] or list(STEPS)
    for name in wanted:
        print(f"[{name}] ...")
        try:
            results[name] = "OK   " + STEPS[name]()
        except Exception as e:
            results[name] = f"FAIL {type(e).__name__}: {e}"
    print("\n===== SUMMARY =====")
    for k, v in results.items():
        print(f"{k:9s} {v}")
    print("\nThen restart the API and open Live mode. Check:  http://localhost:8000/live/status")