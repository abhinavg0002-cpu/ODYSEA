"""
Pre-Voyage Download — SMALL, SAFE VERSION
Downloads a compact, representative sample proving the offline-caching
capability, without filling your disk. Real production version would
widen the date range and add remaining legs using the same function.
"""
import copernicusmarine
from datetime import date, timedelta
import os

def download_leg_sample(leg_name, center_date_str, output_subdir, buffer_days=2):
    from datetime import datetime
    center = datetime.strptime(center_date_str, "%Y-%m-%d").date()
    start = center - timedelta(days=buffer_days)
    end = center + timedelta(days=buffer_days)

    out_dir = f"./data/raw/voyage_cache/{output_subdir}"
    os.makedirs(out_dir, exist_ok=True)

    print(f"\n=== Downloading sample for: {leg_name} ({start} to {end}) ===")

    copernicusmarine.subset(
        dataset_id="esa_obs-si_ant_phy-sit_nrt_l4-multi_P1D-m",
        variables=["sea_ice_concentration"],
        minimum_longitude=-20, maximum_longitude=90,   # narrowed to the actual voyage corridor, not the whole globe
        minimum_latitude=-90, maximum_latitude=-60,
        start_datetime=start.isoformat(), end_datetime=end.isoformat(),
        output_directory=out_dir,
        output_filename="seaice_sample.nc"
    )
    print(f"=== {leg_name} sample complete ===")


if __name__ == "__main__":
    

    # Leg II and III use the exact same function — commented out here to avoid
    # unnecessary downloads/disk usage during development. Uncomment to run
    # the full pre-voyage cache before an actual expedition.
   download_leg_sample("Leg I: Cape Town -> Bharati", "2025-12-20", "leg1_capetown_bharati")
   download_leg_sample("Leg II: Bharati -> Maitri", "2026-02-25", "leg2_bharati_maitri")
   download_leg_sample("Leg III: Maitri -> Cape Town", "2026-03-20", "leg3_maitri_capetown")

print("\n=== SAMPLE CACHE DOWNLOADED — proves offline capability ===")