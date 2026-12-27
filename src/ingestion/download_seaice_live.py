import copernicusmarine
from datetime import date, timedelta

today = date.today()

copernicusmarine.subset(
    dataset_id="esa_obs-si_ant_phy-sit_nrt_l4-multi_P1D-m",
    variables=["sea_ice_concentration", "sea_ice_thickness"],
    minimum_longitude=-180, maximum_longitude=179.9,
    minimum_latitude=-90, maximum_latitude=-60,
    start_datetime=(today - timedelta(days=10)).isoformat(),
    end_datetime=(today - timedelta(days=1)).isoformat(),
    output_directory="./data/raw/sea_ice_live",
    output_filename="seaice_live.nc"
)
print("Sea ice download complete")