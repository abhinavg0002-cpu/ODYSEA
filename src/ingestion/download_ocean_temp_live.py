import copernicusmarine
from datetime import date, timedelta

today = date.today()

copernicusmarine.subset(
    dataset_id="cmems_mod_glo_phy-thetao_anfc_0.083deg_P1D-m",
    variables=["thetao"],
    minimum_longitude=-180, maximum_longitude=180,
    minimum_latitude=-90, maximum_latitude=-60,
    minimum_depth=0, maximum_depth=10,
    start_datetime=(today - timedelta(days=2)).isoformat(),
    end_datetime=(today + timedelta(days=5)).isoformat(),
    output_directory="./data/raw/ocean_live",
    output_filename="ocean_temp_live.nc"
)
print("Ocean temperature download complete")