import copernicusmarine

copernicusmarine.subset(
    dataset_id="esa_obs-si_ant_phy-sit_nrt_l4-multi_P1D-m",
    variables=["sea_ice_concentration"],
    minimum_longitude=-180, maximum_longitude=179.9,
    minimum_latitude=-90, maximum_latitude=-60,
    start_datetime="2025-12-01", end_datetime="2025-12-31",
    output_directory="./data/raw/voyage_cache/leg1_test_full_dec",
    output_filename="seaice_full_december.nc"
)
print("Full December test download complete")