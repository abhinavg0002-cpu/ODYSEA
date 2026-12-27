import copernicusmarine

copernicusmarine.subset(
    dataset_id="cmems_mod_glo_phy_anfc_merged-uv_PT1H-i",
    variables=["uo", "vo"],
    minimum_longitude=-180, maximum_longitude=180,
    minimum_latitude=-90, maximum_latitude=-60,
    minimum_depth=0, maximum_depth=10,
    start_datetime="2026-09-06", end_datetime="2026-09-10",
    output_directory="./data/raw/ocean_live",
    output_filename="ocean_currents_matched.nc"
)
print("Currents matched download complete")