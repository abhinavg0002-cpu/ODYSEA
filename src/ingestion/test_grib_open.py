import cfgrib

FILE = "data/raw/weather_live/ecmwf_latest.grib2"

print("Opening:", FILE)
datasets = cfgrib.open_datasets(FILE)
print("Number of datasets found:", len(datasets))

for i, ds in enumerate(datasets):
    print(f"\n--- Dataset {i} ---")
    print("Variables:", list(ds.data_vars))
    print(ds.dims)