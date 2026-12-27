import earthaccess
import datetime

earthaccess.login()

# Use the last 30 days of REAL, current data instead of a fixed 2023 month
end_date = datetime.date.today()
start_date = end_date - datetime.timedelta(days=30)

results = earthaccess.search_data(
    short_name="NSIDC-0803",
    version="2",
    temporal=(start_date.isoformat(), end_date.isoformat()),
    bounding_box=(-180, -90, 180, -60)
)

print(f"Found {len(results)} files")
earthaccess.download(results, "./data/raw/sea_ice_nrt")