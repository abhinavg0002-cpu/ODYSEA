import earthaccess
earthaccess.login()

results = earthaccess.search_data(
    short_name="NSIDC-0803",
    version=2,   # integer, not "2"
    bounding_box=(-180, -90, 180, -60)
)
print(f"Found {len(results)} files")