from ecmwf.opendata import Client
from pathlib import Path


OUTPUT_DIR = Path("./data/raw/weather_live")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "ecmwf_latest.grib2"


print("=" * 60)
print("ECMWF LIVE WEATHER DOWNLOAD")
print("=" * 60)


# Use AWS instead of the busy ECMWF portal
client = Client(
    source="aws"
)

try:
    result = client.retrieve(

        # Latest available forecast
        # Do NOT manually specify today's date.
        # ECMWF will find the latest available run.

        time=0,

        stream="oper",

        type="fc",

        # Forecast hours
        step=[0, 24, 48, 72, 96],

        # 10-metre wind
        param=[
            "10u",
            "10v"
        ],

        target=str(OUTPUT_FILE)
    )
except Exception as e:
    print("Download failed:", e)
    raise


print()
print("=" * 60)
print("DOWNLOAD COMPLETE")
print("=" * 60)

print("Forecast run:", result.datetime)
print("File:", OUTPUT_FILE)
print("Size:", round(
    OUTPUT_FILE.stat().st_size / (1024 * 1024), 2
), "MB")