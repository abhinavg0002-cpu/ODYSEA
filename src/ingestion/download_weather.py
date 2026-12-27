import cdsapi

c = cdsapi.Client()
c.retrieve(
    'reanalysis-era5-single-levels',
    {
        'product_type': 'reanalysis',
        'variable': [
            '10m_u_component_of_wind',
            '10m_v_component_of_wind',
            'mean_sea_level_pressure',
        ],
        'year': '2023',
        'month': '07',
        'day': [f'{d:02d}' for d in range(1, 32)],
        'time': ['00:00', '06:00', '12:00', '18:00'],
        'area': [-60, -180, -80, 180],   # North, West, South, East — matches your ocean data range
        'format': 'netcdf',
    },
    './data/raw/weather/era5_july2023.nc'
)
print("Download complete")