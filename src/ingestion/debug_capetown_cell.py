import numpy as np

lat_1d = np.load("models_saved/live_lat_grid.npy")
lon_1d = np.load("models_saved/live_lon_grid.npy")

print("Latitude range in data:", lat_1d.min(), lat_1d.max())
print("Longitude range in data:", lon_1d.min(), lon_1d.max())

cape_town_lat, cape_town_lon = -33.9249, 18.4241
print(f"\nCape Town: {cape_town_lat}, {cape_town_lon}")
print("Is Cape Town's latitude within data range?", lat_1d.min() <= cape_town_lat <= lat_1d.max())