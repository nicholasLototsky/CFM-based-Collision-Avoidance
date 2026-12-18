import pandas as pd
from math import radians, cos, sin, asin, sqrt
import colorsys
from pathlib import Path
import folium

center_lat = 33.76945
center_lon = -118.16689
max_altitude = 19000 / 3.28 # meters
range = 45 # km

output_directory = "KLGB Data Generation/Output Trajectories/"
input_directory = Path("KLGB Data Generation/Raw Data/2022-06-27/")

load_data = True

def haversine(lat1, lon1, lat2, lon2):
    """
    Calculate the great circle distance between two points 
    on the earth (specified in decimal degrees)
    """

    # convert decimal degrees to radians 
    lat1, lon1, lat2, lon2 = map(radians, [lat1, lon1, lat2, lon2])

    # haversine formula 
    dlon = lon2 - lon1 
    dlat = lat2 - lat1 
    a = sin(dlat/2)**2 + cos(lat1) * cos(lat2) * sin(dlon/2)**2
    c = 2 * asin(sqrt(a)) 
    r = 6371 # Radius of earth in kilometers.
    return c * r

if load_data:
    for file_path in input_directory.glob("*.csv"):
        date_str = file_path.stem.split("_")[-1]
        print(f"Processing file: {file_path.name} (Date: {date_str})")
        data = pd.read_csv(file_path)
        
        filtered_data = data[
            (data['geoaltitude'] <= max_altitude) &
            (data.apply(lambda row: haversine(center_lat, center_lon, row['lat'], row['lon']), axis=1) <= range) &
            (data['onground'] == False)
        ]
        
        # Group tracks by callsign
        grouped = filtered_data.groupby('callsign', sort=True).apply(lambda x: x.sort_values('time')).reset_index(drop=False)
        
        for callsign, group in grouped.groupby('callsign'):
            grouped[grouped['callsign'] == callsign].to_csv(output_directory + f"{callsign}_track_{date_str}.csv", index=False)
        
print("Data processing complete. Filtered tracks saved to output directory.")
# Center map near Long Beach Airport
satellite_map = folium.Map(
    location=[center_lat, center_lon],
    zoom_start=11,
    tiles=None
)

# Add satellite imagery
folium.TileLayer(
    tiles=(
        "https://server.arcgisonline.com/ArcGIS/rest/services/"
        "World_Imagery/MapServer/tile/{z}/{y}/{x}"
    ),
    attr="Esri World Imagery",
    name="Satellite",
    overlay=False,
    control=True
).add_to(satellite_map)

track_files = sorted(Path(output_directory).glob("*.csv"))

for track_number, file_path in enumerate(track_files):
    track = pd.read_csv(file_path)

    # Remove invalid coordinates
    track = track.dropna(subset=["lat", "lon"])

    # Sort points chronologically, if time is available
    if "time" in track.columns:
        track = track.sort_values("time")

    coordinates = track[["lat", "lon"]].values.tolist()

    if not coordinates:
        continue

    # Generate a distinct color for each track.
    red, green, blue = colorsys.hsv_to_rgb(
        track_number / max(len(track_files), 1),
        0.85,
        0.95
    )
    track_color = "#{:02x}{:02x}{:02x}".format(
        round(red * 255),
        round(green * 255),
        round(blue * 255)
    )

    folium.PolyLine(
        locations=coordinates,
        color=track_color,
        weight=3,
        opacity=0.8,
        tooltip=file_path.stem
    ).add_to(satellite_map)

    # Add a marker for every coordinate in the track.
    for point_number, coordinate in enumerate(coordinates, start=1):
        tooltip = f"{file_path.stem} - point {point_number}"
        if "time" in track.columns:
            tooltip += f" - time: {track.iloc[point_number - 1]['time']}"

        folium.CircleMarker(
            location=coordinate,
            radius=4,
            color=track_color,
            fill=True,
            fill_color=track_color,
            fill_opacity=0.9,
            tooltip=tooltip
        ).add_to(satellite_map)

folium.LayerControl().add_to(satellite_map)

satellite_map.save("trajectory_satellite_map.html")
print("Map saved to trajectory_satellite_map.html")

