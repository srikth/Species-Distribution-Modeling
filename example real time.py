import folium
from folium.plugins import MarkerCluster, HeatMap
import pandas as pd
import numpy as np

# Initialize Map centered on the modeled area (USA West Coast/CA region)
m = folium.Map(location=[37.0, -119.0], zoom_start=6, control_scale=True, tiles="CartoDB positron")

# Group 1: Predicted Habitat Suitability Heatmap
# Filter out NaN values from our prediction grid
prediction_data = grid_df.dropna(subset=["suitability"])

heat_data = [
    [row["latitude"], row["longitude"], row["suitability"]]
    for idx, row in prediction_data.iterrows()
]

# Add continuous suitability Heatmap layer
suitability_heat = HeatMap(
    heat_data,
    name="Habitat Suitability Heatmap",
    min_opacity=0.15,
    max_val=1.0,
    radius=15,
    blur=10,
    gradient={0.2: 'blue', 0.4: 'cyan', 0.6: 'lime', 0.8: 'orange', 1.0: 'red'}
)
m.add_child(suitability_heat)

# Group 2: Interactive Presence/Absence Scatter Markers
marker_cluster = MarkerCluster(name="Observed Presence/Absence Records").add_to(m)

# Loop through original occurrence points and add markers
for idx, row in data.iterrows():
    lat, lon = row["latitude"], row["longitude"]
    is_present = int(row[target])
    
    color = "darkgreen" if is_present == 1 else "crimson"
    status = "Presence Observed" if is_present == 1 else "Background/Absence"
    
    # Popup with ecological metadata info
    popup_html = f"""
    <div style='font-family: Arial, sans-serif; font-size: 12px;'>
        <b>Status:</b> {status}<br>
        <b>Elevation:</b> {row['elevation']:.1f} m<br>
        <b>Precipitation:</b> {row['precipitation']:.1f} mm<br>
        <b>Temperature:</b> {row['temperature']:.1f} °C
    </div>
    """
    
    folium.CircleMarker(
        location=[lat, lon],
        radius=6,
        popup=folium.Popup(popup_html, max_width=250),
        color=color,
        fill=True,
        fill_color=color,
        fill_opacity=0.8
    ).add_to(marker_cluster)

# Allow user to toggle layers on and off in real-time
folium.LayerControl().add_to(m)

# Display the interactive map
m
