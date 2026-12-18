# Species Distribution Modeling of Mountain Lion (*Puma concolor*) in the USA

## Description

This project develops a geospatial Species Distribution Modeling (SDM) framework to analyze and visualize the potential habitat distribution of Mountain Lions (*Puma concolor*) across the United States.

The framework integrates machine learning, environmental variables, and geospatial visualization to estimate habitat suitability and identify potential ecological distribution patterns.

It combines Random Forest classification, environmental feature analysis, interactive Folium mapping, and USA state boundary visualization to produce interpretable spatial outputs.

## Objectives

- Analyze Mountain Lion occurrence and background records.
- Evaluate environmental factors influencing habitat suitability.
- Develop machine learning-based habitat prediction models.
- Generate continuous habitat suitability maps.
- Visualize observed and predicted distributions geographically.
- Evaluate classification performance through spatial visualization.
- Provide interactive maps for ecological exploration.

## Methodology

1. **Data Preparation:** Load species occurrence and environmental datasets.
2. **Environmental Analysis:** Process temperature, precipitation, elevation, and land-cover variables.
3. **Machine Learning:** Train a Random Forest classifier.
4. **Habitat Prediction:** Estimate habitat suitability probabilities.
5. **Interactive Mapping:** Generate Folium heatmaps and clustered occurrence markers.
6. **Geospatial Visualization:** Overlay predicted distributions on USA state boundaries.
7. **Model Evaluation:** Visualize true positives, true negatives, false positives, and false negatives.

## Visualization Outputs

### 1. Interactive Habitat Suitability Map
Displays a geographic heatmap of predicted habitat suitability with interactive occurrence markers.

### 2. Observed Occurrence Map
Distinguishes observed presence records from background or absence records.

### 3. Environmental Habitat Suitability
Visualizes continuous model-predicted suitability values on a geographic map.

### 4. Predicted Distribution Map
Displays predicted suitable and unsuitable locations using a classification threshold.

### 5. Spatial Model Evaluation
Maps classification outcomes, including true positives, true negatives, false positives, and false negatives.

## Technologies and Tools

- Python
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Folium
- GeoJSON
- MarkerCluster
- HeatMap
- Geographic data visualization

## Applications

- Wildlife conservation and management
- Habitat suitability assessment
- Biodiversity monitoring
- Ecological research
- Environmental planning
- Species distribution analysis

## Future Work

- Integrate real-time GBIF occurrence records.
- Incorporate WorldClim environmental datasets.
- Apply MaxEnt and advanced ensemble learning.
- Implement spatial cross-validation.
- Investigate climate change impacts on habitat distribution.
- Extend the framework to multiple species.

## Author

Srikanth Shanmugam

GitHub: https://github.com/srikth

