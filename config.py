"""
WildfireIQ – Forest Fire Risk Intelligence Platform
Central Configuration Module (config.py)
"""

import os
from pathlib import Path

# Base Paths
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "datasets"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
METADATA_DIR = DATA_DIR / "metadata"

MODELS_DIR = BASE_DIR / "models"
OUTPUTS_DIR = BASE_DIR / "outputs"
VIS_DIR = OUTPUTS_DIR / "visualizations"
INTERACTIVE_CHARTS_DIR = OUTPUTS_DIR / "interactive_charts"
REPORTS_DIR = OUTPUTS_DIR / "reports"
MAPS_DIR = OUTPUTS_DIR / "maps"
PREDICTIONS_DIR = OUTPUTS_DIR / "predictions"
LOGS_DIR = OUTPUTS_DIR / "logs"
SCREENSHOTS_DIR = OUTPUTS_DIR / "screenshots"

NOTEBOOKS_DIR = BASE_DIR / "notebooks"
DOCUMENTATION_DIR = BASE_DIR / "documentation"
TESTS_DIR = BASE_DIR / "tests"
ASSETS_DIR = BASE_DIR / "assets"

# File Paths
RAW_BURNED_CSV = RAW_DATA_DIR / "burned_data.csv"
RAW_UNBURNED_CSV = RAW_DATA_DIR / "unburned_data.csv"
PROCESSED_DATA_CSV = PROCESSED_DATA_DIR / "forest_fire_cleaned.csv"
PROCESSED_DATA_PARQUET = PROCESSED_DATA_DIR / "forest_fire_cleaned.parquet"
DATASET_METADATA_JSON = METADATA_DIR / "dataset_metadata.json"
DATA_DICTIONARY_JSON = METADATA_DIR / "data_dictionary.json"

MODEL_METADATA_JSON = MODELS_DIR / "model_metadata.json"
MODEL_COMPARISON_CSV = REPORTS_DIR / "model_comparison.csv"
MODEL_METRICS_JSON = REPORTS_DIR / "model_metrics.json"
CLASSIFICATION_REPORTS_TXT = REPORTS_DIR / "classification_reports.txt"
TEST_PREDICTIONS_CSV = PREDICTIONS_DIR / "test_predictions.csv"

# Dataset Source URLs
PRIMARY_BURNED_URL = (
    "https://raw.githubusercontent.com/Aser-Abdelfatah/Portugal-Wildfire-Research/main/"
    "Portugal_Dataset_Extraction/Datasets/Burned_Data/climatic_and_meteorological_data.csv"
)
PRIMARY_UNBURNED_URL = (
    "https://raw.githubusercontent.com/Aser-Abdelfatah/Portugal-Wildfire-Research/main/"
    "Portugal_Dataset_Extraction/Datasets/Non_Burned_Data/climatic_and_meteorological_data.csv"
)

# Core Feature Definitions
RAW_FEATURE_MAPPING = {
    "x": "longitude",
    "y": "latitude",
    "time": "date",
    "t2m": "temperature",
    "rh": "relative_humidity",
    "wind_speed": "wind_speed",
    "tp": "rainfall",
    "ndvi": "ndvi",
    "smi": "soil_moisture",
    "lc_forest": "forest_cover",
    "dem": "elevation",
    "fire_class": "fire_class"
}

FEATURE_COLS = [
    "temperature",
    "relative_humidity",
    "wind_speed",
    "rainfall",
    "ndvi",
    "soil_moisture",
    "forest_cover",
    "elevation"
]

TARGET_COL = "fire_class"

METADATA_COLS = [
    "date",
    "year",
    "month",
    "day",
    "latitude",
    "longitude"
]

# Physical and Domain Bounds for Validation
FEATURE_BOUNDS = {
    "temperature": (-10.0, 55.0, "°C"),
    "relative_humidity": (0.0, 100.0, "%"),
    "wind_speed": (0.0, 120.0, "km/h"),
    "rainfall": (0.0, 300.0, "mm"),
    "ndvi": (-1.0, 1.0, "index"),
    "soil_moisture": (0.0, 1.0, "index"),
    "forest_cover": (0.0, 100.0, "%"),
    "elevation": (0.0, 3000.0, "m")
}

DEFAULT_INPUTS = {
    "temperature": 25.5,
    "relative_humidity": 35.0,
    "wind_speed": 13.5,
    "rainfall": 0.05,
    "ndvi": 0.55,
    "soil_moisture": 0.45,
    "forest_cover": 55.0,
    "elevation": 450.0
}

# Color Palette Standards
COLORS = {
    "primary": "#14532D",
    "secondary": "#166534",
    "dark_bg": "#0F172A",
    "light_bg": "#F8FAFC",
    "card_bg": "#FFFFFF",
    "text_primary": "#0F172A",
    "text_secondary": "#64748B",
    "border": "#E2E8F0",
    "risk_low": "#22C55E",
    "risk_moderate": "#EAB308",
    "risk_high": "#F97316",
    "risk_very_high": "#DC2626",
    "class_0": "#166534",
    "class_1": "#DC2626"
}

# Map Configuration
PORTUGAL_CENTER = [39.6, -8.0]
DEFAULT_ZOOM = 7

# Random Seed
RANDOM_STATE = 42
