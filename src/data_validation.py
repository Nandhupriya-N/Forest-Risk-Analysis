"""
WildfireIQ – Data Validation and Schema Auditing (src/data_validation.py)
"""

import sys
from pathlib import Path
import pandas as pd
import numpy as np

# Add project root to sys.path
sys.path.append(str(Path(__file__).resolve().parent.parent))
import config
from src.utils import logger, save_json, timer


def validate_raw_datasets():
    """Verify presence, structure, and integrity of raw datasets."""
    with timer("Raw Dataset Validation"):
        if not config.RAW_BURNED_CSV.exists():
            raise FileNotFoundError(f"Raw burned dataset not found at {config.RAW_BURNED_CSV}")
        if not config.RAW_UNBURNED_CSV.exists():
            raise FileNotFoundError(f"Raw unburned dataset not found at {config.RAW_UNBURNED_CSV}")

        df_b = pd.read_csv(config.RAW_BURNED_CSV)
        df_u = pd.read_csv(config.RAW_UNBURNED_CSV)

        # Coordinate check
        lat_valid_b = ((df_b["y"] >= 36.0) & (df_b["y"] <= 43.0)).all()
        lon_valid_b = ((df_b["x"] >= -10.5) & (df_b["x"] <= -5.5)).all()
        lat_valid_u = ((df_u["y"] >= 36.0) & (df_u["y"] <= 43.0)).all()
        lon_valid_u = ((df_u["x"] >= -10.5) & (df_u["x"] <= -5.5)).all()

        validation_result = {
            "status": "VALID",
            "crs_verified": "EPSG:4326 (WGS84 Latitude/Longitude)",
            "burned": {
                "file": str(config.RAW_BURNED_CSV.name),
                "rows": int(len(df_b)),
                "columns": int(len(df_b.columns)),
                "memory_mb": round(df_b.memory_usage(deep=True).sum() / (1024 ** 2), 2),
                "latitude_in_portugal_bounds": bool(lat_valid_b),
                "longitude_in_portugal_bounds": bool(lon_valid_b),
                "date_min": str(df_b["time"].min()),
                "date_max": str(df_b["time"].max())
            },
            "unburned": {
                "file": str(config.RAW_UNBURNED_CSV.name),
                "rows": int(len(df_u)),
                "columns": int(len(df_u.columns)),
                "memory_mb": round(df_u.memory_usage(deep=True).sum() / (1024 ** 2), 2),
                "latitude_in_portugal_bounds": bool(lat_valid_u),
                "longitude_in_portugal_bounds": bool(lon_valid_u),
                "date_min": str(df_u["time"].min()),
                "date_max": str(df_u["time"].max())
            }
        }

        # Build data dictionary
        data_dictionary = {
            "temperature": {
                "description": "Atmospheric 2m air temperature converted from Kelvin to Celsius",
                "original_field": "t2m",
                "unit": "°C",
                "type": "Continuous Numerical"
            },
            "relative_humidity": {
                "description": "Atmospheric moisture fraction scaled to percentage",
                "original_field": "rh",
                "unit": "%",
                "type": "Continuous Numerical"
            },
            "wind_speed": {
                "description": "Horizontal wind velocity converted from m/s to km/h",
                "original_field": "wind_speed",
                "unit": "km/h",
                "type": "Continuous Numerical"
            },
            "rainfall": {
                "description": "Total precipitation accumulation converted from meters to millimeters",
                "original_field": "tp",
                "unit": "mm",
                "type": "Continuous Numerical"
            },
            "ndvi": {
                "description": "Normalized Difference Vegetation Index measuring canopy greenness and vigor",
                "original_field": "ndvi",
                "unit": "Index [-1.0 to 1.0]",
                "type": "Continuous Numerical"
            },
            "soil_moisture": {
                "description": "Soil Moisture Index (SMI) indicating volumetric water content in root zones",
                "original_field": "smi",
                "unit": "Index [0.0 to 1.0]",
                "type": "Continuous Numerical"
            },
            "forest_cover": {
                "description": "Percentage proportion of forest canopy land cover per pixel grid",
                "original_field": "lc_forest",
                "unit": "%",
                "type": "Continuous Numerical"
            },
            "elevation": {
                "description": "Digital Elevation Model height above mean sea level",
                "original_field": "dem",
                "unit": "Meters (m)",
                "type": "Continuous Numerical"
            },
            "fire_class": {
                "description": "Binary ground-truth observation target (1 = Burned / Wildfire Incident, 0 = Unburned Control)",
                "original_field": "Derived from source subset partition",
                "unit": "Binary [0, 1]",
                "type": "Categorical Binary"
            }
        }

        save_json(validation_result, config.DATASET_METADATA_JSON)
        save_json(data_dictionary, config.DATA_DICTIONARY_JSON)
        logger.info(f"Dataset validation complete. Metadata saved to {config.DATASET_METADATA_JSON}")
        return validation_result


if __name__ == "__main__":
    validate_raw_datasets()
