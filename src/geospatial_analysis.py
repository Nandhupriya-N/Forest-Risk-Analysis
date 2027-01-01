"""
WildfireIQ – Geospatial Analytics & Spatial Distribution Engine (src/geospatial_analysis.py)
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parent.parent))
import config
from src.utils import logger, timer, save_json


def analyze_spatial_distributions(df: pd.DataFrame) -> dict:
    """Computes regional coordinates, bounding boxes, and fire clustering statistics."""
    with timer("Geospatial Analytics"):
        fire_df = df[df[config.TARGET_COL] == 1]

        # Mainland Portugal Regions breakdown by latitude
        # North: > 40.5°N (Porto, Braga, Vila Real, Bragança, Viana do Castelo)
        # Center: 39.2°N to 40.5°N (Coimbra, Castelo Branco, Leiria, Santarém)
        # South: < 39.2°N (Alentejo, Algarve, Setúbal)

        def assign_region(lat):
            if lat >= 40.5:
                return "Northern Portugal"
            elif lat >= 39.2:
                return "Central Portugal"
            else:
                return "Southern Portugal"

        df_with_reg = df.copy()
        df_with_reg["region"] = df_with_reg["latitude"].apply(assign_region)

        regional_breakdown = {}
        for reg in ["Northern Portugal", "Central Portugal", "Southern Portugal"]:
            sub = df_with_reg[df_with_reg["region"] == reg]
            f_sub = sub[sub[config.TARGET_COL] == 1]
            regional_breakdown[reg] = {
                "total_observations": int(len(sub)),
                "fire_observations": int(len(f_sub)),
                "fire_percentage": round(float(len(f_sub) / len(sub) * 100), 2) if len(sub) > 0 else 0,
                "mean_temperature": round(float(sub["temperature"].mean()), 2),
                "mean_relative_humidity": round(float(sub["relative_humidity"].mean()), 2),
                "mean_forest_cover": round(float(sub["forest_cover"].mean()), 2),
                "mean_elevation": round(float(sub["elevation"].mean()), 1)
            }

        geospatial_summary = {
            "bounding_box": {
                "min_latitude": round(float(df["latitude"].min()), 4),
                "max_latitude": round(float(df["latitude"].max()), 4),
                "min_longitude": round(float(df["longitude"].min()), 4),
                "max_longitude": round(float(df["longitude"].max()), 4)
            },
            "fire_centroid": {
                "latitude": round(float(fire_df["latitude"].mean()), 4),
                "longitude": round(float(fire_df["longitude"].mean()), 4)
            },
            "regional_breakdown": regional_breakdown
        }

        save_json(geospatial_summary, config.REPORTS_DIR / "geospatial_summary.json")
        logger.info("Geospatial summary saved successfully.")
        return geospatial_summary


if __name__ == "__main__":
    df = pd.read_csv(config.PROCESSED_DATA_CSV)
    res = analyze_spatial_distributions(df)
    print(res["regional_breakdown"])
