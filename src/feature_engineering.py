"""
WildfireIQ – Feature Engineering & Environmental Interaction Indices (src/feature_engineering.py)
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parent.parent))
import config
from src.utils import logger, timer


def compute_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Computes scientifically grounded, non-leaking environmental features:
    1. Season: Meteorological season (Winter: 12,1,2; Spring: 3,4,5; Summer: 6,7,8; Autumn: 9,10,11)
    2. Vapor Pressure Deficit Proxy (VPD): Quantifies atmospheric drying power
       VPD ≈ 0.61078 * exp((17.27 * T) / (T + 237.3)) * (1 - RH/100)  [in kPa]
    3. Fire Weather Index Proxy (FWI_proxy): Wind-enhanced dryness
       FWI_proxy = (Wind_Speed * Temperature) / (Relative_Humidity + 1.0)
    4. Fuel Desiccation Index (FDI): Interaction between soil moisture deficit and vegetation
       FDI = (1.0 - Soil_Moisture) * Forest_Cover
    5. Vegetation-Moisture Buffer (VMB):
       VMB = NDVI * Soil_Moisture
    """
    df_feat = df.copy()

    # 1. Season
    def get_season(month):
        if month in [12, 1, 2]:
            return "Winter"
        elif month in [3, 4, 5]:
            return "Spring"
        elif month in [6, 7, 8]:
            return "Summer"
        else:
            return "Autumn"

    df_feat["season"] = df_feat["month"].apply(get_season)

    # 2. Vapor Pressure Deficit (VPD in kPa)
    # Saturation vapor pressure es (kPa) = 0.61078 * exp(17.27 * T / (T + 237.3))
    temp_c = df_feat["temperature"].fillna(df_feat["temperature"].median())
    rh_pct = df_feat["relative_humidity"].fillna(df_feat["relative_humidity"].median())
    es = 0.61078 * np.exp((17.27 * temp_c) / (temp_c + 237.3))
    ea = es * (rh_pct / 100.0)
    df_feat["vpd"] = (es - ea).clip(lower=0.0).round(3)

    # 3. Fire Weather Proxy: Wind-Dryness Interaction
    wind = df_feat["wind_speed"].fillna(df_feat["wind_speed"].median())
    df_feat["wind_dryness_index"] = ((wind * temp_c.clip(lower=0.0)) / (rh_pct + 1.0)).round(3)

    # 4. Fuel Desiccation Index (FDI)
    smi = df_feat["soil_moisture"].fillna(df_feat["soil_moisture"].median())
    forest = df_feat["forest_cover"].fillna(df_feat["forest_cover"].median())
    df_feat["fuel_desiccation_index"] = ((1.0 - smi) * forest).round(2)

    # 5. Vegetation Moisture Buffer
    ndvi = df_feat["ndvi"].fillna(df_feat["ndvi"].median())
    df_feat["vegetation_moisture_buffer"] = (ndvi * smi).round(3)

    return df_feat


if __name__ == "__main__":
    df = pd.read_csv(config.PROCESSED_DATA_CSV)
    df_eng = compute_engineered_features(df)
    logger.info(f"Engineered features computed. Shape: {df_eng.shape}")
    print(df_eng[["temperature", "relative_humidity", "vpd", "wind_dryness_index", "fuel_desiccation_index"]].head())
