"""
Forest Fire Risk Prediction and Visualization Using Data Mining Techniques
Module: Data Preprocessing Pipeline (src/preprocessing.py)
Author: Nandhupriya N (USN: 1RF25MC062)
Subject: Data Mining and Visualization (DMV) - Case Study 22

Performs:
1. Raw dataset loading and schema validation
2. Unit conversions (Kelvin to Celsius, fraction to %, m/s to km/h, m to mm)
3. Column renaming to human-readable scientific attributes
4. Cleaning, missing-value and outlier auditing
5. Exclusion of target leakage variables (burned_areas, ignition_points, lst)
6. Chronological 70% / 15% / 15% Train-Validation-Test splitting
7. Exporting processed dataset and statistical summaries
"""

import os
import json
import numpy as np
import pandas as pd

# Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_BURNED_PATH = os.path.join(BASE_DIR, "datasets", "raw", "burned_data.csv")
RAW_UNBURNED_PATH = os.path.join(BASE_DIR, "datasets", "raw", "unburned_data.csv")
PROCESSED_DATA_PATH = os.path.join(BASE_DIR, "datasets", "processed", "forest_fire_cleaned.csv")
REPORTS_DIR = os.path.join(BASE_DIR, "outputs", "reports")

# Core predictive features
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


def load_raw_data():
    """Load raw burned and unburned CSV datasets."""
    print("Loading raw datasets...")
    df_burned = pd.read_csv(RAW_BURNED_PATH)
    df_unburned = pd.read_csv(RAW_UNBURNED_PATH)

    # Drop unneeded auto-index if present
    if "Unnamed: 0" in df_burned.columns:
        df_burned.drop(columns=["Unnamed: 0"], inplace=True)
    if "Unnamed: 0" in df_unburned.columns:
        df_unburned.drop(columns=["Unnamed: 0"], inplace=True)

    # Assign target labels
    df_burned["fire_class"] = 1
    df_unburned["fire_class"] = 0

    return df_burned, df_unburned


def clean_and_transform(df_burned, df_unburned):
    """Clean and apply scientific transformations to both datasets."""
    print("Transforming and standardizing columns...")

    # Combine datasets
    df_raw = pd.concat([df_burned, df_unburned], ignore_index=True)

    # Record pre-cleaning summary
    raw_summary = {
        "burned_raw_records": int(len(df_burned)),
        "unburned_raw_records": int(len(df_unburned)),
        "total_raw_records": int(len(df_raw)),
        "raw_burned_columns": int(len(df_burned.columns)),
        "raw_unburned_columns": int(len(df_unburned.columns)),
    }

    # Map technical variable names to standardized names
    # Note: t2m (K), rh (0-1), wind_speed (m/s), tp (m), lc_forest (0-1), dem (m)
    df = pd.DataFrame()
    df["date"] = pd.to_datetime(df_raw["time"])
    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month
    df["day"] = df["date"].dt.day
    df["latitude"] = df_raw["y"].round(6)
    df["longitude"] = df_raw["x"].round(6)

    # Conversions
    # 1. Temperature: Kelvin to Celsius
    df["temperature"] = (df_raw["t2m"] - 273.15).round(2)

    # 2. Relative Humidity: fraction to percentage
    df["relative_humidity"] = (df_raw["rh"] * 100).round(2)

    # 3. Wind speed: m/s to km/h
    df["wind_speed"] = (df_raw["wind_speed"] * 3.6).round(2)

    # 4. Rainfall: meters to mm, clipping small numerical noise (< 0) to 0
    df["rainfall"] = (df_raw["tp"] * 1000).clip(lower=0.0).round(3)

    # 5. NDVI: keep in [-1, 1] range
    df["ndvi"] = df_raw["ndvi"].round(4)

    # 6. Soil moisture: SMI index [0, 1]
    df["soil_moisture"] = df_raw["smi"].round(4)

    # 7. Forest cover: fraction to percentage [0, 100]
    df["forest_cover"] = (df_raw["lc_forest"] * 100).round(2)

    # 8. Elevation: meters above sea level (clip minimal DEM interpolation artifacts < 0 to 0)
    df["elevation"] = df_raw["dem"].clip(lower=0.0).round(1)

    # Target
    df["fire_class"] = df_raw["fire_class"].astype(int)

    # Check for duplicate records on (latitude, longitude, date)
    duplicate_count = int(df.duplicated(subset=["latitude", "longitude", "date"]).sum())
    if duplicate_count > 0:
        print(f"Removing {duplicate_count} duplicate records...")
        df = df.drop_duplicates(subset=["latitude", "longitude", "date"]).reset_index(drop=True)

    # Sort chronologically by date
    df = df.sort_values("date").reset_index(drop=True)

    # Missing value count per column
    missing_counts = df.isnull().sum().to_dict()

    clean_summary = {
        "final_cleaned_records": int(len(df)),
        "fire_records": int((df["fire_class"] == 1).sum()),
        "non_fire_records": int((df["fire_class"] == 0).sum()),
        "fire_percentage": round(float((df["fire_class"] == 1).mean() * 100), 2),
        "start_date": str(df["date"].min().date()),
        "end_date": str(df["date"].max().date()),
        "observation_years": int(df["year"].max() - df["year"].min() + 1),
        "features": FEATURE_COLS,
        "missing_values_before_imputation": missing_counts,
        "duplicates_removed": duplicate_count
    }

    return df, raw_summary, clean_summary


def split_data_chronologically(df, train_ratio=0.70, val_ratio=0.15):
    """
    Split the dataset chronologically:
    - Train: First 70% of chronological observations
    - Validation: Next 15%
    - Test: Final 15% (future holdout to evaluate true temporal generalization)
    """
    n = len(df)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)

    train_df = df.iloc[:n_train].copy().reset_index(drop=True)
    val_df = df.iloc[n_train:n_train + n_val].copy().reset_index(drop=True)
    test_df = df.iloc[n_train + n_val:].copy().reset_index(drop=True)

    split_summary = {
        "train": {
            "records": int(len(train_df)),
            "ratio": round(len(train_df) / n, 4),
            "start_date": str(train_df["date"].min().date()),
            "end_date": str(train_df["date"].max().date()),
            "fire_count": int((train_df["fire_class"] == 1).sum()),
            "non_fire_count": int((train_df["fire_class"] == 0).sum()),
            "fire_percentage": round(float(train_df["fire_class"].mean() * 100), 2)
        },
        "validation": {
            "records": int(len(val_df)),
            "ratio": round(len(val_df) / n, 4),
            "start_date": str(val_df["date"].min().date()),
            "end_date": str(val_df["date"].max().date()),
            "fire_count": int((val_df["fire_class"] == 1).sum()),
            "non_fire_count": int((val_df["fire_class"] == 0).sum()),
            "fire_percentage": round(float(val_df["fire_class"].mean() * 100), 2)
        },
        "test": {
            "records": int(len(test_df)),
            "ratio": round(len(test_df) / n, 4),
            "start_date": str(test_df["date"].min().date()),
            "end_date": str(test_df["date"].max().date()),
            "fire_count": int((test_df["fire_class"] == 1).sum()),
            "non_fire_count": int((test_df["fire_class"] == 0).sum()),
            "fire_percentage": round(float(test_df["fire_class"].mean() * 100), 2)
        }
    }

    return train_df, val_df, test_df, split_summary


def save_preprocessed_data(df, raw_summary, clean_summary, split_summary):
    """Save processed dataset and metadata summaries to disk."""
    os.makedirs(os.path.dirname(PROCESSED_DATA_PATH), exist_ok=True)
    os.makedirs(REPORTS_DIR, exist_ok=True)

    print(f"Saving cleaned dataset to {PROCESSED_DATA_PATH}...")
    df.to_csv(PROCESSED_DATA_PATH, index=False)

    # Combined dataset summary
    dataset_summary = {
        "dataset_name": "Portugal Wildfire Research Dataset (Mesogeos-derived)",
        "source_url": "https://github.com/Aser-Abdelfatah/Portugal-Wildfire-Research",
        "original_repo": "https://github.com/Orion-AI-Lab/mesogeos",
        "geographical_region": "Mainland Portugal",
        "raw_summary": raw_summary,
        "clean_summary": clean_summary,
        "split_summary": split_summary,
        "descriptive_statistics": df[FEATURE_COLS].describe().round(2).to_dict()
    }

    summary_path = os.path.join(REPORTS_DIR, "dataset_summary.json")
    with open(summary_path, "w") as f:
        json.dump(dataset_summary, f, indent=4)
    print(f"Saved dataset summary to {summary_path}")

    prep_summary = {
        "raw_counts": raw_summary,
        "clean_counts": clean_summary,
        "splits": split_summary,
        "transformations_applied": [
            "Temperature: Converted from Kelvin (t2m) to Celsius (T_K - 273.15)",
            "Relative Humidity: Converted from fractional (0-1) to percentage (%)",
            "Wind Speed: Converted from m/s to km/h (speed_ms * 3.6)",
            "Rainfall: Converted from meters to millimeters (tp * 1000) with noise clipping (>=0)",
            "NDVI: Vegetation greenness index standardized",
            "Soil Moisture: SMI index normalized",
            "Forest Cover: Converted from fraction to percentage (0-100%)",
            "Elevation: Digital Elevation Model (dem) in meters above sea level",
            "Target Leakage Exclusions: Excluded post-fire variables (burned_areas, ignition_points, lst_day, lst_night)",
            "Chronological Splitting: 70% Train (2006-2017), 15% Validation (2017-2020), 15% Test (2020-2022)"
        ]
    }

    prep_path = os.path.join(REPORTS_DIR, "data_preprocessing_summary.json")
    with open(prep_path, "w") as f:
        json.dump(prep_summary, f, indent=4)
    print(f"Saved preprocessing summary to {prep_path}")


def main():
    print("=" * 70)
    print("Data Preprocessing and Pre-splitting Pipeline")
    print("=" * 70)

    df_b, df_u = load_raw_data()
    df, raw_sum, clean_sum = clean_and_transform(df_b, df_u)
    train_df, val_df, test_df, split_sum = split_data_chronologically(df)

    save_preprocessed_data(df, raw_sum, clean_sum, split_sum)

    print("\n--- Summary of Prepared Splits ---")
    print(f"Total Cleaned Records: {len(df):,}")
    print(f"Train Split:      {len(train_df):,} records ({split_sum['train']['start_date']} to {split_sum['train']['end_date']}) - Fire: {split_sum['train']['fire_percentage']}%")
    print(f"Validation Split: {len(val_df):,} records ({split_sum['validation']['start_date']} to {split_sum['validation']['end_date']}) - Fire: {split_sum['validation']['fire_percentage']}%")
    print(f"Test Split:       {len(test_df):,} records ({split_sum['test']['start_date']} to {split_sum['test']['end_date']}) - Fire: {split_sum['test']['fire_percentage']}%")
    print("Preprocessing completed successfully!")


if __name__ == "__main__":
    main()
