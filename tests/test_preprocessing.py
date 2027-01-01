"""
WildfireIQ – Test Suite: Preprocessing & Leakage Prevention (tests/test_preprocessing.py)
"""

import sys
from pathlib import Path
import pandas as pd
import pytest

sys.path.append(str(Path(__file__).resolve().parent.parent))
import config


def test_processed_dataset_schema():
    assert config.PROCESSED_DATA_CSV.exists(), "Processed dataset must exist."
    df = pd.read_csv(config.PROCESSED_DATA_CSV)
    assert len(df) > 50000, "Cleaned dataset should have > 50,000 records."

    # Verify all feature columns are present
    for feat in config.FEATURE_COLS:
        assert feat in df.columns, f"Feature {feat} must be in cleaned dataset."
    assert config.TARGET_COL in df.columns, "Target column fire_class must be present."


def test_leakage_prevention():
    df = pd.read_csv(config.PROCESSED_DATA_CSV, nrows=50)
    leakage_columns = ["burned_areas", "ignition_points", "lai", "lst_day", "lst_night"]
    for col in leakage_columns:
        assert col not in df.columns, f"Target leakage column {col} must not exist in processed dataset."


def test_unit_normalization():
    df = pd.read_csv(config.PROCESSED_DATA_CSV)
    # Temperature should be in Celsius (e.g. -5 to 50), not Kelvin (> 250)
    assert df["temperature"].max() < 60.0, "Temperature must be in Celsius (< 60°C)."
    assert df["temperature"].mean() < 35.0, "Mean temperature should reflect Celsius units."

    # Relative humidity in percentage (0 to 100)
    assert df["relative_humidity"].max() <= 100.0, "Relative humidity must be percentage (<= 100%)."

    # Rainfall >= 0
    assert (df["rainfall"].dropna() >= 0.0).all(), "Rainfall must be non-negative."
