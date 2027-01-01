"""
WildfireIQ – Test Suite: Data Validation (tests/test_data_validation.py)
"""

import sys
from pathlib import Path
import pandas as pd
import pytest

sys.path.append(str(Path(__file__).resolve().parent.parent))
import config


def test_raw_files_exist():
    assert config.RAW_BURNED_CSV.exists(), "Raw burned dataset must exist on disk."
    assert config.RAW_UNBURNED_CSV.exists(), "Raw unburned dataset must exist on disk."
    assert config.RAW_BURNED_CSV.stat().st_size > 1024 * 1024, "Burned file must be > 1MB."
    assert config.RAW_UNBURNED_CSV.stat().st_size > 1024 * 1024, "Unburned file must be > 1MB."


def test_portugal_coordinate_bounds():
    df_b = pd.read_csv(config.RAW_BURNED_CSV, nrows=500)
    # Portugal bounds: Latitude ~36.8 to 42.3, Longitude ~-9.6 to -6.0
    assert (df_b["y"] >= 36.0).all() and (df_b["y"] <= 43.0).all(), "Burned latitudes must fall within Portugal."
    assert (df_b["x"] >= -10.5).all() and (df_b["x"] <= -5.5).all(), "Burned longitudes must fall within Portugal."


def test_metadata_artifacts_exist():
    assert config.DATASET_METADATA_JSON.exists(), "dataset_metadata.json must exist."
    assert config.DATA_DICTIONARY_JSON.exists(), "data_dictionary.json must exist."
