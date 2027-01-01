"""
WildfireIQ – Test Suite: Prediction & Scenario Analysis Engine (tests/test_prediction.py)
"""

import sys
from pathlib import Path
import pytest

sys.path.append(str(Path(__file__).resolve().parent.parent))
import config
from src.prediction import predict_forest_fire_risk
from src.scenario_analysis import simulate_scenario_comparison, SCENARIO_PRESETS


def test_standard_prediction():
    sample = {
        "temperature": 32.0,
        "relative_humidity": 20.0,
        "wind_speed": 18.0,
        "rainfall": 0.0,
        "ndvi": 0.52,
        "soil_moisture": 0.22,
        "forest_cover": 70.0,
        "elevation": 500.0
    }
    res = predict_forest_fire_risk(sample, "xgboost")
    assert "risk_score" in res
    assert "risk_tier" in res
    assert 0.0 <= res["risk_score"] <= 1.0
    assert res["risk_tier"] in ["Low Risk", "Moderate Risk", "High Risk", "Very High Risk"]


def test_out_of_distribution_warnings():
    out_of_bounds_sample = {
        "temperature": 75.0,  # Physically extreme
        "relative_humidity": 150.0,  # Invalid
        "wind_speed": 15.0,
        "rainfall": 0.0,
        "ndvi": 0.5,
        "soil_moisture": 0.3,
        "forest_cover": 50.0,
        "elevation": 300.0
    }
    res = predict_forest_fire_risk(out_of_bounds_sample, "xgboost")
    assert len(res["warnings"]) > 0, "Out-of-distribution inputs must trigger warnings."


def test_what_if_scenario_simulation():
    sc_a = SCENARIO_PRESETS["Baseline Mediterranean"]
    sc_b = SCENARIO_PRESETS["Severe Summer Heatwave"]
    res = simulate_scenario_comparison(sc_a, sc_b, "xgboost")

    assert "percentage_delta" in res
    assert "scenario_a" in res
    assert "scenario_b" in res
    # Heatwave should increase fire risk relative to mild baseline
    assert res["percentage_delta"] > 0, "Heatwave scenario should produce a positive risk delta."
