"""
WildfireIQ – What-If Scenario Simulation Engine (src/scenario_analysis.py)
"""

import sys
from pathlib import Path
import joblib
import pandas as pd
import numpy as np

sys.path.append(str(Path(__file__).resolve().parent.parent))
import config
from src.prediction import predict_forest_fire_risk

SCENARIO_PRESETS = {
    "Baseline Mediterranean": {
        "temperature": 24.0,
        "relative_humidity": 45.0,
        "wind_speed": 12.0,
        "rainfall": 0.5,
        "ndvi": 0.55,
        "soil_moisture": 0.50,
        "forest_cover": 50.0,
        "elevation": 400.0,
        "description": "Typical mild Mediterranean spring/autumn environmental conditions."
    },
    "Severe Summer Heatwave": {
        "temperature": 37.5,
        "relative_humidity": 14.0,
        "wind_speed": 22.0,
        "rainfall": 0.0,
        "ndvi": 0.48,
        "soil_moisture": 0.15,
        "forest_cover": 75.0,
        "elevation": 650.0,
        "description": "Acute high-temperature, low-humidity atmospheric drought conditions."
    },
    "High Wind Gust Front": {
        "temperature": 29.0,
        "relative_humidity": 22.0,
        "wind_speed": 34.0,
        "rainfall": 0.0,
        "ndvi": 0.52,
        "soil_moisture": 0.28,
        "forest_cover": 65.0,
        "elevation": 550.0,
        "description": "Breezy conditions with moderate-to-high atmospheric drying and wind speed > 30 km/h."
    },
    "Precipitation Recovery Event": {
        "temperature": 18.0,
        "relative_humidity": 75.0,
        "wind_speed": 10.0,
        "rainfall": 12.0,
        "ndvi": 0.62,
        "soil_moisture": 0.82,
        "forest_cover": 60.0,
        "elevation": 350.0,
        "description": "High moisture, recent rainfall accumulation and saturated fuel conditions."
    }
}


def simulate_scenario_comparison(scenario_a: dict, scenario_b: dict, model_name: str = "xgboost") -> dict:
    """Simulates and compares two environmental parameter configurations."""
    res_a = predict_forest_fire_risk(scenario_a, model_name)
    res_b = predict_forest_fire_risk(scenario_b, model_name)

    score_diff = round(res_b["risk_score"] - res_a["risk_score"], 4)
    pct_diff = round(res_b["risk_percentage"] - res_a["risk_percentage"], 2)

    attribute_deltas = {}
    for col in config.FEATURE_COLS:
        val_a = scenario_a.get(col, config.DEFAULT_INPUTS[col])
        val_b = scenario_b.get(col, config.DEFAULT_INPUTS[col])
        if val_a != val_b:
            attribute_deltas[col] = {
                "scenario_a": val_a,
                "scenario_b": val_b,
                "difference": round(val_b - val_a, 2),
                "unit": config.FEATURE_BOUNDS[col][2]
            }

    # Interpretation
    if abs(pct_diff) < 2.0:
        interp = "Environmental parameter adjustments produced negligible change in model-estimated fire risk."
    elif pct_diff > 0:
        interp = f"Scenario B increases model-estimated wildfire risk by +{pct_diff:.1f} percentage points relative to Scenario A."
    else:
        interp = f"Scenario B suppresses model-estimated wildfire risk by {pct_diff:.1f} percentage points relative to Scenario A."

    return {
        "scenario_a": res_a,
        "scenario_b": res_b,
        "score_delta": score_diff,
        "percentage_delta": pct_diff,
        "changed_features": attribute_deltas,
        "interpretation": interp,
        "model_used": model_name
    }


if __name__ == "__main__":
    base = SCENARIO_PRESETS["Baseline Mediterranean"]
    heatwave = SCENARIO_PRESETS["Severe Summer Heatwave"]
    comp = simulate_scenario_comparison(base, heatwave, "xgboost")
    print(f"Scenario A Risk: {comp['scenario_a']['risk_percentage']}% ({comp['scenario_a']['risk_tier']})")
    print(f"Scenario B Risk: {comp['scenario_b']['risk_percentage']}% ({comp['scenario_b']['risk_tier']})")
    print(f"Delta: {comp['percentage_delta']}%")
