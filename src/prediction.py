"""
WildfireIQ – Intelligent Risk Prediction Engine (src/prediction.py)
"""

import sys
import os
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parent.parent))
import config

_CACHED_MODELS = {}


def get_model(model_name: str = "best_model"):
    """Loads and caches model pipeline."""
    global _CACHED_MODELS
    mapping = {
        "best_model": "best_model.pkl",
        "xgboost": "xgboost.pkl",
        "random_forest": "random_forest.pkl",
        "decision_tree": "decision_tree.pkl",
        "logistic_regression": "logistic_regression.pkl"
    }
    slug = model_name.lower().replace(" ", "_")
    fname = mapping.get(slug, "best_model.pkl")

    if fname not in _CACHED_MODELS:
        model_path = config.MODELS_DIR / fname
        if not model_path.exists():
            raise FileNotFoundError(f"Model file {model_path} does not exist. Run train_models.py first.")
        _CACHED_MODELS[fname] = joblib.load(model_path)
    return _CACHED_MODELS[fname]


def validate_input_bounds(input_dict: dict) -> list:
    """Checks environmental features against physical and empirical training bounds."""
    warnings = []
    for feat, (low, high, unit) in config.FEATURE_BOUNDS.items():
        val = input_dict.get(feat, None)
        if val is None:
            warnings.append(f"Missing parameter '{feat}'; defaulting to {config.DEFAULT_INPUTS[feat]} {unit}.")
            input_dict[feat] = config.DEFAULT_INPUTS[feat]
        elif val < low or val > high:
            warnings.append(f"Attribute '{feat}' value {val} {unit} exceeds empirical dataset distribution [{low}, {high}].")
    return warnings


def categorize_risk_tier(prob: float) -> tuple:
    """Categorizes model probability into standard 4-tier risk classification."""
    if prob < 0.25:
        return "Low Risk", "#22C55E", "Environmental conditions unfavorable for wildfire propagation. Routine surveillance recommended."
    elif prob < 0.50:
        return "Moderate Risk", "#EAB308", "Elevated drying. Enforce outdoor burning restrictions and alert rural patrol detachments."
    elif prob < 0.75:
        return "High Risk", "#F97316", "High wildfire danger! Atmospheric moisture deficit detected. Pre-position initial attack assets."
    else:
        return "Very High Risk", "#DC2626", "Critical wildfire conditions! Severe compound heat and drought. Impose full forest access bans."


def predict_forest_fire_risk(features_dict: dict, model_name: str = "xgboost") -> dict:
    """
    Executes prediction through the selected trained pipeline.

    Returns:
        dict: {
            'predicted_class': 0 or 1,
            'predicted_label': 'Non-Fire' or 'Fire Risk',
            'risk_score': float [0.0, 1.0],
            'risk_percentage': float [0.0, 100.0],
            'risk_tier': str,
            'color': str,
            'recommendation': str,
            'warnings': list,
            'model_used': str
        }
    """
    model = get_model(model_name)
    warnings = validate_input_bounds(features_dict)

    input_df = pd.DataFrame([[features_dict[col] for col in config.FEATURE_COLS]], columns=config.FEATURE_COLS)
    pred_class = int(model.predict(input_df)[0])
    prob_scores = model.predict_proba(input_df)[0]
    fire_prob = float(prob_scores[1])

    risk_tier, color, rec = categorize_risk_tier(fire_prob)

    return {
        "predicted_class": pred_class,
        "predicted_label": "Fire Risk" if pred_class == 1 else "Non-Fire",
        "risk_score": round(fire_prob, 4),
        "risk_percentage": round(fire_prob * 100, 2),
        "risk_tier": risk_tier,
        "color": color,
        "recommendation": rec,
        "warnings": warnings,
        "model_used": model_name
    }


if __name__ == "__main__":
    sample = {
        "temperature": 34.0,
        "relative_humidity": 16.0,
        "wind_speed": 26.0,
        "rainfall": 0.0,
        "ndvi": 0.54,
        "soil_moisture": 0.18,
        "forest_cover": 80.0,
        "elevation": 550.0
    }
    for m in ["xgboost", "random_forest", "decision_tree", "logistic_regression"]:
        res = predict_forest_fire_risk(sample, m)
        print(f"{m:<20}: {res['predicted_label']} ({res['risk_percentage']}%) - {res['risk_tier']}")
