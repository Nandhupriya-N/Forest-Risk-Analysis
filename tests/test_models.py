"""
WildfireIQ – Test Suite: Model Registries & Predictive Fidelity (tests/test_models.py)
"""

import sys
from pathlib import Path
import joblib
import pandas as pd
import pytest

sys.path.append(str(Path(__file__).resolve().parent.parent))
import config


def test_models_exist():
    expected_models = ["decision_tree.pkl", "random_forest.pkl", "logistic_regression.pkl", "xgboost.pkl", "best_model.pkl"]
    for m in expected_models:
        path = config.MODELS_DIR / m
        assert path.exists(), f"Model file {m} must be present in models directory."


def test_model_inference():
    sample_df = pd.DataFrame([[28.0, 30.0, 15.0, 0.0, 0.55, 0.35, 60.0, 450.0]], columns=config.FEATURE_COLS)
    for m_name in ["xgboost.pkl", "random_forest.pkl", "decision_tree.pkl", "logistic_regression.pkl"]:
        pipe = joblib.load(config.MODELS_DIR / m_name)
        pred = pipe.predict(sample_df)
        prob = pipe.predict_proba(sample_df)

        assert pred[0] in [0, 1], f"Model {m_name} prediction must be 0 or 1."
        assert 0.0 <= prob[0, 1] <= 1.0, f"Model {m_name} probability must be in [0.0, 1.0]."


def test_model_benchmark_results():
    assert config.MODEL_COMPARISON_CSV.exists(), "model_comparison.csv must exist."
    comp_df = pd.read_csv(config.MODEL_COMPARISON_CSV)
    assert len(comp_df) == 4, "Must benchmark all 4 classification models."

    # Verify minimum acceptable test ROC-AUC
    assert (comp_df["ROC-AUC"] >= 0.80).all(), "All models must achieve test ROC-AUC >= 0.80."
