"""
WildfireIQ – Test Suite: Visualization Assets & Geospatial Artifacts (tests/test_visualizations.py)
"""

import sys
from pathlib import Path
import pytest

sys.path.append(str(Path(__file__).resolve().parent.parent))
import config


def test_visualizations_exist():
    expected_charts = [
        "01_missing_values_audit.png",
        "02_class_distribution.png",
        "03_temperature_comparison.png",
        "04_humidity_comparison.png",
        "05_wind_speed_distribution.png",
        "06_temp_vs_humidity.png",
        "07_rainfall_comparison.png",
        "08_ndvi_distribution.png",
        "09_soil_moisture_comparison.png",
        "10_forest_cover_comparison.png",
        "11_correlation_matrix.png",
        "12_monthly_fire_trends.png",
        "13_yearly_fire_trends.png",
        "14_decision_tree_confusion_matrix.png",
        "15_random_forest_confusion_matrix.png",
        "16_logistic_regression_confusion_matrix.png",
        "17_xgboost_confusion_matrix.png",
        "18_model_comparison_chart.png",
        "19_roc_curves_comparison.png",
        "20_precision_recall_curves.png",
        "21_efficiency_vs_performance.png",
        "22_decision_tree_structure.png",
        "42_xgboost_feature_importance.png",
        "43_permutation_importance.png",
        "44_shap_summary_plot.png",
        "45_shap_beeswarm_plot.png",
        "46_shap_waterfall_plot.png",
        "47_shap_dependence_plot.png",
        "project_methodology.png",
        "system_architecture.png"
    ]
    for ch in expected_charts:
        path = config.VIS_DIR / ch
        assert path.exists(), f"Visualization {ch} must exist."
        assert path.stat().st_size > 10 * 1024, f"Chart {ch} must be non-empty (>10 KB)."


def test_geospatial_maps_exist():
    expected_maps = [
        "historical_fire_locations.html",
        "historical_fire_density.html",
        "wildfire_risk_distribution.html"
    ]
    for m in expected_maps:
        path = config.MAPS_DIR / m
        assert path.exists(), f"Map {m} must exist."
        assert path.stat().st_size > 100 * 1024, f"Map {m} must be non-empty HTML (>100 KB)."
