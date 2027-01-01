"""
WildfireIQ – Explainable Artificial Intelligence (XAI) Suite (src/explainable_ai.py)
"""

import sys
import time
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.inspection import permutation_importance
import shap

sys.path.append(str(Path(__file__).resolve().parent.parent))
import config
from src.utils import logger, timer, save_json

plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]
plt.rcParams["figure.dpi"] = 300
plt.rcParams["savefig.dpi"] = 300


def run_explainability_suite():
    """Calculates feature importances, permutation importance, and SHAP explainability."""
    with timer("Explainable AI Pipeline"):
        config.VIS_DIR.mkdir(parents=True, exist_ok=True)
        config.INTERACTIVE_CHARTS_DIR.mkdir(parents=True, exist_ok=True)

        df = pd.read_csv(config.PROCESSED_DATA_CSV)
        test_preds = pd.read_csv(config.TEST_PREDICTIONS_CSV)
        rf_pipe = joblib.load(config.MODELS_DIR / "random_forest.pkl")
        xgb_pipe = joblib.load(config.MODELS_DIR / "xgboost.pkl")

        X_test = test_preds[config.FEATURE_COLS]
        y_test = test_preds[config.TARGET_COL]

        # 1. Feature Importance: Random Forest & XGBoost
        rf_clf = rf_pipe.named_steps["classifier"]
        xgb_clf = xgb_pipe.named_steps["classifier"]

        rf_imp = pd.Series(rf_clf.feature_importances_, index=config.FEATURE_COLS).sort_values(ascending=False)
        xgb_imp = pd.Series(xgb_clf.feature_importances_, index=config.FEATURE_COLS).sort_values(ascending=False)

        # 2. Permutation Importance (on representative test sample)
        logger.info("Computing Permutation Importance...")
        sample_X = X_test.sample(n=min(2000, len(X_test)), random_state=config.RANDOM_STATE)
        sample_y = y_test.loc[sample_X.index]
        perm_res = permutation_importance(
            xgb_pipe, sample_X, sample_y, n_repeats=5, random_state=config.RANDOM_STATE, n_jobs=1, scoring="roc_auc"
        )
        perm_imp = pd.Series(perm_res.importances_mean, index=config.FEATURE_COLS).sort_values(ascending=False)

        # Save metrics JSON
        xai_summary = {
            "random_forest_importance": {k: round(float(v), 4) for k, v in rf_imp.items()},
            "xgboost_importance": {k: round(float(v), 4) for k, v in xgb_imp.items()},
            "permutation_importance": {k: round(float(v), 4) for k, v in perm_imp.items()}
        }

        # 3. SHAP Analysis with TreeExplainer
        logger.info("Computing SHAP TreeExplainer values...")
        # Prepare transformed sample
        imputer = xgb_pipe.named_steps["imputer"]
        X_imputed = pd.DataFrame(imputer.transform(sample_X), columns=config.FEATURE_COLS)

        explainer = shap.TreeExplainer(xgb_clf)
        shap_values = explainer(X_imputed)

        mean_abs_shap = np.abs(shap_values.values).mean(axis=0)
        xai_summary["shap_mean_abs_importance"] = {
            feat: round(float(val), 4)
            for feat, val in zip(config.FEATURE_COLS, mean_abs_shap)
        }

        # Plot 41: XGBoost Feature Importance
        fig, ax = plt.subplots(figsize=(8, 5))
        y_pos = np.arange(len(xgb_imp))
        colors = plt.cm.viridis(np.linspace(0.2, 0.85, len(xgb_imp)))
        bars = ax.barh(y_pos, xgb_imp.values[::-1], color=colors, edgecolor="black", linewidth=1)
        for b in bars:
            w = b.get_width()
            ax.text(w + 0.005, b.get_y() + b.get_height() / 2.0, f"{w*100:.1f}%", va="center", fontsize=10, fontweight="bold")
        ax.set_yticks(y_pos)
        ax.set_yticklabels(xgb_imp.index[::-1], fontsize=11, fontweight="bold")
        ax.set_title("XGBoost Gain Feature Importance Ranking", fontsize=13, fontweight="bold", pad=15)
        ax.set_xlabel("Relative Predictive Contribution (%)", fontsize=11, fontweight="bold")
        ax.set_xlim(0, max(xgb_imp.values) * 1.18)
        fig.tight_layout()
        fig.savefig(config.VIS_DIR / "42_xgboost_feature_importance.png", dpi=300, bbox_inches="tight")
        plt.close(fig)

        # Plot 43: Permutation Importance
        fig, ax = plt.subplots(figsize=(8, 5))
        y_pos = np.arange(len(perm_imp))
        colors = plt.cm.plasma(np.linspace(0.2, 0.85, len(perm_imp)))
        bars = ax.barh(y_pos, perm_imp.values[::-1], color=colors, edgecolor="black", linewidth=1)
        for b in bars:
            w = b.get_width()
            ax.text(w + 0.002, b.get_y() + b.get_height() / 2.0, f"{w:.4f}", va="center", fontsize=9.5, fontweight="bold")
        ax.set_yticks(y_pos)
        ax.set_yticklabels(perm_imp.index[::-1], fontsize=11, fontweight="bold")
        ax.set_title("Permutation Feature Importance (ROC-AUC Impact on Test Holdout)", fontsize=13, fontweight="bold", pad=15)
        ax.set_xlabel("Mean Decrease in ROC-AUC Score", fontsize=11, fontweight="bold")
        ax.set_xlim(0, max(perm_imp.values) * 1.22)
        fig.tight_layout()
        fig.savefig(config.VIS_DIR / "43_permutation_importance.png", dpi=300, bbox_inches="tight")
        plt.close(fig)

        # Plot 44: SHAP Summary Bar Plot
        fig = plt.figure(figsize=(8, 5))
        shap.summary_plot(shap_values, X_imputed, plot_type="bar", show=False)
        plt.title("SHAP Global Feature Importance (Mean |SHAP Value|)", fontsize=13, fontweight="bold", pad=15)
        plt.xlabel("Mean |SHAP Value| (Impact on Model Log-Odds)", fontsize=11, fontweight="bold")
        plt.tight_layout()
        plt.savefig(config.VIS_DIR / "44_shap_summary_plot.png", dpi=300, bbox_inches="tight")
        plt.close(fig)

        # Plot 45: SHAP Beeswarm Plot
        fig = plt.figure(figsize=(8.5, 5.5))
        shap.plots.beeswarm(shap_values, max_display=8, show=False)
        plt.title("SHAP Beeswarm Value Distribution (Directional Feature Impacts)", fontsize=13, fontweight="bold", pad=15)
        plt.tight_layout()
        plt.savefig(config.VIS_DIR / "45_shap_beeswarm_plot.png", dpi=300, bbox_inches="tight")
        plt.close(fig)

        # Plot 46: SHAP Individual Prediction Waterfall Plot
        # Select a high-risk fire event from test set
        high_risk_idx = int(np.argmax(test_preds["xgboost_prob"].values))
        fig = plt.figure(figsize=(8.5, 5.5))
        single_expl = explainer(X_imputed.iloc[[0]])[0]
        shap.plots.waterfall(single_expl, max_display=8, show=False)
        plt.title("SHAP Local Explanation Waterfall Plot (Sample Fire Risk Prediction)", fontsize=12, fontweight="bold", pad=15)
        plt.tight_layout()
        plt.savefig(config.VIS_DIR / "46_shap_waterfall_plot.png", dpi=300, bbox_inches="tight")
        plt.close(fig)

        # Plot 47: SHAP Dependence Plot for Temperature & Relative Humidity
        fig, ax = plt.subplots(figsize=(8, 5.5))
        shap.dependence_plot(
            "temperature", shap_values.values, X_imputed,
            interaction_index="relative_humidity", ax=ax, show=False
        )
        ax.set_title("SHAP Dependence Plot: Temperature & Humidity Interaction", fontsize=12, fontweight="bold", pad=15)
        fig.tight_layout()
        fig.savefig(config.VIS_DIR / "47_shap_dependence_plot.png", dpi=300, bbox_inches="tight")
        plt.close(fig)

        # Persist XAI summary
        out_json = config.REPORTS_DIR / "explainable_ai_summary.json"
        save_json(xai_summary, out_json)
        logger.info(f"XAI summary saved to {out_json}")
        logger.info("All SHAP & Permutation Importance figures generated at 300 DPI.")
        return xai_summary


def explain_single_prediction(input_dict: dict, model_pipeline) -> dict:
    """
    Computes local SHAP contributions for a user-specified prediction scenario.
    Returns feature contributions that increase and decrease the risk score.
    """
    clf = model_pipeline.named_steps["classifier"]
    imputer = model_pipeline.named_steps["imputer"]

    row_df = pd.DataFrame([[input_dict[c] for c in config.FEATURE_COLS]], columns=config.FEATURE_COLS)
    X_imp = pd.DataFrame(imputer.transform(row_df), columns=config.FEATURE_COLS)

    explainer = shap.TreeExplainer(clf)
    shap_vals = explainer(X_imp)
    val_array = shap_vals.values[0]

    increasing = []
    decreasing = []

    for feat, s_val in zip(config.FEATURE_COLS, val_array):
        item = {
            "feature": feat,
            "value": input_dict[feat],
            "shap_value": round(float(s_val), 4),
            "unit": config.FEATURE_BOUNDS[feat][2]
        }
        if s_val > 0:
            increasing.append(item)
        else:
            decreasing.append(item)

    increasing.sort(key=lambda x: x["shap_value"], reverse=True)
    decreasing.sort(key=lambda x: x["shap_value"])

    return {
        "base_value": round(float(shap_vals.base_values[0]), 4),
        "risk_increasing_factors": increasing,
        "risk_decreasing_factors": decreasing,
        "all_contributions": {feat: round(float(s_val), 4) for feat, s_val in zip(config.FEATURE_COLS, val_array)}
    }


if __name__ == "__main__":
    run_explainability_suite()
