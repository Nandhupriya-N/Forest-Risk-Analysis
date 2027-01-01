"""
WildfireIQ – Comprehensive Model Evaluation Suite (src/evaluate_models.py)
"""

import sys
import time
from pathlib import Path
import joblib
import pandas as pd
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    classification_report
)

sys.path.append(str(Path(__file__).resolve().parent.parent))
import config
from src.utils import logger, timer, save_json, load_json


def evaluate_four_models():
    """Evaluates Decision Tree, Random Forest, Logistic Regression, and XGBoost on test holdout."""
    with timer("Full 4-Model Evaluation Suite"):
        df = pd.read_csv(config.PROCESSED_DATA_CSV)
        n = len(df)
        n_train = int(n * 0.70)
        n_val = int(n * 0.15)

        train_df = df.iloc[:n_train].copy().reset_index(drop=True)
        val_df = df.iloc[n_train:n_train + n_val].copy().reset_index(drop=True)
        test_df = df.iloc[n_train + n_val:].copy().reset_index(drop=True)

        X_train, y_train = train_df[config.FEATURE_COLS], train_df[config.TARGET_COL]
        X_val, y_val = val_df[config.FEATURE_COLS], val_df[config.TARGET_COL]
        X_test, y_test = test_df[config.FEATURE_COLS], test_df[config.TARGET_COL]

        models = {
            "Decision Tree": joblib.load(config.MODELS_DIR / "decision_tree.pkl"),
            "Random Forest": joblib.load(config.MODELS_DIR / "random_forest.pkl"),
            "Logistic Regression": joblib.load(config.MODELS_DIR / "logistic_regression.pkl"),
            "XGBoost": joblib.load(config.MODELS_DIR / "xgboost.pkl")
        }

        metadata = load_json(config.MODEL_METADATA_JSON) if config.MODEL_METADATA_JSON.exists() else {}

        comp_records = []
        metrics_dict = {}
        reports_text = []

        test_preds_df = test_df.copy()

        print("\n" + "=" * 70)
        print("Evaluating Machine Learning Suite on Chronological Test Set (2020-2022)")
        print("=" * 70)

        for name, pipe in models.items():
            # Test predictions
            t0 = time.time()
            y_test_pred = pipe.predict(X_test)
            pred_time = round(time.time() - t0, 3)

            y_test_prob = pipe.predict_proba(X_test)[:, 1]

            # Confusion matrix
            tn, fp, fn, tp = confusion_matrix(y_test, y_test_pred).ravel()

            acc = float(accuracy_score(y_test, y_test_pred))
            prec = float(precision_score(y_test, y_test_pred, zero_division=0))
            rec = float(recall_score(y_test, y_test_pred, zero_division=0))
            f1 = float(f1_score(y_test, y_test_pred, zero_division=0))
            roc_auc = float(roc_auc_score(y_test, y_test_prob))
            pr_auc = float(average_precision_score(y_test, y_test_prob))
            bal_acc = float(balanced_accuracy_score(y_test, y_test_pred))
            specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
            fpr = float(fp / (tn + fp)) if (tn + fp) > 0 else 0.0
            fnr = float(fn / (fn + tp)) if (fn + tp) > 0 else 0.0

            train_time = metadata.get("models", {}).get(name, {}).get("train_time_seconds", 0.0)

            # Store metrics
            m_data = {
                "accuracy": round(acc, 4),
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "f1_score": round(f1, 4),
                "roc_auc": round(roc_auc, 4),
                "pr_auc": round(pr_auc, 4),
                "balanced_accuracy": round(bal_acc, 4),
                "specificity": round(specificity, 4),
                "false_positive_rate": round(fpr, 4),
                "false_negative_rate": round(fnr, 4),
                "train_time_seconds": train_time,
                "prediction_time_seconds": pred_time,
                "confusion_matrix": {
                    "true_negative": int(tn),
                    "false_positive": int(fp),
                    "false_negative": int(fn),
                    "true_positive": int(tp)
                }
            }
            metrics_dict[name] = m_data

            comp_records.append({
                "Model": name,
                "Accuracy": round(acc, 4),
                "Precision": round(prec, 4),
                "Recall": round(rec, 4),
                "F1-Score": round(f1, 4),
                "ROC-AUC": round(roc_auc, 4),
                "PR-AUC": round(pr_auc, 4),
                "Balanced Accuracy": round(bal_acc, 4),
                "Specificity": round(specificity, 4),
                "Train Time (s)": train_time,
                "True Negative": int(tn),
                "False Positive": int(fp),
                "False Negative": int(fn),
                "True Positive": int(tp)
            })

            # Classification report
            clf_rep = classification_report(y_test, y_test_pred, target_names=["Non-Fire (0)", "Fire (1)"], digits=4)
            reports_text.append(f"=======================================================\n")
            reports_text.append(f"WildfireIQ Model Evaluation: {name} (Holdout 2020-2022)\n")
            reports_text.append(f"=======================================================\n")
            reports_text.append(clf_rep)
            reports_text.append("\nConfusion Matrix:\n")
            reports_text.append(f"  TN: {tn:,} | FP: {fp:,}\n")
            reports_text.append(f"  FN: {fn:,} | TP: {tp:,}\n\n")

            col_slug = name.lower().replace(" ", "_")
            test_preds_df[f"{col_slug}_pred"] = y_test_pred
            test_preds_df[f"{col_slug}_prob"] = y_test_prob.round(4)

            logger.info(f"{name:<20} | Acc: {acc:.4f} | Prec: {prec:.4f} | Rec: {rec:.4f} | F1: {f1:.4f} | AUC: {roc_auc:.4f}")

        # Export outputs
        comp_df = pd.DataFrame(comp_records).sort_values(by="ROC-AUC", ascending=False)
        comp_df.to_csv(config.MODEL_COMPARISON_CSV, index=False)
        save_json(metrics_dict, config.MODEL_METRICS_JSON)
        with open(config.CLASSIFICATION_REPORTS_TXT, "w", encoding="utf-8") as f:
            f.writelines(reports_text)
        test_preds_df.to_csv(config.TEST_PREDICTIONS_CSV, index=False)

        logger.info(f"Saved model comparison to {config.MODEL_COMPARISON_CSV}")
        logger.info(f"Saved test predictions to {config.TEST_PREDICTIONS_CSV}")
        return comp_df, metrics_dict


if __name__ == "__main__":
    evaluate_four_models()
