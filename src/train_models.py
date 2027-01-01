"""
WildfireIQ – Machine Learning Training Pipeline (src/train_models.py)
"""

import sys
import time
from pathlib import Path
import joblib
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import xgboost as xgb

sys.path.append(str(Path(__file__).resolve().parent.parent))
import config
from src.utils import logger, timer, save_json


def load_partitions():
    """Load chronological dataset splits."""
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

    return X_train, y_train, X_val, y_val, X_test, y_test


def build_pipelines():
    """Build Scikit-learn and XGBoost pipelines."""
    models = {
        "Logistic Regression": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(
                C=1.0,
                max_iter=1000,
                class_weight="balanced",
                random_state=config.RANDOM_STATE,
                solver="lbfgs"
            ))
        ]),
        "Decision Tree": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("classifier", DecisionTreeClassifier(
                max_depth=8,
                min_samples_split=20,
                min_samples_leaf=10,
                class_weight="balanced",
                random_state=config.RANDOM_STATE
            ))
        ]),
        "Random Forest": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("classifier", RandomForestClassifier(
                n_estimators=100,
                max_depth=12,
                min_samples_split=15,
                min_samples_leaf=5,
                max_features="sqrt",
                class_weight="balanced",
                random_state=config.RANDOM_STATE,
                n_jobs=1
            ))
        ]),
        "XGBoost": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("classifier", xgb.XGBClassifier(
                n_estimators=100,
                max_depth=6,
                learning_rate=0.08,
                subsample=0.8,
                colsample_bytree=0.8,
                tree_method="hist",
                random_state=config.RANDOM_STATE,
                n_jobs=2
            ))
        ])
    }
    return models


def evaluate_metrics(model, X, y):
    """Calculates accuracy, precision, recall, f1, and roc-auc."""
    y_pred = model.predict(X)
    y_prob = model.predict_proba(X)[:, 1]
    return {
        "accuracy": round(float(accuracy_score(y, y_pred)), 4),
        "precision": round(float(precision_score(y, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y, y_prob)), 4)
    }


def train_all_models():
    """Train all 4 classification algorithms, evaluate validation metrics, and persist pipelines."""
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    X_train, y_train, X_val, y_val, X_test, y_test = load_partitions()
    pipelines = build_pipelines()

    file_mapping = {
        "Logistic Regression": "logistic_regression.pkl",
        "Decision Tree": "decision_tree.pkl",
        "Random Forest": "random_forest.pkl",
        "XGBoost": "xgboost.pkl"
    }

    model_metadata = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "dataset": "Portugal Wildfire Research (Mesogeos-derived)",
        "features": config.FEATURE_COLS,
        "models": {}
    }

    best_val_auc = -1.0
    best_name = None
    best_pipe = None

    print("\n" + "=" * 70)
    print("Training Machine Learning Classification Suite (WildfireIQ)")
    print("=" * 70)

    for name, pipe in pipelines.items():
        logger.info(f"Training {name}...")
        t0 = time.time()
        pipe.fit(X_train, y_train)
        train_time = round(time.time() - t0, 3)

        train_m = evaluate_metrics(pipe, X_train, y_train)
        val_m = evaluate_metrics(pipe, X_val, y_val)

        # Measure prediction latency
        t0_pred = time.time()
        pipe.predict(X_val[:500])
        pred_time_ms = round((time.time() - t0_pred) / 500 * 1000, 3)

        model_metadata["models"][name] = {
            "file": file_mapping[name],
            "train_time_seconds": train_time,
            "prediction_latency_ms_per_record": pred_time_ms,
            "train_metrics": train_m,
            "validation_metrics": val_m,
            "parameters": pipe.named_steps["classifier"].get_params()
        }

        # Save individual model
        save_path = config.MODELS_DIR / file_mapping[name]
        joblib.dump(pipe, save_path)
        logger.info(f"Saved {name} to {save_path} (Train: {train_time}s | Val F1: {val_m['f1_score']} | Val AUC: {val_m['roc_auc']})")

        # Select best model on validation ROC-AUC and F1
        val_auc = val_m["roc_auc"]
        if val_auc > best_val_auc:
            best_val_auc = val_auc
            best_name = name
            best_pipe = pipe

    # Save best model
    best_path = config.MODELS_DIR / "best_model.pkl"
    joblib.dump(best_pipe, best_path)
    model_metadata["best_model"] = {
        "name": best_name,
        "validation_roc_auc": best_val_auc,
        "selection_rationale": "Highest validation ROC-AUC and balanced sensitivity across historical wildfire conditions."
    }

    save_json(model_metadata, config.MODEL_METADATA_JSON)
    logger.info(f"Selected Best Model: {best_name} (Validation ROC-AUC: {best_val_auc}). Saved to {best_path}")
    return model_metadata


if __name__ == "__main__":
    train_all_models()
