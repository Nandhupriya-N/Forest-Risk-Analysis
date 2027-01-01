"""
WildfireIQ – Hyperparameter Optimization Engine (src/optimize_models.py)
"""

import sys
import time
from pathlib import Path
import joblib
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
import xgboost as xgb

sys.path.append(str(Path(__file__).resolve().parent.parent))
import config
from src.utils import logger, timer, save_json


def optimize_hyperparameters():
    """Performs parameter exploration using time-aware cross-validation."""
    with timer("Hyperparameter Optimization"):
        df = pd.read_csv(config.PROCESSED_DATA_CSV)
        n = len(df)
        n_train = int(n * 0.70)
        train_df = df.iloc[:n_train].copy()

        X_train = train_df[config.FEATURE_COLS]
        y_train = train_df[config.TARGET_COL]

        tscv = TimeSeriesSplit(n_splits=3)

        # 1. Decision Tree Search Space
        dt_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("clf", DecisionTreeClassifier(random_state=config.RANDOM_STATE, class_weight="balanced"))
        ])
        dt_param_grid = {
            "clf__max_depth": [6, 8, 10, 12],
            "clf__min_samples_split": [10, 20, 30],
            "clf__min_samples_leaf": [5, 10, 15]
        }
        logger.info("Optimizing Decision Tree...")
        dt_search = RandomizedSearchCV(
            dt_pipeline, dt_param_grid, n_iter=8, cv=tscv,
            scoring="f1", random_state=config.RANDOM_STATE, n_jobs=1
        )
        dt_search.fit(X_train, y_train)

        # 2. Random Forest Search Space
        rf_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("clf", RandomForestClassifier(random_state=config.RANDOM_STATE, class_weight="balanced", n_jobs=1))
        ])
        rf_param_grid = {
            "clf__n_estimators": [80, 100, 120],
            "clf__max_depth": [10, 12, 15],
            "clf__min_samples_split": [10, 15, 20],
            "clf__min_samples_leaf": [4, 6, 8],
            "clf__max_features": ["sqrt", "log2"]
        }
        logger.info("Optimizing Random Forest...")
        rf_search = RandomizedSearchCV(
            rf_pipeline, rf_param_grid, n_iter=6, cv=tscv,
            scoring="f1", random_state=config.RANDOM_STATE, n_jobs=1
        )
        rf_search.fit(X_train, y_train)

        # 3. XGBoost Search Space
        xgb_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("clf", xgb.XGBClassifier(
                tree_method="hist", random_state=config.RANDOM_STATE, n_jobs=2
            ))
        ])
        xgb_param_grid = {
            "clf__n_estimators": [80, 100, 130],
            "clf__max_depth": [5, 6, 8],
            "clf__learning_rate": [0.05, 0.08, 0.12],
            "clf__subsample": [0.75, 0.85, 1.0],
            "clf__colsample_bytree": [0.75, 0.85, 1.0]
        }
        logger.info("Optimizing XGBoost...")
        xgb_search = RandomizedSearchCV(
            xgb_pipeline, xgb_param_grid, n_iter=6, cv=tscv,
            scoring="f1", random_state=config.RANDOM_STATE, n_jobs=1
        )
        xgb_search.fit(X_train, y_train)

        optimization_results = {
            "decision_tree": {
                "best_score": round(float(dt_search.best_score_), 4),
                "best_params": dt_search.best_params_
            },
            "random_forest": {
                "best_score": round(float(rf_search.best_score_), 4),
                "best_params": rf_search.best_params_
            },
            "xgboost": {
                "best_score": round(float(xgb_search.best_score_), 4),
                "best_params": xgb_search.best_params_
            }
        }

        save_json(optimization_results, config.REPORTS_DIR / "hyperparameter_optimization.json")
        logger.info("Hyperparameter optimization finished successfully.")
        return optimization_results


if __name__ == "__main__":
    optimize_hyperparameters()
