"""
WildfireIQ – End-to-End Orchestration Pipeline (run_pipeline.py)
Executes the full data science, machine learning, and geospatial intelligence lifecycle.
"""

import sys
import argparse
from pathlib import Path

# Add project root to path
sys.path.append(str(Path(__file__).resolve().parent))
import config
from src.utils import logger, timer, get_system_hardware_info
from src.download_dataset import main as run_download
from src.data_validation import validate_raw_datasets
from src.preprocessing import main as run_preprocessing
from src.exploratory_analysis import run_exploratory_analysis
from src.feature_selection import analyze_feature_relevance
from src.train_models import train_all_models
from src.evaluate_models import evaluate_four_models
from src.explainable_ai import run_explainability_suite
from src.visualization import generate_all_visualizations
from src.geospatial_analysis import analyze_spatial_distributions
from src.risk_mapping import generate_all_maps
import pandas as pd


def execute_pipeline(force_rebuild: bool = False):
    """Executes the full analytical workflow sequentially."""
    print("=" * 80)
    print(" WildfireIQ – Environmental Intelligence & Wildfire Risk Platform")
    print(" End-to-End Pipeline Execution")
    print("=" * 80)

    hw = get_system_hardware_info()
    logger.info(f"Host System: {hw['cpu_logical_cores']} CPU cores, {hw['total_ram_gb']} GB RAM ({hw['available_ram_gb']} GB free), Python {hw['python_version']}")

    with timer("WildfireIQ Master Pipeline"):
        # Step 1: Ingestion
        logger.info("\n>>> [Step 1/9] Ingesting Historical Wildfire Datasets...")
        if force_rebuild or not config.RAW_BURNED_CSV.exists() or not config.RAW_UNBURNED_CSV.exists():
            run_download()
        else:
            logger.info("Raw datasets verified on disk.")

        # Step 2: Validation
        logger.info("\n>>> [Step 2/9] Validating Schemas, CRS & Coordinate Bounds...")
        validate_raw_datasets()

        # Step 3: Preprocessing & Cleaning
        logger.info("\n>>> [Step 3/9] Preprocessing, Unit Normalization & Chronological Split...")
        if force_rebuild or not config.PROCESSED_DATA_CSV.exists():
            run_preprocessing()
        else:
            logger.info("Cleaned dataset verified on disk.")

        df = pd.read_csv(config.PROCESSED_DATA_CSV)

        # Step 4: Exploratory Analysis & Feature Relevance
        logger.info("\n>>> [Step 4/9] Statistical Exploratory Analysis & Feature Auditing...")
        run_exploratory_analysis(df)
        analyze_feature_relevance(df)

        # Step 5: Model Training
        logger.info("\n>>> [Step 5/9] Training Machine Learning Models (Decision Tree, RF, LogReg, XGBoost)...")
        if force_rebuild or not (config.MODELS_DIR / "xgboost.pkl").exists():
            train_all_models()
        else:
            logger.info("Trained model pipelines verified in registry.")

        # Step 6: Model Evaluation
        logger.info("\n>>> [Step 6/9] Model Evaluation & Test Set Performance Auditing...")
        evaluate_four_models()

        # Step 7: Explainable AI
        logger.info("\n>>> [Step 7/9] Calculating Permutation Importance & SHAP Explainability...")
        if force_rebuild or not (config.VIS_DIR / "44_shap_summary_plot.png").exists():
            run_explainability_suite()
        else:
            logger.info("Explainable AI artifacts verified.")

        # Step 8: Visualizations
        logger.info("\n>>> [Step 8/9] Generating High-Resolution 300 DPI Visualizations...")
        if force_rebuild or not (config.VIS_DIR / "visualization_index.json").exists():
            generate_all_visualizations()
        else:
            logger.info("Visualizations verified.")

        # Step 9: Geospatial Analytics & Interactive Maps
        logger.info("\n>>> [Step 9/9] Spatial Distribution Modeling & Folium Mapping...")
        analyze_spatial_distributions(df)
        generate_all_maps()

    print("\n" + "=" * 80)
    print(" Master Pipeline Execution Completed Successfully!")
    print(f" Datasets:       {config.PROCESSED_DATA_CSV}")
    print(f" Trained Models: {config.MODELS_DIR}")
    print(f" Visualizations: {config.VIS_DIR}")
    print(f" Maps:           {config.MAPS_DIR}")
    print(f" Reports:        {config.REPORTS_DIR}")
    print("=" * 80)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="WildfireIQ Pipeline Orchestrator")
    parser.add_argument("--force", action="store_true", help="Force retraining and re-generation of all artifacts")
    args = parser.parse_args()
    execute_pipeline(force_rebuild=args.force)
