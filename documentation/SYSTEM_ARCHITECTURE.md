# WildfireIQ: System Architecture & Data Flow

## 1. Architectural Overview
The **WildfireIQ** platform follows a decoupled, modular data science architecture structured across five enterprise layers: Ingestion, Validation & Preprocessing, Modeling & Evaluation, Explainability, and Interactive Geospatial Delivery.

```mermaid
flowchart TD
    subgraph INGESTION["1. Data Ingestion & Auditing"]
        A[Raw Portugal Wildfire Datasets] --> B[Schema & CRS Validator]
        B --> C[Unit Normalization Engine]
    end

    subgraph PREPROCESSING["2. Preprocessing & Leakage Control"]
        C --> D[Leakage Filter: Drop Post-Fire Metrics]
        D --> E[Chronological 70/15/15 Splitter]
        E --> F[SimpleImputer: Training Median]
    end

    subgraph MODELING["3. Machine Learning Suite"]
        F --> G1[Decision Tree]
        F --> G2[Random Forest]
        F --> G3[Logistic Regression]
        F --> G4[XGBoost Champion]
    end

    subgraph EVALUATION["4. Evaluation & XAI"]
        G1 & G2 & G3 & G4 --> H[Multi-Metric Evaluation Suite]
        G4 --> I[SHAP TreeExplainer & Permutation Importance]
        H --> J[Model Registry: models/*.pkl]
    end

    subgraph DELIVERY["5. Geospatial & UI Platform"]
        J --> K[Prediction Engine]
        J --> L[What-If Scenario Simulator]
        F --> M[Folium Geospatial Risk Maps]
        K & L & M --> N[Streamlit SaaS Analytics Dashboard]
    end
```

---

## 2. Component Directory Architecture

```text
WildfireIQ/
├── app.py                     # Streamlit enterprise application
├── config.py                  # Global path, feature, and parameter registry
├── run_pipeline.py            # Master orchestration script
├── requirements.txt           # Verified dependency specification
├── setup.bat / run.bat        # Windows automation scripts
│
├── src/                       # Modular analytical source modules
│   ├── download_dataset.py    # Raw dataset streaming and acquisition
│   ├── data_validation.py     # Schema, bounds, and CRS validation
│   ├── preprocessing.py       # Unit conversions and chronological partitioning
│   ├── feature_engineering.py # Vapor pressure deficit & dryness indices
│   ├── feature_selection.py   # Collinearity and correlation auditing
│   ├── exploratory_analysis.py# Non-parametric statistical comparisons
│   ├── train_models.py        # Pipelines for DT, RF, LR, and XGBoost
│   ├── optimize_models.py     # Time-aware hyperparameter exploration
│   ├── evaluate_models.py     # Comprehensive metric calculation and report export
│   ├── explainable_ai.py      # SHAP values, beeswarm, waterfall, permutation
│   ├── visualization.py       # Publication 300 DPI chart generation
│   ├── geospatial_analysis.py # Regional zoning and centroid clustering
│   ├── risk_mapping.py        # Folium interactive HTML map rendering
│   ├── prediction.py          # Real-time inference engine with input bounds audit
│   ├── scenario_analysis.py   # What-If dual scenario differential simulator
│   └── utils.py               # Resource tracking, logging, and timer context
│
├── models/                    # Serialized model artifacts
│   ├── xgboost.pkl            # Champion model pipeline
│   ├── random_forest.pkl      # Ensemble bagging pipeline
│   ├── decision_tree.pkl      # Rule-based decision tree pipeline
│   ├── logistic_regression.pkl# Standardized linear baseline
│   ├── best_model.pkl         # Production champion pointer
│   └── model_metadata.json    # Complete hyperparameter and latency records
│
├── outputs/                   # Generated analytical products
│   ├── visualizations/        # 30+ 300 DPI PNG figures
│   ├── maps/                  # Interactive Folium HTML intelligence maps
│   ├── reports/               # Model comparison CSV, metrics JSON, summaries
│   ├── predictions/           # Test predictions with probability scores
│   └── logs/                  # System execution logs
│
├── documentation/             # Technical and analytical specifications
└── tests/                     # Pytest automated test suite (14 test cases)
```
