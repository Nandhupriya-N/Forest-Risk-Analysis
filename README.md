# WildfireIQ – Forest Fire Risk Intelligence Platform

[![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.13-166534?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-0F172A?style=flat-square)](LICENSE)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.25%2B-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![XGBoost](https://img.shields.io/badge/XGBoost-Champion-DC2626?style=flat-square)](https://xgboost.readthedocs.io/)
[![SHAP](https://img.shields.io/badge/XAI-SHAP%20Enabled-1971C2?style=flat-square)](https://shap.readthedocs.io/)
[![Tests](https://img.shields.io/badge/Tests-14%20Passed-22C55E?style=flat-square)](tests/)

> **Environmental Intelligence. Predictive Risk. Geospatial Insights.**  
> A production-oriented machine learning and geospatial analytics platform engineered to examine historical forest fire incidents, model compound atmospheric-vegetation drought interactions, and deliver explainable predictive risk intelligence across mainland Portugal.

---

## 📌 Executive Overview
**WildfireIQ** analyzes **71,363 genuine historical observations** spanning 16.5 years (2006–2022) derived from the European Space Agency & Orion AI Lab **Mesogeos** datacube and ECMWF ERA5 atmospheric reanalysis.

The platform combines non-linear gradient-boosted decision trees (**XGBoost**) and ensemble bagging (**Random Forest**) with game-theoretic **SHAP (Shapley Additive Explanations)** and interactive **Folium geospatial intelligence** to transform raw weather and satellite metrics into actionable diagnostic insights for forestry management.

---

## 🏛️ System Architecture

```text
          HISTORICAL ENVIRONMENTAL DATA (Portugal 2006-2022)
                                │
                                ▼
                       DATA INGESTION LAYER
                                │
                                ▼
                      DATA VALIDATION ENGINE
             (Schema checks, CRS verification, Coordinate bounds)
                                │
                                ▼
                    PREPROCESSING AND CLEANING
          (Kelvin to Celsius, m to mm, m/s to km/h, Leakage filtering)
                                │
                                ▼
                       FEATURE ENGINEERING
           (Vapor pressure deficit, Fire weather dryness index)
                                │
                                ▼
                    EXPLORATORY DATA ANALYSIS
                                │
                                ▼
                     MACHINE LEARNING ENGINE
       ┌───────────┬────────────┴───────────┬───────────┐
       ▼           ▼                        ▼           ▼
   Decision     Random                   Logistic    XGBoost
     Tree       Forest                  Regression  (Champion)
       │           │                        │           │
       └───────────┴────────────┬───────────┴───────────┘
                                ▼
                    OPTIMIZATION AND EVALUATION
             (Chronological 70/15/15 Holdout: 2020-2022)
                                │
                                ▼
                         MODEL REGISTRY
         ┌──────────────────────┼──────────────────────┐
         ▼                      ▼                      ▼
    Prediction             Explainable             Geospatial
      Engine                   AI                    Engine
 (Real-time scoring)     (SHAP & Permutation)   (Folium 3-Layer Maps)
         │                      │                      │
         └──────────────────────┼──────────────────────┘
                                ▼
                       WILDFIREIQ PLATFORM
                   (13-Module Streamlit SaaS)
```

---

## 📊 Model Benchmark Results (Chronological Test Holdout: 2020–2022)

All models were evaluated on an untouched chronological holdout of **10,705 future records (2020–2022)** to measure true operational generalization without data leakage:

| Model Architecture | Accuracy | Precision | Recall (Fire) | F1-Score | ROC-AUC | PR-AUC | Train Time |
|---|---|---|---|---|---|---|---|
| **XGBoost (Champion)** | **80.82%** | **84.27%** | **72.97%** | **78.21%** | **89.68%** | **86.77%** | **2.74s** |
| **Random Forest** | 80.10% | 84.05% | 71.37% | 77.19% | 89.11% | 86.25% | 18.12s |
| **Decision Tree** | 77.82% | 80.35% | 70.14% | 74.90% | 85.46% | 82.20% | 0.21s |
| **Logistic Regression** | 77.25% | 78.82% | 70.81% | 74.60% | 85.88% | 83.83% | 0.14s |

---

## 🧠 Explainable AI: Key Findings
Global and local model explanations via **SHAP TreeExplainer** and **Permutation Importance** revealed:
1. **Atmospheric Relative Humidity is the #1 Driver**: Accounts for **41.93%** of XGBoost Gini gain and exhibits a mean $|SHAP|$ value of **1.1457**. When relative humidity drops below **30%**, fine fuels desiccate rapidly, dramatically elevating fire risk.
2. **Topographic Elevation & Mountainous Terrain**: Accounts for the highest permutation importance ($+0.0942$ ROC-AUC drop when shuffled). The rugged interior mountains of Northern and Central Portugal channel convective fire spread and sustain dense maritime pine/eucalyptus canopy fuels.
3. **Soil Moisture Deficit**: Root-zone SMI drops to a median **0.25** during fire outbreaks (compared to **0.68** during baseline periods), priming the landscape for intense ignition.

---

## 🚀 Installation & Quickstart

### Prerequisites
- Python 3.11 or compatible version (64-bit)
- Windows 11 / Linux / macOS
- 8 GB+ RAM (16 GB recommended)

### 1. Clone & Set Up Environment
```bash
# Clone the repository
git clone https://github.com/your-username/WildfireIQ.git
cd WildfireIQ

# Create virtual environment
python -m venv venv
venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Execute Master Pipeline
Run the central orchestration script to validate datasets, train models, generate 30+ 300 DPI visualizations, and build maps:
```bash
python run_pipeline.py
```

### 3. Launch the Interactive Dashboard
```bash
streamlit run app.py
```
Or simply double-click `run.bat` on Windows.

### 4. Run Automated Test Suite
```bash
pytest tests -v
```

---

## 🗺️ Geospatial Maps Included
- **`outputs/maps/historical_fire_locations.html`**: Interactive clustered map of burned vs unburned observation points.
- **`outputs/maps/historical_fire_density.html`**: Continuous kernel density heatmap of historical wildfire concentrations.
- **`outputs/maps/wildfire_risk_distribution.html`**: Model-estimated risk distribution across Portugal color-coded by tier (Low, Moderate, High, Very High).

---

## 📁 Repository Structure
```text
WildfireIQ/
├── app.py                     # Streamlit enterprise application
├── config.py                  # Global path, feature, and parameter registry
├── run_pipeline.py            # Master orchestration script
├── requirements.txt           # Dependency specification
├── setup.bat / run.bat        # Windows automation scripts
│
├── datasets/
│   ├── raw/                   # Raw burned & unburned CSV files (Mesogeos)
│   ├── processed/             # Cleaned 71,363-row CSV & Parquet dataset
│   └── metadata/              # Dataset metadata & data dictionary
│
├── notebooks/
│   └── Wildfire_Risk_Analysis.ipynb # 48-section executed Jupyter Notebook
│
├── src/                       # Analytical modules (validation, ML, XAI, maps)
├── models/                    # Serialized models (xgboost.pkl, best_model.pkl)
├── outputs/                   # 30+ 300 DPI PNG figures, HTML maps, CSV reports
├── documentation/             # Dataset docs, model card, analytical reports
└── tests/                     # 14 automated pytest test cases
```

---

## ⚖️ Limitations & Ethical Disclaimer
- **Educational & Diagnostic Scope**: WildfireIQ provides empirical machine learning assessments based on historical climate observations. It is not an operational tactical emergency forecasting or active dispatch warning system.
- **Classification vs. Tactical Ignition**: The platform models environmental suitability for wildfire occurrence, not human accidental ignition or arson events.

---

## 📚 References & Attribution
1. **Mesogeos Datacube**: European Space Agency & Orion AI Lab (2022). *Mesogeos: A multi-modal dataset for wildfire danger forecasting.*
2. **Portugal Wildfire Research**: Abdelfatah, A. (2023). *Portugal Wildfire Extraction Dataset.*
3. **ECMWF ERA5**: Hersbach et al. (2020). *The ERA5 global reanalysis.* Q.J.R. Meteorol. Soc.
4. **XGBoost**: Chen & Guestrin (2016). *XGBoost: A Scalable Tree Boosting System.* KDD 2016.
5. **SHAP**: Lundberg & Lee (2017). *A Unified Approach to Interpreting Model Predictions.* NeurIPS 2017.
