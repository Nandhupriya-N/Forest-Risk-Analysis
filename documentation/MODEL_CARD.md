# WildfireIQ: Model Card

## 1. Model Details
- **Model Name**: WildfireIQ XGBoost Wildfire Risk Classifier
- **Model Version**: 2.4.0
- **Model Architecture**: Extreme Gradient Boosting (`XGBClassifier`) with Histogram Binning
- **Developer / Organization**: WildfireIQ Environmental Analytics Platform
- **Release Date**: November 2026
- **License**: MIT Open Source

---

## 2. Intended Use & Target Application
- **Primary Intended Use**: Historical environmental analysis, meteorological risk classification, and diagnostic research examining weather patterns associated with Iberian forest fires.
- **Intended Users**: Environmental data scientists, forestry planners, wildfire analysts, and geospatial intelligence researchers.
- **Out-of-Scope Uses**: Real-time tactical emergency alerts, automated 911 dispatch, or life-safety evacuation triggers without human expert verification.

---

## 3. Training & Evaluation Datasets
- **Training Subset**: 49,954 records (2006-04-01 to 2017-10-05)
- **Validation Subset**: 10,704 records (2017-10-05 to 2020-03-09)
- **Test Holdout Subset**: 10,705 records (2020-03-10 to 2022-09-28)
- **Input Features**: `temperature`, `relative_humidity`, `wind_speed`, `rainfall`, `ndvi`, `soil_moisture`, `forest_cover`, `elevation`

---

## 4. Benchmark Performance Metrics (Test Set 2020–2022)

| Metric | Decision Tree | Random Forest | Logistic Regression | XGBoost (Champion) |
|---|---|---|---|---|
| **Accuracy** | 77.82% | 80.10% | 77.25% | **80.82%** |
| **Precision** | 80.35% | 84.05% | 78.82% | **84.27%** |
| **Recall (Sensitivity)** | 70.14% | 71.37% | 70.81% | **72.97%** |
| **F1-Score** | 74.90% | 77.19% | 74.60% | **78.21%** |
| **ROC-AUC** | 85.46% | 89.11% | 85.88% | **89.68%** |
| **PR-AUC (Avg Precision)** | 82.20% | 86.25% | 83.83% | **86.77%** |
| **Balanced Accuracy** | 77.41% | 79.64% | 76.91% | **80.40%** |
| **Specificity** | 84.69% | 87.90% | 83.01% | **87.83%** |
| **Training Time** | 0.21s | 18.12s | 0.14s | **2.74s** |
| **Inference Latency** | 0.02 ms | 0.45 ms | 0.01 ms | **0.06 ms** |

---

## 5. Quantitative Confusion Matrices (Test Holdout: n = 10,705)

### XGBoost (Champion)
- **True Negatives (TN)**: 4,967
- **False Positives (FP)**: 688
- **False Negatives (FN)**: 1,365
- **True Positives (TP)**: 3,685

---

## 6. Model Limitations & Probability Interpretation
1. **Model Scores vs. Calibrated Incidence**: Because the historical dataset was balanced by sampling equal unburned controls, raw predicted probabilities represent relative risk scores given historical Iberian climate patterns, not absolute actuarial probabilities of regional fire occurrence.
2. **Geographical Domain**: The model is fitted to mainland Portugal. Direct transfer to boreal, tropical, or savanna ecosystems requires local fine-tuning.
