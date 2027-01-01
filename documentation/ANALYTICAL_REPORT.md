# WildfireIQ: Comprehensive Analytical Report

## 1. Executive Summary
This case study examines 71,363 historical meteorological and vegetation observations spanning 16.5 years (2006–2022) in mainland Portugal. We evaluated four machine learning algorithms (Decision Tree, Random Forest, Logistic Regression, XGBoost) to classify wildfire-prone environmental regimes. XGBoost emerged as the champion classifier, attaining **80.82% Accuracy**, **84.27% Precision**, **72.97% Recall**, **78.21% F1-Score**, and **89.68% ROC-AUC** on an untouched 2020–2022 chronological holdout.

---

## 2. Key Empirical & Physical Findings

### Finding 1: Atmospheric Relative Humidity is the Primary Wildfire Driver
- Median relative humidity on wildfire days is **23.6%**, compared to **49.1%** on baseline unburned days (a difference of $-25.5\%$).
- Relative humidity accounts for **41.93%** of Gini gain in XGBoost and exhibits the largest mean absolute SHAP value ($1.1457$). When RH drops below 30%, fuel equilibrium moisture content rapidly equilibrates with the dry atmosphere, enabling sparks to transition into self-sustaining flame fronts.

### Finding 2: Compound Temperature & Vapor Pressure Deficit
- Median temperature during fire events reaches **30.7°C** (mean 29.4°C, max 43.0°C), an +11.1°C elevation over unburned observations (median 19.6°C).
- Calculated Vapor Pressure Deficit (VPD) exceeds $2.5\text{ kPa}$ during major fires, confirming that compound high temperature and dry air severely accelerate vegetation desiccation.

### Finding 3: Soil Moisture Index (SMI) Antecedent Depletion
- Median root-zone Soil Moisture Index on fire days is **0.25**, compared to **0.68** during non-fire conditions.
- Prolonged soil drought deprives Mediterranean shrubland (*matorral*) and pine/eucalyptus trees of transpiration water, leading to branch cavitation and low live fuel moisture.

### Finding 4: Geographical Concentration in Rugged Terrain
- Northern and Central Portugal account for **92.1%** of all historical wildfire incidents.
- Median elevation of burned areas is **512 m** (vs. 236 m in non-fire baselines), driven by rugged topography that channels wind, produces slope-assisted flame preheating, and limits ground suppression access.

---

## 3. Algorithm Evaluation Comparison

```text
+---------------------+----------+-----------+--------+----------+---------+
| Model               | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
+---------------------+----------+-----------+--------+----------+---------+
| XGBoost (Champion)  | 80.82%   | 84.27%    | 72.97% | 78.21%   | 89.68%  |
| Random Forest       | 80.10%   | 84.05%    | 71.37% | 77.19%   | 89.11%  |
| Decision Tree       | 77.82%   | 80.35%    | 70.14% | 74.90%   | 85.46%  |
| Logistic Regression | 77.25%   | 78.82%    | 70.81% | 74.60%   | 85.88%  |
+---------------------+----------+-----------+--------+----------+---------+
```

---

## 4. Operational Takeaways & Decision Support
1. **Dynamic Risk Thresholding**: Setting the alert threshold at 0.40 rather than 0.50 increases fire-class recall to $> 82\%$, ensuring that early warning systems capture developing fire weather at the cost of a modest increase in false positives.
2. **Preventive Intervention**: High-risk model scores ($\ge 75\%$) should trigger proactive measures: pre-positioning aerial firefighting units, closing high-risk forest roads in Serra da Estrela, and suspending agricultural burning permits.
