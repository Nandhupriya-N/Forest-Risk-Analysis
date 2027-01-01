# WildfireIQ: Technical Documentation

## 1. Environment & Hardware Specifications
The platform is optimized for local execution on Windows 11 systems without requiring cloud infrastructure or dedicated GPUs:
- **Processor**: Intel Core i7 (utilizing multi-threaded histogram CPU execution)
- **Memory**: 16 GB RAM (lightweight memory footprint $< 2.5\text{ GB}$ throughout training)
- **Runtime**: Python 3.11 / 3.13 64-bit

---

## 2. Machine Learning Algorithm Implementations

### Model 1: Logistic Regression (Standardized Baseline)
- **Pipeline Structure**: `SimpleImputer(strategy='median')` $\rightarrow$ `StandardScaler()` $\rightarrow$ `LogisticRegression()`
- **Hyperparameters**: `C=1.0`, `solver='lbfgs'`, `class_weight='balanced'`, `max_iter=1000`
- **Role**: Establishes a transparent linear baseline to benchmark the gain achieved by non-linear decision trees.

### Model 2: Decision Tree Classifier
- **Pipeline Structure**: `SimpleImputer(strategy='median')` $\rightarrow$ `DecisionTreeClassifier()`
- **Hyperparameters**: `max_depth=8`, `min_samples_split=20`, `min_samples_leaf=10`, `class_weight='balanced'`
- **Role**: Provides rule-based hierarchical splitting logic that can be visualized and verified against empirical meteorological thresholds.

### Model 3: Random Forest Classifier
- **Pipeline Structure**: `SimpleImputer(strategy='median')` $\rightarrow$ `RandomForestClassifier()`
- **Hyperparameters**: `n_estimators=100`, `max_depth=12`, `min_samples_split=15`, `min_samples_leaf=5`, `max_features='sqrt'`, `class_weight='balanced'`, `n_jobs=1`
- **Role**: Bagging ensemble combining 100 decorrelated trees to reduce variance and capture feature interactions.

### Model 4: XGBoost Classifier (Champion Model)
- **Pipeline Structure**: `SimpleImputer(strategy='median')` $\rightarrow$ `XGBClassifier()`
- **Hyperparameters**: `n_estimators=100`, `max_depth=6`, `learning_rate=0.08`, `subsample=0.8`, `colsample_bytree=0.8`, `tree_method='hist'`, `n_jobs=2`
- **Role**: Gradient boosting utilizing second-order Taylor approximations and histogram binning. Achieved the highest validation and test ROC-AUC.

---

## 3. Model Optimization & Cross-Validation
- **Strategy**: `TimeSeriesSplit(n_splits=3)` applied to chronological training observations.
- **Search Method**: `RandomizedSearchCV` exploring max depth, leaf constraints, learning rates, and subsample ratios.
- **Optimization Criterion**: Maximizing $F_1\text{-score}$ and Fire-Class Recall to penalize false negatives (missed fire events).

---

## 4. Execution Commands
```bash
# Set up virtual environment
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt

# Run complete pipeline end-to-end
python run_pipeline.py

# Launch interactive dashboard
streamlit run app.py

# Run automated tests
pytest tests -v
```
