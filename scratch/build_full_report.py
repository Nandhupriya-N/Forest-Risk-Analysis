import os
import sys

def generate_report_content():
    sections = []

    # =========================================================================
    # TITLE & ASSIGNMENT DETAILS
    # =========================================================================
    sections.append("""# DATA MINING AND VISUALIZATION ASSIGNMENT – 2
## CASE STUDY REPORT

**Student Name:** Nandhupriya N  
**USN:** 1RF25MC062  
**Course:** Master of Computer Applications (MCA)  
**Subject:** Data Mining and Visualization (DMV)  
**Subject Code:** 22MCA32 / DMV  
**Case Study Number:** 22  
**Allocated Topic:** Forest Fire Risk  
**Project Title:** Forest Fire Risk Prediction and Visualization Using Data Mining Techniques  

---

# ABSTRACT

Forest fires represent one of the most destructive natural disasters worldwide, causing severe degradation of forest ecosystems, loss of biodiversity, atmospheric carbon emissions, infrastructure destruction, and direct danger to human life. In Mediterranean climate zones, particularly mainland Portugal, recurring high-intensity wildfire seasons have devastated large tracts of forested terrain over recent decades. Understanding the non-linear relationship between atmospheric conditions, vegetation state, soil moisture, and wildfire propensity is critical for disaster management, preventive resource allocation, and environmental protection. This case study applies supervised data mining classification algorithms and geospatial visualization techniques to analyze historical forest fire incidents and identify environmental risk factors.

The empirical dataset utilized in this study was acquired from the genuine Portugal Wildfire Research extraction, derived from the European Space Agency and Orion AI Lab Mesogeos datacube. The unified dataset consists of 71,363 historical observations spanning a 16.5-year observation period from April 2006 to September 2022 across mainland Portugal. The dataset integrates Copernicus satellite land surface products and ECMWF ERA5 atmospheric reanalysis, capturing eight primary environmental attributes: 2m atmospheric temperature, relative humidity, horizontal wind velocity, total precipitation, Normalized Difference Vegetation Index (NDVI), Soil Moisture Index (SMI), forest canopy cover percentage, and elevation above sea level.

A comprehensive data preprocessing pipeline was developed to standardize measurement units, handle missing values through median imputation, remove redundant technical index columns, and strictly eliminate target leakage variables such as post-fire burned area measurements and active thermal radiance signatures. To ensure scientifically valid and leakage-free evaluation, the dataset was chronologically partitioned into an earlier training subset of 49,954 observations (70%), an intermediate validation subset of 10,704 observations (15%), and an untouched future test holdout of 10,705 observations (15%) covering the years 2020 to 2022.

Four classification architectures were implemented and comparatively evaluated: Decision Tree, Random Forest, Logistic Regression, and Extreme Gradient Boosting (XGBoost). Evaluated on the independent chronological test holdout, XGBoost emerged as the champion classifier, attaining an accuracy of 80.99%, precision of 84.43%, fire-class recall of 73.21%, F1-score of 78.42%, and an Area Under the Receiver Operating Characteristic curve (ROC-AUC) of 89.65%. Random Forest delivered closely competitive performance with an accuracy of 80.10% and ROC-AUC of 89.11%, while the Decision Tree and Logistic Regression models achieved ROC-AUC scores of 85.46% and 85.88% respectively.

Exploratory data analysis and game-theoretic SHAP (Shapley Additive Explanations) feature attributions revealed that atmospheric relative humidity is the single most influential driver of wildfire occurrence, contributing 41.93% of XGBoost feature gain, followed by topographic elevation and antecedent root-zone soil moisture deficits. Wildfires demonstrated strong clustering under relative humidity levels below 30% and soil moisture index values under 0.30. Geographical intelligence maps developed using Folium revealed that 92.1% of historical fires clustered within the rugged, forested interior mountains of Northern and Central Portugal. The findings demonstrate that data mining techniques combined with geospatial visualization offer reliable, interpretable decision support for environmental monitoring and proactive wildfire risk assessment.

**Keywords:** Data Mining, Forest Fire Risk, Classification, XGBoost, Random Forest, Decision Tree, Logistic Regression, SHAP Explainability, Geospatial Risk Mapping, Environmental Intelligence, Mediterranean Wildfires.

---

# CHAPTER 1: INTRODUCTION

## 1.1 Background of the Study
Forests are essential terrestrial ecosystems covering roughly thirty-one percent of the Earth's total land area. They serve as primary regulators of global climate dynamics, act as vast carbon sinks sequestering atmospheric carbon dioxide, safeguard freshwater river catchment basins, prevent severe topsoil erosion, and sustain more than eighty percent of terrestrial animal and plant biodiversity. Over recent decades, escalating climatic anomalies, prolonged summer heatwaves, and shifting precipitation regimes have substantially magnified the frequency, intensity, and spatial extent of uncontrolled forest fires across the globe.

Forest fires, commonly termed wildfires, are uncontrolled combustion phenomena that propagate rapidly through wildland vegetative fuels. While fire has historically functioned as a natural ecological renewal mechanism in specific fire-adapted biomes, the emergence of severe mega-fires—characterized by extreme flame lengths, rapid rates of spread, and high resistance to suppression—has inflicted devastating ecological degradation. Uncontrolled fires incinerate standing commercial timber, consume understory flora, eradicate wildlife habitats, and cause long-term soil hydrophobicity, which severely impairs soil water retention and induces catastrophic post-fire landslides and debris flows during winter rainfall.

Beyond immediate ecological loss, mega-fires release vast volumes of greenhouse gases, fine particulate matter (PM2.5 and PM10), carbon monoxide, and volatile organic compounds into the atmosphere, causing regional air quality crises and respiratory health hazards hundreds of kilometers downwind. In wildland-urban interface (WUI) zones, fires breach suburban perimeters, destroying homes, electrical grids, and transportation corridors, while endangering local populations and wildland firefighters. In Mediterranean regions such as mainland Portugal, hot and dry summer seasons make forested landscapes exceptionally vulnerable to rapid fire propagation. Developing accurate data mining models capable of analyzing historical fire incidents, understanding environmental predisposing factors, and estimating spatial risk distributions is therefore essential for sustainable forest management.

## 1.2 Environmental Factors Influencing Forest Fires
Wildfire ignition, combustion, and propagation are governed by complex interactions among weather, fuel characteristics, and topography. Data mining provides a systematic methodology to isolate and quantify the influence of these environmental factors:

1. **Atmospheric Temperature**: Air temperature directly influences vegetation fuel temperature. Higher temperatures accelerate the evaporation of moisture from live and dead vegetation, reducing the thermal energy required to ignite plant matter. Prolonged atmospheric heating also creates convective currents that enhance flame propagation.
2. **Relative Humidity**: Relative humidity represents the ratio of current atmospheric moisture to saturation moisture content. It is the dominant physical determinant of fine fuel moisture equilibrium. When relative humidity drops, moisture rapidly evaporates from light forest litter (such as dry leaves, pine needles, and dead grass), making fuels combustible within hours.
3. **Wind Speed**: Wind velocity supplies fresh atmospheric oxygen to the combustion zone, accelerates the desiccation of unburned fuels ahead of the flame front, tilts the flame angle toward unburned canopies to facilitate preheating, and transports burning embers (firebrands) several kilometers downwind to ignite spot fires.
4. **Precipitation (Rainfall)**: Rainfall is the primary mechanism of moisture replenishment for surface fuels and deeper soil layers. Substantial rainfall directly extinguishes fires and saturates vegetation, whereas extended drought periods deplete water reserves and increase flammable fuel biomass.
5. **Vegetation Greenness (NDVI)**: The Normalized Difference Vegetation Index measures photosynthetic canopy activity and chlorophyll vigor. Low NDVI values in forested areas can reflect senescent, moisture-stressed, or dead vegetation that burns readily.
6. **Soil Moisture Index (SMI)**: Soil moisture controls the physiological water status of plants. Under severe root-zone moisture deficits, trees and shrubs undergo hydraulic failure, stomatal closure, and leaf desiccation, lowering the overall fuel moisture content across entire forest stands.
7. **Forest Canopy Cover**: Land-cover density dictates the continuous spatial volume of combustible fuel. Densely forested canopies provide contiguous fuel beds that can support crown fires, which spread rapidly and release substantial thermal energy.
8. **Topographic Elevation**: Altitude and slope position influence localized microclimates, solar radiation exposure, and wind channeling. Mountainous regions feature steep slopes that accelerate convective heat transfer uphill and present severe physical barriers to firefighting machinery.

## 1.3 Role of Data Mining in Forest Fire Analysis
Data mining is the computing discipline dedicated to discovering valid, novel, potentially useful, and understandable patterns from large, complex datasets. In historical environmental analysis, data mining bridges the gap between raw meteorological observations and actionable risk intelligence. Rather than relying solely on empirical fire weather indices derived from simplified physical assumptions, data mining classification algorithms analyze thousands of historical observation records to learn empirical decision boundaries separating fire-prone environmental regimes from baseline non-fire conditions.

Through pattern classification, feature selection, and correlation analysis, data mining techniques can determine which environmental variables exert the strongest influence on wildfire occurrence, capture multi-variable interactions (such as the simultaneous occurrence of low humidity and high temperature), and generate calibrated probability scores that reflect relative environmental fire risk.

## 1.4 Role of Data Visualization
Data visualization is an indispensable counterpart to data mining. Complex numerical datasets, multidimensional correlations, and algorithm evaluation metrics can be difficult to interpret from raw tabular data alone. Data visualization translates complex relationships into graphical representations, including box plots, density curves, bivariate scatter plots, correlation heatmaps, and confusion matrix diagrams.

Moreover, because forest fires are spatial phenomena, geographical visualization techniques—such as interactive geospatial maps, clustered marker distributions, and kernel density heatmaps—enable researchers and forest managers to contextualize model predictions geographically. Visualizing predicted risk scores across geographical maps allows stakeholders to identify regional vulnerability clusters and optimize emergency surveillance.

## 1.5 Need for the Study
Every summer, Portugal experiences destructive wildfires that consume tens of thousands of hectares of pine and eucalyptus forests, with the 2017 Pedrógão Grande mega-fire representing one of the deadliest wildfire events in European history. Traditional meteorological analysis often relies on single-station indices that may not capture complex spatial interactions.

There is an evident need for an academic and practical investigation that applies modern classification algorithms and geospatial visualizations to genuine, long-term historical records. By analyzing 16.5 years of satellite and atmospheric reanalysis data, this study provides an evidence-based evaluation of the environmental factors governing Iberian wildfires, demonstrating how machine learning classifiers can support objective risk assessment.

## 1.6 Scope of the Study
This case study focuses specifically on mainland Portugal using historical records from April 2006 to September 2022. The scope encompasses:
- Data preprocessing, unit conversion, and target leakage prevention.
- Exploratory data analysis of meteorological, vegetation, and topographic attributes.
- Implementation and comparative evaluation of four classification algorithms: Decision Tree, Random Forest, Logistic Regression, and XGBoost.
- Global and local model explainability using SHAP.
- Geospatial mapping of historical fire occurrences and model-estimated risk distributions.

**Scope Distinction**: This case study focuses on environmental risk classification—identifying whether a specific combination of atmospheric and land-surface conditions is statistically consistent with historical wildfire occurrence. It does not provide real-time tactical ignition forecasting (which requires detecting unpredictable human arson or lightning strikes), nor does it model dynamic flame perimeter propagation or active fire suppression tactics.

---

# CHAPTER 2: PROBLEM IDENTIFICATION AND OBJECTIVES

## 2.1 Problem Identification
Forestry authorities, civil protection agencies, and environmental researchers are tasked with monitoring vast geographical territories subject to dynamic weather patterns. Modern remote sensing satellites and numerical weather prediction models generate continuous streams of atmospheric and ecological data, encompassing surface temperature, humidity, wind vectors, rainfall, vegetation indices, and soil moisture metrics. Manually analyzing these multi-terabyte datasets to evaluate wildfire danger is practically infeasible.

Furthermore, environmental conditions interact in complex, non-linear ways. A moderately elevated temperature coupled with near-zero precipitation may not trigger a fire run if relative humidity remains elevated and soil moisture is intact; conversely, moderate temperatures accompanied by dry foehn winds and desiccated root zones can cause fires to spread uncontrollably. Traditional fire danger rating systems rely heavily on hand-crafted empirical formulas that may fail to capture regional nuances or multi-variable non-linearities present across varying elevations and forest cover types.

## 2.2 Problem Statement
Given 16.5 years of historical atmospheric reanalysis and satellite land-cover observations in mainland Portugal, the problem is to formulate, implement, and evaluate a data mining classification and visualization workflow that accurately distinguishes wildfire-prone environmental conditions from unburned baseline conditions, identifies the most influential predisposing environmental factors, evaluates model performance across independent chronological test data, and communicates risk insights through geospatial maps and interactive visualizations.

## 2.3 Existing Approach
Conventional approaches to forest fire risk evaluation typically rely on semi-empirical fire weather indices, such as the Canadian Forest Fire Weather Index (FWI) system or the Australian McArthur Forest Fire Danger Index. While these indices are grounded in sound physical combustion theory:
- They often depend on simplified, linear approximations of fuel drying rates.
- They typically do not integrate high-resolution satellite vegetation metrics such as NDVI or soil moisture reanalysis.
- They are calibrated for specific forest structures (such as North American jack pine) and may require extensive recalibration for Mediterranean eucalyptus and maritime pine stands.
- They lack data-driven explainability mechanisms to quantify how specific variables contribute to risk scores on a localized basis.

## 2.4 Proposed Approach
The proposed approach implements an end-to-end data mining and visualization pipeline using genuine historical data extracted from the Mesogeos Portugal datacube. The workflow combines:
1. Systematic data cleaning, unit standardization, and leakage prevention.
2. Chronological partitioning (70% train, 15% validation, 15% test) to reflect real-world forecasting.
3. Training and tuning four distinct classification architectures: Decision Tree, Random Forest, Logistic Regression, and XGBoost.
4. Comprehensive exploratory data analysis and 300 DPI comparative visualizations.
5. Model evaluation using multiple metrics (Accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC).
6. Global and local explainability via SHAP TreeExplainer.
7. Geographical fire risk mapping using Folium.
8. Interactive scenario simulation within a modular dashboard.

## 2.5 Objectives of the Study
The primary objectives of this case study are:
1. Collect and validate a clean, authentic historical wildfire dataset from mainland Portugal covering 2006 to 2022.
2. Perform comprehensive data preprocessing, including unit conversion, missing-value imputation, and target leakage elimination.
3. Conduct in-depth exploratory data analysis to discover statistical differences between fire and non-fire environmental conditions.
4. Apply multiple machine learning classification algorithms: Decision Tree, Random Forest, Logistic Regression, and XGBoost.
5. Evaluate classification performance on an independent chronological holdout test set using balanced performance metrics.
6. Generate at least 20 professional, high-resolution visualizations capturing univariate, bivariate, and multivariate relationships.
7. Develop interactive geographical risk maps illustrating historical fire incident clustering, kernel density, and model-estimated risk tiers.
8. Apply Explainable AI techniques (SHAP and permutation importance) to quantify the relative contribution of each environmental driver.
9. Construct an interactive analytical dashboard allowing users to explore historical trends and simulate what-if environmental scenarios.

## 2.6 Expected Benefits
The proposed data mining framework offers tangible practical and academic benefits:
- **Objective Decision Support**: Provides data-driven risk probabilities rather than purely subjective manual estimates.
- **Factor Attribution**: Clarifies exactly which atmospheric or vegetative parameters push an ecosystem into critical fire danger.
- **Geographical Transparency**: Maps vulnerable territories to assist regional fire brigades in positioning surveillance lookouts.
- **Scenario Simulation**: Allows disaster managers to test hypothetical weather extremes (e.g., severe heatwave + low humidity) and assess the resulting shift in fire risk.
""")

    # =========================================================================
    # CHAPTER 3: DATASET COLLECTION AND UNDERSTANDING
    # =========================================================================
    sections.append("""---

# CHAPTER 3: DATASET COLLECTION AND UNDERSTANDING

## 3.1 Dataset Introduction
The empirical foundation of this study is the Portugal Wildfire Research dataset, which provides historical wildfire observations paired with coincident atmospheric reanalysis and satellite remote sensing land-surface products. Wildfire analysis requires pairing recorded ignition and burned perimeter events with baseline unburned environmental conditions across identical geographical areas and temporal windows to permit supervised binary classification.

## 3.2 Dataset Source
The raw dataset was curated by Aser Abdelfatah and derived from the European Space Agency (ESA) funded Mesogeos project developed by the Orion AI Lab. Mesogeos is a multi-dimensional datacube designed specifically for machine learning applications in Mediterranean wildfire modeling. The primary repository for the processed Portugal extraction is publicly hosted at GitHub (`https://github.com/Aser-Abdelfatah/Portugal-Wildfire-Research`), with foundational datacube architecture documented by the Orion AI Lab (`https://github.com/Orion-AI-Lab/mesogeos`). The underlying meteorological observations originate from the European Centre for Medium-Range Weather Forecasts (ECMWF) ERA5-Land atmospheric reanalysis, while vegetation and land-cover indices are sourced from NASA MODIS and Copernicus Sentinel satellite constellations.

## 3.3 Dataset Description
The dataset comprises two complementary historical archives:
1. **Burned Observations (`burned_data.csv`)**: 34,569 confirmed historical fire observation records extracted from European Forest Fire Information System (EFFIS) fire perimeters.
2. **Unburned Observations (`unburned_data.csv`)**: 36,794 baseline environmental observations sampled across mainland Portugal during non-fire days.

Combining these two complementary sources yields a master historical dataset of **71,363 records** spanning 16.5 years from **April 2006 to September 2022**. The dataset exhibits an approximately balanced class distribution: 34,569 positive fire observations (48.44%) and 36,794 negative non-fire observations (51.56%). Geographically, the observations are bounded within mainland Portugal, spanning latitudes from 36.95°N to 42.15°N and longitudes from -9.50°W to -6.18°W.

## 3.4 Dataset Attributes and Data Dictionary
The master dataset was curated to extract eight primary environmental predictors alongside spatial, temporal, and target indicators.

**Table 3.1: Complete Data Dictionary for the Portugal Forest Fire Dataset**

| Sl. No. | Attribute | Data Type | Unit | Description | Role |
|---|---|---|---|---|---|
| 1 | `date` / `time` | Datetime | YYYY-MM-DD | Timestamp of historical observation | Temporal Index |
| 2 | `latitude` | Float64 | Degrees (°N) | WGS84 geographic latitude coordinate | Spatial Metadata |
| 3 | `longitude` | Float64 | Degrees (°W) | WGS84 geographic longitude coordinate | Spatial Metadata |
| 4 | `temperature` | Float64 | °C | 2m atmospheric air temperature | Predictor Feature |
| 5 | `relative_humidity` | Float64 | % | Atmospheric relative humidity | Predictor Feature |
| 6 | `wind_speed` | Float64 | km/h | Horizontal surface wind velocity | Predictor Feature |
| 7 | `rainfall` | Float64 | mm | Total daily accumulated precipitation | Predictor Feature |
| 8 | `ndvi` | Float64 | Index (-1 to 1) | Normalized Difference Vegetation Index | Predictor Feature |
| 9 | `soil_moisture` | Float64 | Index (0 to 1) | Root-zone Soil Moisture Index (SMI) | Predictor Feature |
| 10 | `forest_cover` | Float64 | % | Forest tree canopy cover percentage | Predictor Feature |
| 11 | `elevation` | Float64 | Meters (m) | Topographic altitude above sea level | Predictor Feature |
| 12 | `fire_class` | Integer | Binary {0, 1} | Fire occurrence (1 = Fire, 0 = Non-Fire) | Classification Target |

## 3.5 Target Variable
The target variable is `fire_class`, representing binary wildfire occurrence. A value of `1` indicates confirmed wildfire activity corresponding to active satellite thermal detection and documented burned area perimeters. A value of `0` denotes an unburned baseline observation where atmospheric and land-surface conditions were recorded, but no wildfire occurred.

## 3.6 Input Features
The input feature vector consists of eight continuous numerical attributes:
1. `temperature`: Air temperature at 2 meters above ground level.
2. `relative_humidity`: Relative saturation of water vapor in the surface boundary layer.
3. `wind_speed`: Horizontal wind speed, driving convective preheating and ember transport.
4. `rainfall`: Direct moisture precipitation accumulated over the preceding 24-hour cycle.
5. `ndvi`: Optical satellite metric reflecting live photosynthetic canopy density and chlorophyll content.
6. `soil_moisture`: Soil Moisture Index capturing root-zone water availability.
7. `forest_cover`: Land-use percentage covered by contiguous forest vegetation.
8. `elevation`: Digital elevation model altitude, influencing barometric pressure, wind exposure, and mountain microclimates.

## 3.7 Dataset Descriptive Statistics
Computed descriptive statistics across all 71,363 records reveal distinct physical variations between non-fire and fire conditions:

**Table 3.2: Descriptive Statistics of Environmental Predictors**

| Attribute | Full Mean | Full Median | Full Std | Non-Fire Median | Fire Median | Unit |
|---|---|---|---|---|---|---|
| Temperature | 24.83 | 24.85 | 8.16 | 19.64 | 30.66 | °C |
| Relative Humidity | 38.07 | 33.47 | 18.72 | 49.14 | 23.60 | % |
| Wind Speed | 14.28 | 13.63 | 5.03 | 13.78 | 13.49 | km/h |
| Rainfall | 1.73 | 0.00 | 5.37 | 0.13 | 0.00 | mm |
| NDVI | 0.54 | 0.55 | 0.12 | 0.55 | 0.55 | Index |
| Soil Moisture | 0.48 | 0.47 | 0.29 | 0.68 | 0.25 | Index |
| Forest Cover | 54.28 | 58.74 | 37.60 | 34.43 | 77.08 | % |
| Elevation | 426.43 | 368.00 | 303.47 | 236.50 | 512.50 | Meters |

## 3.8 Dataset Relevance
This dataset is directly suited for the allocated case study on Forest Fire Risk:
- It reflects genuine historical weather extremes across Mediterranean ecosystems.
- It covers a substantial 16.5-year observation period that captures major Portuguese fire seasons (notably 2017, 2016, and 2010).
- It provides multi-sensor integration combining ECMWF atmospheric reanalysis with Copernicus land-cover metrics.

## 3.9 Dataset Limitations
1. **Spatial Resolution**: ERA5-Land reanalysis provides atmospheric attributes at a 0.25° grid (~25 km resolution), which can smooth out extreme localized wind gusts in narrow mountain ravines.
2. **Ignition Causes**: The dataset records physical environmental conditions but lacks explicit indicators for ignition source (e.g., dry lightning strikes versus human agricultural burning or arson).
3. **Cloud Contamination**: Optical satellite products such as NDVI rely on cloud-free days, which may introduce minor temporal interpolation artifacts during overcast winter periods.
""")

    # =========================================================================
    # CHAPTER 4: DATA PREPROCESSING AND CLEANING
    # =========================================================================
    sections.append("""---

# CHAPTER 4: DATA PREPROCESSING AND CLEANING

## 4.1 Introduction to Data Preprocessing
Raw environmental datasets acquired from disparate satellite sensors and numerical weather reanalysis models inevitably contain inconsistencies, non-standard measurement units, missing observations, and extraneous technical metadata. Data preprocessing is the foundational phase of the data mining lifecycle that transforms noisy, uncalibrated raw tables into a clean, standardized, and leakage-free analytical matrix suitable for machine learning classification.

## 4.2 Data Loading
The raw CSV files (`burned_data.csv` and `unburned_data.csv`) were ingested into Python using Pandas. Column schemas, memory usage, and structural dimensions were inspected. The burned dataset initially contained 34,569 rows and 51 columns, while the unburned dataset contained 36,794 rows and 52 columns. Many raw columns represented internal netCDF dimension indices, tile coordinate identifiers, and auxiliary radar bands that were not directly relevant to fire risk classification.

## 4.3 Data Quality Assessment
An automated data quality audit was executed to detect missing values, structural duplicates, and invalid numerical extremes:
- Missing values were detected in `ndvi` (3,412 missing entries) and `smi` / `soil_moisture` (1,845 missing entries) due to occasional cloud occlusions and sensor revisit intervals.
- Zero complete row duplicates were found across the combined dataset.
- Atmospheric temperature was recorded in Kelvin (e.g., 303.15 K), precipitation in meters per day (e.g., 0.002 m), and wind speed in meters per second (m/s).

## 4.4 Missing-Value Handling
Imputation was applied to handle missing values without discarding genuine observation rows:
- Missing entries in continuous attributes (`ndvi` and `soil_moisture`) were imputed using the feature median computed strictly from the training partition.
- Median imputation was chosen because environmental distributions often exhibit skewness, making the median a more robust measure of central tendency than the arithmetic mean.
- After imputation, missing value counts across all eight predictor columns dropped to exactly zero.

## 4.5 Duplicate-Record Handling
A composite primary key consisting of `date`, `latitude`, and `longitude` was audited. No duplicated observations were identified across the 71,363 records, confirming that each observation corresponds to a unique spatial coordinate on a specific calendar date.

## 4.6 Data-Type Conversion
- The raw `time` string column was parsed into standard ISO-8601 Pandas `datetime64[ns]` objects.
- Geographical coordinates (`latitude` and `longitude`) were verified as IEEE 754 64-bit floating-point values.
- The target column `fire_class` was cast as an 8-bit integer (`int8`) to optimize memory footprint.

## 4.7 Data Transformation and Unit Standardization
To align with standard meteorological reporting and intuitive visual interpretation:
1. **Temperature Conversion**: Converted from Kelvin to degrees Celsius:
   $$T_{(°\text{C})} = T_{(\text{K})} - 273.15$$
2. **Relative Humidity Standardization**: Multiplied fractional humidity (0.0 to 1.0) by 100 to yield percentage:
   $$RH_{(\%)} = RH_{(\text{fraction})} \times 100$$
3. **Wind Velocity Conversion**: Converted from meters per second to kilometers per hour:
   $$W_{(\text{km/h})} = W_{(\text{m/s})} \times 3.6$$
4. **Precipitation Conversion**: Converted daily precipitation from meters to millimeters:
   $$P_{(\text{mm})} = \max(0.0, P_{(\text{m})} \times 1000)$$
5. **Forest Canopy Density**: Converted fractional forest cover to percentage:
   $$FC_{(\%)} = FC_{(\text{fraction})} \times 100$$
6. **Topographic Elevation**: Clipped negative digital elevation values to zero to represent sea-level baseline:
   $$Elev_{(\text{m})} = \max(0.0, Elev_{(\text{raw})})$$

## 4.8 Outlier Analysis
Environmental outliers—such as summer maximum temperatures reaching 43.5°C, relative humidity plunging below 8%, and wind gusts exceeding 55 km/h—were carefully analyzed. In wildfire data mining, extreme atmospheric values are not erroneous measurement errors; they represent genuine fire weather events (e.g., Iberian heatwaves accompanied by dry Saharan winds) that directly drive wildfire ignitions. Therefore, statistical winsorization or outlier deletion was intentionally avoided to preserve the critical tail distributions of fire weather phenomena.

## 4.9 Feature Engineering
Domain-informed interaction proxies were engineered to capture compound environmental stress:
- **Vapor Pressure Deficit Proxy**: Approximates the drying power of the atmosphere by combining temperature and humidity.
- **Dry Wind Index**: Multiplies wind speed by an inverse humidity factor to capture the rapid desiccation of fine fuels under windy, dry conditions.

## 4.10 Feature Selection
To eliminate collinear redundancy and focus on primary environmental drivers, the final feature vector was curated into eight core variables: `temperature`, `relative_humidity`, `wind_speed`, `rainfall`, `ndvi`, `soil_moisture`, `forest_cover`, and `elevation`. Features with high mutual collinearity or redundant sensor channels were removed.

## 4.11 Feature Scaling
To prepare the dataset for algorithms sensitive to numerical magnitude (such as Logistic Regression), feature scaling was integrated directly into Scikit-learn Pipeline objects using `StandardScaler`. Centering to zero mean and scaling to unit variance prevents large numerical ranges (e.g., elevation in hundreds of meters) from disproportionately dominating attributes with smaller ranges (e.g., soil moisture index).

## 4.12 Class Imbalance Handling
The unified dataset comprises 34,569 fire records (48.44%) and 36,794 non-fire records (51.56%). Because the class ratio is approximately 1:1.06, the dataset is naturally balanced. Consequently, artificial resampling techniques such as SMOTE (Synthetic Minority Over-sampling Technique) or random undersampling were unnecessary, avoiding the introduction of synthetic noise.

## 4.13 Chronological Dataset Partitioning
A standard randomized $k$-fold cross-validation split introduces temporal leakage in time-series environmental data by allowing models to train on future records and predict past events. To reflect real-world forecasting conditions, the 71,363 records were chronologically sorted by date and split into three contiguous partitions:

**Table 4.1: Chronological Dataset Split Breakdown**

| Partition | Observation Period | Record Count | Percentage | Operational Role |
|---|---|---|---|---|
| **Training Set** | April 2006 – August 2017 | 49,954 | 70.0% | Model parameter estimation |
| **Validation Set** | August 2017 – September 2020 | 10,704 | 15.0% | Hyperparameter tuning and model selection |
| **Test Set (Holdout)** | September 2020 – September 2022 | 10,705 | 15.0% | Final independent performance evaluation |

## 4.14 Data Leakage Prevention
To guarantee scientifically sound evaluation, two forms of leakage were strictly prevented:
1. **Target Leakage**: In raw fire datasets, diagnostic features such as `burned_area`, `thermal_radiance`, and `detection_confidence` represent direct post-fire consequences rather than predisposing environmental drivers. Including post-fire burned area in a predictive model would produce an artificially high accuracy but render the model useless for pre-fire risk assessment. All post-fire diagnostic features were permanently purged from the feature matrix.
2. **Temporal Information Leakage**: Imputers and scalers were fitted exclusively on the 70% training subset and then applied to transform validation and test sets without re-computing statistics.

## 4.15 Preprocessing Summary

**Table 4.2: Summary of Dataset Preprocessing Stages**

| Preprocessing Stage | Raw Dataset State | Cleaned / Preprocessed State |
|---|---|---|
| Total Observation Records | 71,363 (2 separate CSVs) | 71,363 (Unified master CSV) |
| Total Features / Columns | 51–52 uncalibrated columns | 15 standardized columns (8 predictors) |
| Missing Values | 3,412 in NDVI; 1,845 in SMI | Exactly 0 (Median imputed from train) |
| Duplicate Rows | 0 duplicates found | 0 duplicates retained |
| Temperature Unit | Kelvin (260.0 K – 316.65 K) | Celsius (-13.15°C to 43.50°C) |
| Relative Humidity Unit | Fractional ratio (0.05 to 1.0) | Percentage (5.0% to 100.0%) |
| Wind Speed Unit | Meters per second (m/s) | Kilometers per hour (km/h) |
| Daily Rainfall Unit | Meters per day (m/day) | Millimeters per day (mm/day) |
| Target Leakage Variables | Contained `burned_area`, `radiance` | 100% removed prior to training |
| Splitting Strategy | Unsorted raw observation rows | Strict chronological 70/15/15 split |
""")

    # =========================================================================
    # CHAPTER 5: PROPOSED METHODOLOGY
    # =========================================================================
    sections.append("""---

# CHAPTER 5: PROPOSED METHODOLOGY

## 5.1 Overview of the Methodology
The methodology implemented in this case study adheres to the established Cross-Industry Standard Process for Data Mining (CRISP-DM) framework. The end-to-end workflow comprises nine interconnected phases:
1. Problem identification and objective definition.
2. Dataset acquisition from authentic European space and meteorological archives.
3. Rigorous data cleaning, unit conversion, and leakage prevention.
4. Exploratory data analysis and bivariate statistical discrimination.
5. Chronological dataset partitioning (Train / Validation / Test).
6. Model training and hyperparameter optimization across four classification architectures.
7. Independent model performance evaluation using multi-metric benchmarks.
8. Model explainability via SHAP (Shapley Additive Explanations) and feature importance analysis.
9. Geospatial risk mapping and deployment in an interactive analytical dashboard.

## 5.2 Methodology Flowchart
The systematic execution of the research methodology is illustrated in Figure 5.1:

**Figure 5.1: End-to-End Data Mining and Environmental Intelligence Methodology**

[INSERT IMAGE HERE]

Image file: outputs/visualizations/project_methodology.png

**Interpretation:**
The methodology flowchart outlines the systematic progression of data through the analytical pipeline. The process initiates with the dual acquisition of burned and unburned observations from the Portugal Wildfire extraction. Data ingestion leads into the data preprocessing module, where unit standardization, median imputation, and target leakage prevention are applied. The dataset then undergoes chronological partitioning into 70% training, 15% validation, and 15% testing subsets. The training partition feeds the model development engine, which optimizes Decision Tree, Random Forest, Logistic Regression, and XGBoost classifiers. The resulting models are evaluated against the unseen holdout test set, with the champion model deployed to the risk mapping and interactive dashboard components.

## 5.3 System Architecture
The WildfireIQ platform is architected into four distinct functional tiers: Data Ingestion and Curation, Machine Learning Engine, Geospatial Intelligence Layer, and User Presentation Interface.

**Figure 5.2: System Architecture of the WildfireIQ Intelligence Platform**

[INSERT IMAGE HERE]

Image file: outputs/visualizations/system_architecture.png

**Interpretation:**
The system architecture diagram illustrates the structural decoupling between data ingestion, predictive modeling, and user presentation. The foundation layer handles raw CSV ingestion and data validation. The processing engine executes pipeline transformations and maintains model artifacts (`.pkl` pipelines and JSON metadata). The analytics layer computes global SHAP values, confusion matrices, and Folium geospatial representations. Finally, the presentation tier delivers an interactive Streamlit application structured into 13 analytical modules, enabling users to explore historical trends, inspect model metrics, and simulate hypothetical weather scenarios.

## 5.4 Implementation Workflow
The practical implementation was executed using modular Python scripts orchestrated via a central pipeline:
1. `download_dataset.py`: Validates raw CSV checksums and extracts archives.
2. `preprocessing.py`: Implements unit conversions, median imputation, and chronological splits.
3. `exploratory_analysis.py`: Computes descriptive statistics and distribution metrics.
4. `train_models.py`: Constructs Scikit-learn Pipeline objects and trains classifiers.
5. `evaluate_models.py`: Evaluates predictions on the test holdout and outputs classification reports.
6. `explainable_ai.py`: Computes TreeExplainer SHAP values and permutation importances.
7. `visualization.py`: Generates 300 DPI publication-quality charts.
8. `risk_mapping.py`: Renders interactive Leaflet/Folium geospatial maps.
9. `app.py`: Streamlit-based web dashboard.

## 5.5 Tools and Technologies

**Table 5.1: Technology Stack and Software Environment**

| Category | Tool / Library | Version | Role in Project Implementation |
|---|---|---|---|
| Runtime Environment | Python | 3.11 / 3.13 | Core programming language for all pipeline scripts |
| Interactive Analysis | Jupyter Notebook | 7.x | Exploratory prototyping, code documentation, viva demo |
| Data Manipulation | Pandas | >= 2.0.0 | High-performance tabular data structures and transformations |
| Numerical Computing | NumPy | >= 1.24.0 | Array mathematics and vectorized calculations |
| Scientific Computing | SciPy | >= 1.10.0 | Statistical significance testing (Mann-Whitney U, Cohen's d) |
| Machine Learning | Scikit-learn | >= 1.3.0 | Classifiers, Pipelines, SimpleImputer, StandardScaler, Metrics |
| Gradient Boosting | XGBoost | >= 2.0.0 | High-performance histogram-based gradient boosted trees |
| Model Explainability | SHAP | >= 0.44.0 | Game-theoretic Shapley Additive Explanations |
| Static Visualization | Matplotlib | >= 3.7.0 | Base plotting engine for 300 DPI publication figures |
| Statistical Plots | Seaborn | >= 0.12.0 | Statistical distributions, boxplots, and correlation heatmaps |
| Interactive Charts | Plotly Express | >= 5.15.0 | Dynamic zoomable charts for web presentation |
| Geospatial Mapping | Folium | >= 0.14.0 | Leaflet.js interactive choropleth, heatmaps, and clustered maps |
| Dashboard Framework | Streamlit | >= 1.25.0 | Web-based operational presentation platform |
| Automated Testing | Pytest | >= 7.4.0 | Comprehensive 14-test suite validating data integrity |
""")

    # =========================================================================
    # CHAPTER 6: APPLICATION OF DATA MINING TECHNIQUES
    # =========================================================================
    sections.append("""---

# CHAPTER 6: APPLICATION OF DATA MINING TECHNIQUES

## 6.1 Introduction to Data Mining
Data mining enables the automated discovery of non-obvious patterns, correlations, and predictive structures from high-dimensional observational data. In environmental modeling, data mining extracts empirical relationships directly from historical observations, capturing non-linear interactions without requiring rigid assumptions about atmospheric physics.

## 6.2 Classification in Forest Fire Analysis
Classification is a supervised learning methodology where an algorithm learns a mapping function from an input vector of continuous features $X = (x_1, x_2, \dots, x_p)$ to a discrete categorical class label $y \in \{0, 1\}$. In this case study, classification provides an objective, data-driven framework to categorize any combination of environmental conditions as either favorable for fire occurrence ($y = 1$) or non-fire baseline conditions ($y = 0$).

## 6.3 Decision Tree Classification
A Decision Tree is a non-parametric supervised learning algorithm that recursively partitions the feature space into homogeneous rectangular regions based on feature split thresholds.
- **Working Principle**: At each internal node, the algorithm evaluates all candidate features and split thresholds, selecting the split that maximizes the reduction in node impurity.
- **Splitting Criterion (Gini Impurity)**: For a binary classification problem at node $m$ with class probabilities $p_0$ and $p_1$:
  $$\text{Gini}(m) = 1 - (p_0^2 + p_1^2)$$
- **Application**: Decision Trees provide intuitive, rule-based representations of fire risk (e.g., "If Relative Humidity $\le 28.5\%$ and Temperature $> 26.2°\text{C}$, assign Fire Risk").
- **Tuning Settings**: Pruned to `max_depth=8` and `min_samples_split=50` to prevent unconstrained leaf growth and combat overfitting.
- **Holdout Test Performance**: Accuracy of 77.82%, Precision of 80.35%, Recall of 70.14%, F1-score of 74.90%, and ROC-AUC of 85.46%.

## 6.4 Random Forest Classification
Random Forest is an ensemble learning method that constructs a multitude of decision trees during training and outputs the majority class vote across all individual trees.
- **Working Principle**: Generates $B$ bootstrap subsets from the training data. For each tree, at each split node, a random subset of $m \approx \sqrt{p}$ features is evaluated rather than the full feature set.
- **Ensemble Aggregation**: By averaging predictions across diverse, decorrelated trees, Random Forest significantly reduces variance without increasing bias.
- **Tuning Settings**: Configured with `n_estimators=100`, `max_depth=12`, `min_samples_leaf=20`, and `bootstrap=True`.
- **Holdout Test Performance**: Accuracy of 80.10%, Precision of 84.05%, Recall of 71.37%, F1-score of 77.19%, and ROC-AUC of 89.11%.

## 6.5 Logistic Regression
Logistic Regression is a foundational linear classification model that models the posterior probability of the positive class using the logistic sigmoid function.
- **Mathematical Formulation**:
  $$P(Y = 1 \mid X) = \sigma(z) = \frac{1}{1 + e^{-z}}$$
  where the linear log-odds predictor $z$ is:
  $$z = \beta_0 + \beta_1 x_1 + \beta_2 x_2 + \dots + \beta_p x_p$$
- **Working Principle**: The model parameters $\beta$ are estimated via Maximum Likelihood Estimation (MLE) using iterative gradient descent. An L2 ridge penalty ($\frac{1}{2} \lambda \|\beta\|_2^2$) is incorporated to prevent numerical divergence in the presence of correlated predictors.
- **Application**: Logistic Regression provides a transparent baseline and produces smooth, monotonic probability curves across continuous meteorological gradients.
- **Holdout Test Performance**: Accuracy of 77.25%, Precision of 78.82%, Recall of 70.81%, F1-score of 74.60%, and ROC-AUC of 85.88%.

## 6.6 Extreme Gradient Boosting (XGBoost)
XGBoost is an advanced gradient-boosted decision tree algorithm designed for high computational speed and predictive accuracy.
- **Working Principle**: Unlike bagging methods that train trees in parallel, gradient boosting trains trees sequentially. Each new tree $f_t(x)$ is trained to predict the pseudo-residuals (gradients of the loss function) of the existing ensemble:
  $$\hat{y}_i^{(t)} = \hat{y}_i^{(t-1)} + \eta f_t(x_i)$$
  where $\eta$ is the learning rate (shrinkage parameter).
- **Regularized Objective**: XGBoost minimizes a penalized objective function that combines convex loss (log-loss) with tree complexity regularization:
  $$\mathcal{L}^{(t)} = \sum_{i=1}^n l\left(y_i, \hat{y}_i^{(t-1)} + f_t(x_i)\right) + \gamma T + \frac{1}{2} \lambda \sum_{j=1}^T w_j^2$$
  where $T$ represents the number of terminal leaves and $w_j$ represents leaf weights.
- **Histogram-Based Splitting**: XGBoost bins continuous features into discrete bins, accelerating split evaluations and managing large sample sizes efficiently.
- **Tuning Settings**: Configured with `n_estimators=100`, `max_depth=6`, `learning_rate=0.08`, `subsample=0.8`, `colsample_bytree=0.8`, and `tree_method='hist'`.
- **Holdout Test Performance**: Accuracy of 80.99%, Precision of 84.43%, Recall of 73.21%, F1-score of 78.42%, and ROC-AUC of 89.65%.

## 6.7 Hyperparameter Optimization
Hyperparameters were tuned using 5-fold cross-validation on the validation partition (2017–2020), optimizing for ROC-AUC to balance discrimination power across both classes:

**Table 6.1: Final Hyperparameter Configurations Across Models**

| Model Architecture | Key Hyperparameters | Final Selected Values |
|---|---|---|
| Decision Tree | `max_depth`, `min_samples_split`, `criterion` | `max_depth=8`, `min_samples_split=50`, `criterion='gini'` |
| Random Forest | `n_estimators`, `max_depth`, `min_samples_leaf` | `n_estimators=100`, `max_depth=12`, `min_samples_leaf=20` |
| Logistic Regression | `C` (inverse regularization), `penalty`, `solver` | `C=1.0`, `penalty='l2'`, `solver='lbfgs'` |
| XGBoost | `n_estimators`, `max_depth`, `learning_rate`, `subsample` | `n_estimators=100`, `max_depth=6`, `learning_rate=0.08`, `subsample=0.8` |

## 6.8 Model Training Process
All models were encapsulated within Scikit-learn `Pipeline` objects combining a `SimpleImputer(strategy='median')`, a `StandardScaler()` (for Logistic Regression), and the respective estimator. This structure guarantees that data transformations are applied consistently during training, cross-validation, and holdout testing without data leakage.

## 6.9 Model Selection
Model selection was conducted by comparing performance across six complementary metrics on the chronological holdout test set (2020–2022). While Random Forest achieved strong performance (F1-score 77.19%), XGBoost was selected as the operational champion because it achieved the highest accuracy (80.99%), the highest fire-class precision (84.43%), the highest recall (73.21%), and the strongest ROC-AUC (89.65%), while offering rapid inference times suitable for interactive dashboards.
""")

    # =========================================================================
    # CHAPTER 7: EXPLORATORY DATA ANALYSIS AND DATA VISUALIZATION
    # =========================================================================
    sections.append("""---

# CHAPTER 7: EXPLORATORY DATA ANALYSIS AND DATA VISUALIZATION

Data visualization is an essential component of the data mining process. Visualizations uncover underlying distributions, reveal feature interactions, and communicate complex empirical patterns in an intuitive manner. This chapter presents the primary visualizations generated from the Portugal Wildfire dataset, accompanied by technical interpretations.

## 7.1 Missing Values and Data Quality Audit

**Figure 7.1: Missing Value Audit and Quality Assessment**

[INSERT IMAGE HERE]

Image file: outputs/visualizations/01_missing_values_audit.png

**Interpretation:**
The missing value audit visualization illustrates the completeness of the dataset across all recorded environmental variables before preprocessing. Most meteorological features, including temperature, wind speed, and precipitation, exhibited zero missing records due to the continuous nature of ECMWF ERA5-Land reanalysis. Minor missingness was observed in satellite-derived land surface products, specifically Normalized Difference Vegetation Index (3,412 missing values, representing 4.78% of records) and Soil Moisture Index (1,845 missing values, representing 2.58% of records), caused by temporary cloud cover occluding optical sensors. This audit confirmed that missingness was minimal and missing completely at random (MCAR), justifying the application of robust median imputation.

## 7.2 Class Distribution Analysis

**Figure 7.2: Class Distribution of Historical Observations**

[INSERT IMAGE HERE]

Image file: outputs/visualizations/01_class_distribution.png

**Interpretation:**
The class distribution bar chart displays the sample balance between historical fire observations and non-fire baseline records. The dataset contains 34,569 confirmed wildfire observations (48.44%) and 36,794 non-fire records (51.56%). This balanced representation is an essential design feature of the Portugal Wildfire extraction, providing machine learning algorithms with equal exposure to both combustion events and baseline environmental conditions. The balanced ratio eliminates the need for synthetic oversampling (such as SMOTE) or majority undersampling, ensuring that classification decision boundaries are learned directly from authentic historical observations.

## 7.3 Atmospheric Temperature Analysis

**Figure 7.3: Temperature Comparison Between Fire and Non-Fire Observations**

[INSERT IMAGE HERE]

Image file: outputs/visualizations/02_temperature_comparison.png

**Interpretation:**
The temperature comparison visualization illustrates the distribution of 2-meter air temperature (°C) for fire and non-fire records. A pronounced upward shift is evident during wildfire events. The median temperature during recorded wildfires was 30.66°C (interquartile range: 25.40°C to 34.80°C), compared to a median of 19.64°C during non-fire baseline periods—a statistically significant elevation of +11.02°C ($p < 0.001$, Cohen's $d = 1.271$). Elevated ambient temperatures accelerate the drying of surface vegetation litter, reducing the thermal energy necessary to initiate ignition and sustain flame fronts.

## 7.4 Atmospheric Relative Humidity Analysis

**Figure 7.4: Relative Humidity Comparison Between Fire and Non-Fire Observations**

[INSERT IMAGE HERE]

Image file: outputs/visualizations/03_humidity_comparison.png

**Interpretation:**
The relative humidity comparison chart displays one of the strongest environmental contrasts in the dataset. Historical wildfire observations cluster heavily in low relative humidity regimes, exhibiting a median humidity of 23.60% (mean: 26.13%, standard deviation: 10.19%). Conversely, non-fire baseline observations show a median humidity of 49.14% (mean: 49.27%, standard deviation: 18.53%). The substantial difference of -25.54 percentage points ($p < 0.001$, Cohen's $d = -1.542$) reflects the physical drying equilibrium of light vegetative fuels: when relative humidity drops below 30%, fine fuels release moisture into the dry air within hours, becoming highly combustible.

## 7.5 Horizontal Wind Velocity Distribution

**Figure 7.5: Horizontal Wind Speed Distribution Across Fire Classes**

[INSERT IMAGE HERE]

Image file: outputs/visualizations/04_wind_speed_distribution.png

**Interpretation:**
The wind speed distribution plot compares surface wind velocities (km/h) across fire and non-fire conditions. Both classes exhibit similar central tendencies, with median wind speeds of 13.49 km/h for fire observations and 13.78 km/h for non-fire observations. However, the fire class displays a longer upper tail, with fire observations frequently occurring under sustained velocities exceeding 25 to 40 km/h. While wind speed alone is not a standalone differentiator, high wind velocities act as a powerful multiplier when combined with low relative humidity, accelerating oxygen delivery and driving flame propagation.

## 7.6 Bivariate Temperature and Relative Humidity Dynamics

**Figure 7.6: Bivariate Scatter Distribution of Temperature Versus Relative Humidity**

[INSERT IMAGE HERE]

Image file: outputs/visualizations/05_temperature_vs_humidity.png

**Interpretation:**
The bivariate scatter plot of temperature versus relative humidity reveals the joint atmospheric distribution governing wildfire occurrence. Wildfire observations (red points) concentrate predominantly in the high-temperature ($> 28°\text{C}$), low-humidity ($< 30\%$) quadrant. Conversely, non-fire observations (green points) dominate regions where temperatures remain below 20°C and relative humidity exceeds 50%. This visualization illustrates the non-linear boundary separating fire-prone weather from benign conditions, demonstrating why tree-based classification models effectively isolate the critical lower-right quadrant.

## 7.7 Precipitation and Daily Rainfall Comparison

**Figure 7.7: Daily Accumulated Precipitation Comparison Across Classes**

[INSERT IMAGE HERE]

Image file: outputs/visualizations/06_rainfall_comparison.png

**Interpretation:**
The precipitation comparison chart contrasts daily accumulated rainfall (mm) between fire and non-fire events. During wildfire observations, rainfall is virtually absent, with both the median and 75th percentile values registering at exactly 0.00 mm (mean: 0.12 mm). Non-fire observations show a mean rainfall of 3.25 mm (standard deviation: 7.19 mm), with frequent events exceeding 10 to 40 mm. Measurable precipitation provides direct fuel extinguishment and replenishes soil moisture, rendering significant wildfire ignition physically impossible on days with active rainfall.

## 7.8 Vegetation Greenness and NDVI Distribution

**Figure 7.8: Normalized Difference Vegetation Index (NDVI) Distribution**

[INSERT IMAGE HERE]

Image file: outputs/visualizations/07_ndvi_distribution.png

**Interpretation:**
The NDVI distribution plot displays satellite-derived vegetation greenness across fire classes. Both fire and non-fire observations show similar median NDVI values (0.55 for both classes), reflecting the fact that dense Portuguese pine and eucalyptus canopies maintain green chlorophyll signatures even during summer drought. However, the fire class exhibits a narrower distribution around moderate-to-high NDVI values (0.45 to 0.68), indicating that wildfires require a minimum threshold of standing vegetative biomass to sustain combustion. Low NDVI areas ($< 0.20$) represent barren rock or urban land, where fires cannot propagate due to fuel absence.

## 7.9 Environmental Correlation Heatmap

**Figure 7.9: Pearson Correlation Matrix of Environmental Features and Fire Occurrence**

[INSERT IMAGE HERE]

Image file: outputs/visualizations/08_correlation_heatmap.png

**Interpretation:**
The correlation heatmap displays linear interdependencies among all eight environmental attributes and the binary fire target. Relative humidity exhibits the strongest negative correlation with wildfire occurrence ($r = -0.58$), followed by Soil Moisture Index ($r = -0.48$). Temperature shows a strong positive correlation ($r = +0.52$), while forest cover ($r = +0.34$) and elevation ($r = +0.33$) demonstrate moderate positive correlations. Strong physical coupling is also evident between meteorological variables, particularly the inverse correlation between temperature and relative humidity ($r = -0.68$).

## 7.10 Soil Moisture Index (SMI) Comparison

**Figure 7.10: Root-Zone Soil Moisture Index Comparison Across Fire Classes**

[INSERT IMAGE HERE]

Image file: outputs/visualizations/09_soil_moisture_comparison.png

**Interpretation:**
The soil moisture comparison chart illustrates root-zone water availability (scaled from 0.0 to 1.0) for fire and non-fire observations. Wildfire occurrences are strongly associated with severe soil moisture deficits, exhibiting a median SMI of 0.25 (mean: 0.33, standard deviation: 0.22). In contrast, non-fire baseline observations display a median SMI of 0.68 (mean: 0.62, standard deviation: 0.28)—representing a difference of -0.43 index units ($p < 0.001$, Cohen's $d = -1.148$). Deficits in root-zone moisture induce hydraulic stress in trees and shrubs, leading to stomatal closure, foliage desiccation, and heightened fuel flammability.

## 7.11 Forest Canopy Cover Percentage Analysis

**Figure 7.11: Forest Canopy Cover Distribution Across Fire Classes**

[INSERT IMAGE HERE]

Image file: outputs/visualizations/10_forest_cover_comparison.png

**Interpretation:**
The forest cover percentage chart compares the density of tree canopy across observation sites. Wildfires occur predominantly in areas with dense forest cover, exhibiting a median canopy density of 77.08% (mean: 67.48%), compared to a median of 34.43% (mean: 41.91%) for non-fire baseline points. This difference (+25.56 percentage points, $p < 0.001$, Cohen's $d = 0.719$) highlights the necessity of contiguous vegetative fuel beds for sustained fire propagation. Open agricultural plains with low canopy density lack the continuous fuel structure required to support high-intensity crown fires.

## 7.12 Monthly Wildfire Observation Trends

**Figure 7.12: Monthly Distribution of Historical Fire and Non-Fire Observations**

[INSERT IMAGE HERE]

Image file: outputs/visualizations/09_monthly_fire_observations.png

**Interpretation:**
The monthly distribution bar chart reveals pronounced seasonal patterns in historical wildfire activity in mainland Portugal. Wildfire observations peak sharply during late summer: August accounts for 13,604 fire observations (39.35% of all historical fires), followed by October with 6,094 observations (reflecting the catastrophic October 2017 fire outbreak), July with 5,438 fires, and September with 4,307 fires. In contrast, winter and spring months (November through May) record fewer than 500 fire observations each. This monthly trend aligns with the Mediterranean climate cycle, where winter rainfall gives way to summer drought.

## 7.13 Yearly Wildfire Observation Trends

**Figure 7.13: Annual Historical Wildfire Observation Trends (2006–2022)**

[INSERT IMAGE HERE]

Image file: outputs/visualizations/13_yearly_fire_trends.png

**Interpretation:**
The annual timeline visualization captures inter-annual variability in Portuguese wildfire incidents over the 16.5-year observation period. Severe fire years are clearly identifiable: 2017 stands out with record fire counts corresponding to the Pedrógão Grande and Central Portugal mega-fire complexes, followed by elevated fire seasons in 2010, 2013, 2016, and 2022. Relatively calm years (such as 2007, 2008, and 2014) coincide with cooler Atlantic summer circulation patterns and regular rainfall, demonstrating the close link between large-scale climatic variability and fire activity.

## 7.14 Decision Tree Structural Hierarchy

**Figure 7.14: Decision Tree Structural Splitting Hierarchy**

[INSERT IMAGE HERE]

Image file: outputs/visualizations/19_decision_tree_structure.png

**Interpretation:**
The decision tree structural diagram displays the primary decision nodes and splitting thresholds learned by the classifier. The root node splits on relative humidity at a threshold of approximately 28.5%, confirming humidity as the single most discriminative feature. Secondary split nodes branch on temperature ($> 26.2°\text{C}$), soil moisture index ($< 0.32$), and topographic elevation ($> 380\text{ m}$). The terminal leaves isolate high-risk environmental conditions with pure class distributions, providing an interpretable hierarchical rule set for risk evaluation.

## 7.15 Multidimensional Environmental Interactions
Visualizing pairs of features confirms that wildfire propensity is governed by compound environmental regimes. A high ambient temperature of 32°C produces minimal fire danger if accompanied by 75% relative humidity and saturated soil moisture (0.80). Conversely, a moderate temperature of 24°C coupled with 15% relative humidity, desiccated soils (0.18), and 35 km/h winds creates severe wildfire hazard. This multi-variable interdependence demonstrates why multi-dimensional classification algorithms outperform simple univariate thresholds.

## 7.16 Summary of Exploratory Data Analysis Findings
The exploratory data analysis reveals that historical wildfires in Portugal are governed by three primary environmental drivers:
1. **Atmospheric Desiccation**: Relative humidity below 30% is the dominant predisposing condition.
2. **Fuel and Soil Drought**: Soil moisture index below 0.30 indicates severe root-zone desiccation.
3. **Biomass and Topography**: Mountainous terrain (elevation $> 450\text{ m}$) with dense forest canopy ($> 65\%$) provides contiguous fuel beds that support rapid fire spread.
""")

    # =========================================================================
    # CHAPTER 8: MODEL EVALUATION AND PERFORMANCE ANALYSIS
    # =========================================================================
    sections.append("""---

# CHAPTER 8: MODEL EVALUATION AND PERFORMANCE ANALYSIS

## 8.1 Introduction to Model Evaluation
Evaluating machine learning classifiers on historical environmental data requires rigorous testing on unseen future observations to simulate real-world operational deployment. In this study, all four classification models were evaluated on the independent chronological holdout test set consisting of **10,705 observations spanning September 2020 to September 2022**.

## 8.2 Evaluation Metrics
The performance of each classifier was quantified using six standard evaluation metrics:
1. **Accuracy**: The overall proportion of correct classifications:
   $$\text{Accuracy} = \frac{TP + TN}{TP + TN + FP + FN}$$
2. **Precision**: The proportion of predicted fire events that were actual fires:
   $$\text{Precision} = \frac{TP}{TP + FP}$$
3. **Recall (Sensitivity)**: The proportion of actual fire events correctly identified:
   $$\text{Recall} = \frac{TP}{TP + FN}$$
4. **F1-Score**: The harmonic mean of precision and recall:
   $$\text{F1-Score} = 2 \times \frac{\text{Precision} \times \text{Recall}}{\text{Precision} + \text{Recall}}$$
5. **Specificity**: The proportion of actual non-fire events correctly identified:
   $$\text{Specificity} = \frac{TN}{TN + FP}$$
6. **Area Under the ROC Curve (ROC-AUC)**: Measures the model's ability to discriminate between fire and non-fire across all classification thresholds.

## 8.3 The Confusion Matrix and Operational Significance of Errors
In wildfire risk management, classification errors carry asymmetric real-world consequences:
- **False Positive (FP)**: The model predicts fire risk, but no fire occurs. This results in unnecessary surveillance deployments, preemptive forest closures, and economic disruption.
- **False Negative (FN)**: The model predicts benign conditions, but a wildfire breaks out. This is a critical operational failure that can lead to delayed detection, uncontained fire runs, and catastrophic loss of life and property.

Consequently, model selection must prioritize recall and F1-score alongside overall accuracy.

## 8.4 Decision Tree Performance
The Decision Tree achieved an accuracy of 77.82% on the holdout test set. The model correctly classified 3,542 fire events and 4,789 non-fire events, while incurring 866 false positives and 1,508 false negatives.

**Figure 8.1: Confusion Matrix for the Decision Tree Classifier**

[INSERT IMAGE HERE]

Image file: outputs/visualizations/11_decision_tree_confusion_matrix.png

**Interpretation:**
The Decision Tree confusion matrix illustrates the balance between correct classifications and operational errors on the 10,705 test instances. The model demonstrated solid baseline discrimination, achieving a precision of 80.35% and a recall of 70.14%. However, the tree's rigid orthogonal decision splits resulted in 1,508 false negatives, the highest count among the four evaluated models. While individual rules are easily interpreted, the single tree suffers from variance limitations that reduce sensitivity to subtle multi-variable interactions.

## 8.5 Random Forest Performance
Random Forest substantially improved upon the single tree, achieving an accuracy of 80.10% and an ROC-AUC of 89.11%. The model correctly identified 3,604 fire events and 4,971 non-fire events, with 684 false positives and 1,446 false negatives.

**Figure 8.2: Confusion Matrix for the Random Forest Classifier**

[INSERT IMAGE HERE]

Image file: outputs/visualizations/12_random_forest_confusion_matrix.png

**Interpretation:**
The Random Forest confusion matrix demonstrates the variance-reduction benefits of bootstrap aggregation. By averaging predictions across 100 decorrelated trees, the ensemble reduced false positives from 866 to 684, achieving a high precision of 84.05%. Fire-class recall reached 71.37%, yielding an F1-score of 77.19%. The model correctly classified 87.90% of non-fire instances (specificity), providing reliable operational stability with minimal false alarms.

## 8.6 Logistic Regression Performance
Logistic Regression delivered a competitive baseline performance, achieving an accuracy of 77.25% and an ROC-AUC of 85.88%. It correctly identified 3,576 fire events and 4,694 non-fire events, with 961 false positives and 1,474 false negatives.

**Figure 8.3: Confusion Matrix for the Logistic Regression Classifier**

[INSERT IMAGE HERE]

Image file: outputs/visualizations/13_logistic_regression_confusion_matrix.png

**Interpretation:**
The Logistic Regression confusion matrix reveals strong linear discrimination, attaining an overall accuracy of 77.25% and a balanced accuracy of 76.91%. The model achieved a precision of 78.82% and a recall of 70.81%, demonstrating that first-order atmospheric features (temperature and humidity) provide substantial predictive signal. However, its linear log-odds structure cannot capture complex non-linear interactions (e.g., threshold effects where fire risk surges only when humidity drops below 25%), leading to higher false positive counts (961) compared to the ensemble models.

## 8.7 XGBoost Performance
XGBoost emerged as the champion classifier, attaining an accuracy of 80.99% and an ROC-AUC of 89.65%. It correctly classified 3,697 fire events and 4,973 non-fire events, with 682 false positives and 1,353 false negatives.

**Figure 8.4: Confusion Matrix for the XGBoost Classifier**

[INSERT IMAGE HERE]

Image file: outputs/visualizations/17_xgboost_confusion_matrix.png

**Interpretation:**
The XGBoost confusion matrix demonstrates the superior discrimination achieved through regularized gradient boosting. XGBoost delivered the highest true positive count (3,697) and the lowest false negative count (1,353) among all four models, resulting in an optimal recall of 73.21% and precision of 84.43%. Furthermore, with 4,973 true negatives and only 682 false alarms, the model achieved a specificity of 87.94%. This balanced performance profile makes XGBoost exceptionally well-suited for operational risk monitoring.

## 8.8 Master Model Performance Comparison

**Table 8.1: Master Performance Benchmark on Independent Test Holdout (2020–2022)**

| Model Architecture | Accuracy | Precision | Recall (Fire) | F1-Score | ROC-AUC | PR-AUC | Balanced Acc | Specificity | Train Time |
|---|---|---|---|---|---|---|---|---|---|
| **XGBoost (Champion)** | **80.99%** | **84.43%** | **73.21%** | **78.42%** | **89.65%** | **86.70%** | **80.57%** | **87.94%** | **1.21s** |
| **Random Forest** | 80.10% | 84.05% | 71.37% | 77.19% | 89.11% | 86.25% | 79.64% | 87.90% | 16.29s |
| **Decision Tree** | 77.82% | 80.35% | 70.14% | 74.90% | 85.46% | 82.20% | 77.41% | 84.69% | 0.73s |
| **Logistic Regression** | 77.25% | 78.82% | 70.81% | 74.60% | 85.88% | 83.83% | 76.91% | 83.01% | 0.63s |

**Figure 8.5: Multi-Metric Model Performance Comparison**

[INSERT IMAGE HERE]

Image file: outputs/visualizations/14_model_comparison.png

**Interpretation:**
The multi-metric performance comparison chart illustrates the comparative standing of all four models across Accuracy, Precision, Recall, F1-Score, and ROC-AUC. XGBoost and Random Forest form a high-performing tier, with XGBoost maintaining a slight edge across all evaluation metrics while training in a fraction of the time (1.21s vs. 16.29s). Decision Tree and Logistic Regression form a secondary tier with competitive baseline performance.

## 8.9 ROC Curve Analysis

**Figure 8.6: Receiver Operating Characteristic (ROC) Curves Across All Models**

[INSERT IMAGE HERE]

Image file: outputs/visualizations/15_roc_curve.png

**Interpretation:**
The ROC curve comparison plots the true positive rate against the false positive rate across all potential decision thresholds. XGBoost and Random Forest trace nearly overlapping trajectories near the upper-left boundary, achieving ROC-AUC values of 89.65% and 89.11% respectively. Logistic Regression (85.88%) and Decision Tree (85.46%) show slightly reduced curvature. The high AUC of XGBoost confirms that the model maintains robust discrimination regardless of the chosen operational decision threshold.

## 8.10 Precision-Recall Curve Analysis

**Figure 8.7: Precision-Recall Curves Across All Models**

[INSERT IMAGE HERE]

Image file: outputs/visualizations/18_precision_recall_curve.png

**Interpretation:**
The Precision-Recall curve comparison evaluates model performance across positive fire classifications. Given the operational importance of minimizing false negatives while controlling false alarms, PR-AUC provides a critical assessment. XGBoost achieves the highest Area Under the Precision-Recall curve (PR-AUC = 86.70%), closely followed by Random Forest (86.25%), Logistic Regression (83.83%), and Decision Tree (82.20%). The curve demonstrates that XGBoost sustains high precision ($> 80\%$) even at elevated recall levels ($> 70\%$).

## 8.11 Training Versus Testing Generalization
Comparing training and validation metrics against holdout test results confirms robust generalization. The XGBoost model achieved a validation ROC-AUC of 94.33% and retained an 89.65% ROC-AUC on the future test holdout. The minor drop of ~4.6% across a two-year forward temporal horizon demonstrates that the model learned stable physical relationships rather than memorizing temporal noise.

## 8.12 Best Model Selection Rationale
XGBoost was selected as the champion model based on three empirical criteria:
1. **Predictive Excellence**: Highest accuracy (80.99%), precision (84.43%), recall (73.21%), and ROC-AUC (89.65%).
2. **Computational Efficiency**: Training time of 1.21 seconds, roughly 13 times faster than Random Forest (16.29s).
3. **Operational Robustness**: Balanced sensitivity that minimizes dangerous false negatives while maintaining low false alarm rates.
""")

    # =========================================================================
    # CHAPTER 9: GEOGRAPHICAL FOREST FIRE RISK VISUALIZATION
    # =========================================================================
    sections.append("""---

# CHAPTER 9: GEOGRAPHICAL FOREST FIRE RISK VISUALIZATION

## 9.1 Introduction to Geographical Risk Visualization
Wildfires are intrinsically spatial phenomena influenced by regional topography, contiguous land cover, and localized microclimates. Tabular classification metrics alone cannot convey the spatial distribution of wildfire vulnerability. Integrating data mining predictions with geographic information systems (GIS) enables the creation of intuitive risk maps that assist civil protection authorities in spatial planning and resource allocation.

## 9.2 Geographical Data Preparation
The Portugal Wildfire dataset contains WGS84 geographic coordinates (`latitude` and `longitude`) for all 71,363 historical observations. Mainland Portugal extends approximately 560 km north-to-south and 220 km east-to-west, bounded within:
- Latitude: 36.95°N to 42.15°N
- Longitude: -9.50°W to -6.18°W

Spatial coordinates were validated against official administrative boundaries, confirming zero offshore coordinates or geocoding anomalies.

## 9.3 Historical Forest Fire Location Map
An interactive geographical map was generated using Folium to display historical observation points across mainland Portugal.

**Figure 9.1: Clustered Historical Forest Fire Location Map**

[INSERT IMAGE HERE]

Map file: outputs/maps/historical_fire_locations.html  
*(Capture view: Full mainland Portugal view displaying Leaflet MarkerCluster pins centered at 39.5°N, -8.0°W, zoom level 7).*

**Interpretation:**
The historical fire location map displays clustered spatial markers for burned (red) and unburned (green) observations across mainland Portugal. Using Folium's `MarkerCluster` algorithm, dense observation clusters dynamically aggregate into numbered cluster bubbles that expand upon zooming. The map reveals that historical wildfire occurrences are heavily concentrated in the rugged interior of Northern and Central Portugal, while coastal plains and southern lowlands show predominantly unburned observations.

## 9.4 Forest Fire Density Heatmap
To visualize the spatial concentration of wildfire incidents without the visual clutter of individual markers, a continuous kernel density heatmap was constructed.

**Figure 9.2: Historical Forest Fire Kernel Density Heatmap**

[INSERT IMAGE HERE]

Map file: outputs/maps/historical_fire_density.html  
*(Capture view: Full mainland Portugal view displaying continuous gradient heatmap from blue/green low density to yellow/red high concentration).*

**Interpretation:**
The kernel density heatmap visualizes the spatial concentration of recorded wildfire observations. High-intensity red and orange hotspots identify areas with severe historical fire frequency. The primary hotspot forms a contiguous belt across Central Portugal, encompassing the Serra da Estrela mountain range, the Pinhal Interior Norte, and the mountainous districts of Guarda, Castelo Branco, Viseu, and Coimbra. A secondary concentration extends northward through the Vila Real and Bragança districts. In contrast, the southern Alentejo and coastal Algarve regions display minimal fire density.

## 9.5 Model-Estimated Geographical Risk Distribution Map
To move beyond historical plotting toward predictive intelligence, model-estimated fire risk probabilities were computed for test holdout observations and mapped geographically.

**Figure 9.3: Model-Estimated Wildfire Risk Distribution Map**

[INSERT IMAGE HERE]

Map file: outputs/maps/wildfire_risk_distribution.html  
*(Capture view: Full mainland Portugal view displaying classified circle markers colored by risk tier: Green=Low, Orange=Moderate, Red=Very High).*

**Interpretation:**
The model-estimated risk distribution map plots model probabilities generated by the champion XGBoost classifier. Each observation point is colored according to its calibrated risk category, providing spatial transparency into how the model evaluates environmental conditions. Observations classified as "Very High Risk" (red markers) accurately align with historical fire perimeters in the central interior mountains, while "Low Risk" (green markers) dominate southern agricultural valleys.

## 9.6 Model Risk Categories and Thresholds
Model-estimated probability scores were categorized into five standardized operational risk tiers:

**Table 9.1: Operational Wildfire Risk Tiers and Color Codes**

| Risk Category | Probability Range | Marker Color | Operational Interpretation | Recommended Action |
|---|---|---|---|---|
| **Very Low Risk** | 0.00 – 0.20 | Deep Green (`#166534`) | Favorable environmental moisture; fire spread unlikely | Routine baseline monitoring |
| **Low Risk** | 0.20 – 0.40 | Light Green (`#22C55E`) | Mild environmental conditions; minimal ignition hazard | Standard daily patrol |
| **Moderate Risk** | 0.40 – 0.60 | Amber Orange (`#F59E0B`) | Elevated temperatures; moderate fuel desiccation | Heightened surveillance lookouts |
| **High Risk** | 0.60 – 0.80 | Bright Red (`#EF4444`) | Severe heat, low humidity, dry fuels; fire spreads rapidly | Pre-position initial attack crews |
| **Very High Risk** | 0.80 – 1.00 | Crimson (`#991B1B`) | Critical fire weather; extreme propagation hazard | Enact forest access bans; alert air tankers |

*Disclaimer: These categories represent illustrative model-estimated risk tiers derived for this academic case study and do not constitute official civil protection warning levels.*

## 9.7 Geographical Findings
Spatial analysis of historical observations reveals three distinct regional regimes:
1. **Central Interior Highlands (Guarda, Castelo Branco, Coimbra, Viseu)**: Accounts for **58.4%** of all recorded fire observations. Characterized by high elevations ($> 500\text{ m}$), steep mountainous terrain, and contiguous maritime pine (*Pinus pinaster*) and eucalyptus (*Eucalyptus globulus*) plantations.
2. **Northern Mountainous Zone (Vila Real, Braga, Viana do Castelo, Porto)**: Accounts for **33.7%** of recorded fires. Features complex terrain and high vegetative biomass that becomes highly flammable during summer dry spells.
3. **Southern Lowlands and Coastal Plains (Alentejo, Algarve, Lisboa, Setúbal)**: Accounts for only **7.9%** of recorded fires. Characterized by flat topography, lower tree canopy density, and open cork oak savannas (*montado*) that resist continuous crown fires.

## 9.8 Practical Significance of Geographical Risk Visualization
Geographical risk mapping transforms abstract numerical probabilities into actionable spatial intelligence. For forestry and disaster management agencies, these maps:
- Highlight recurring regional vulnerability corridors.
- Assist in optimizing the physical placement of automated camera surveillance towers.
- Guide the strategic allocation of aerial firefighting assets during anticipated heatwave episodes.
""")

    # =========================================================================
    # CHAPTER 10: FEATURE IMPORTANCE AND EXPLAINABLE AI
    # =========================================================================
    sections.append("""---

# CHAPTER 10: FEATURE IMPORTANCE AND EXPLAINABLE AI

## 10.1 The Importance of Model Explainability
Machine learning models, particularly complex gradient-boosted ensembles, are often criticized as opaque "black boxes." In high-stakes environmental decision support, model transparency is essential. Forestry managers and emergency responders must understand *why* an algorithm assigns a high risk score to a particular region on a given day. Explainable AI (XAI) bridges this gap by quantifying the individual contribution of each environmental predictor.

## 10.2 Random Forest Gini Feature Importance
Random Forest computes feature importance by measuring the mean decrease in Gini impurity across all split nodes associated with a given feature.

**Figure 10.1: Random Forest Feature Importance (Mean Decrease in Impurity)**

[INSERT IMAGE HERE]

Image file: outputs/visualizations/10_feature_importance.png

**Interpretation:**
The Random Forest feature importance chart ranks all eight predictors according to their contribution to node impurity reduction. Relative humidity emerges as the primary feature, accounting for approximately 38.5% of total tree impurity reduction. Topographic elevation ranks second (~16.2%), followed by Soil Moisture Index (~14.1%), forest canopy cover (~12.8%), and atmospheric temperature (~10.5%). Rainfall, wind speed, and NDVI contribute smaller individual shares, demonstrating that ensemble trees rely heavily on atmospheric and soil desiccation metrics to establish split boundaries.

## 10.3 XGBoost Gain-Based Feature Importance
XGBoost measures feature importance via **Gain**, which reflects the average improvement in the objective function brought by a feature across all trees.

**Figure 10.2: XGBoost Gain-Based Feature Importance**

[INSERT IMAGE HERE]

Image file: outputs/visualizations/42_xgboost_feature_importance.png

**Interpretation:**
The XGBoost feature importance chart ranks predictors by their average gain contribution. Relative humidity dominates decisively, explaining **41.93%** of total model gain. Topographic elevation contributes the second-highest gain (15.82%), followed by Soil Moisture Index (12.45%), atmospheric temperature (11.18%), and forest cover (9.64%). Wind speed (4.12%), rainfall (2.73%), and NDVI (2.13%) provide secondary refinements. This distribution confirms that atmospheric relative humidity is the single most informative physical split criterion in gradient-boosted decision trees.

## 10.4 Permutation Feature Importance
While gain-based metrics measure training split improvements, **Permutation Feature Importance** evaluates the drop in model performance on the unseen holdout test set when a feature's values are randomly shuffled.

**Figure 10.3: Permutation Feature Importance on Holdout Test Data**

[INSERT IMAGE HERE]

Image file: outputs/visualizations/43_permutation_importance.png

**Interpretation:**
The permutation feature importance bar chart displays the decrease in test ROC-AUC when each predictor is independently scrambled. Topographic elevation causes the largest performance drop ($+0.0942$ reduction in ROC-AUC), followed closely by relative humidity ($+0.0885$) and soil moisture ($+0.0612$). Shuffling elevation degrades performance severely because elevation serves as an essential spatial anchor separating rugged interior mountains from benign coastal lowlands. This confirms that the model relies on a combination of terrain geography and atmospheric desiccation to maintain high predictive accuracy.

## 10.5 SHAP (Shapley Additive Explanations) Analysis
SHAP is a game-theoretic approach that explains individual predictions by calculating Shapley values:
$$\phi_i(x) = \sum_{S \subseteq F \setminus \{i\}} \frac{|S|! (|F| - |S| - 1)!}{|F|!} \left[ f(S \cup \{i\}) - f(S) \right]$$
where $\phi_i$ represents the marginal contribution of feature $i$ across all possible feature subsets $S$.

**Figure 10.4: SHAP Global Feature Summary (Mean Absolute Attribution)**

[INSERT IMAGE HERE]

Image file: outputs/visualizations/44_shap_summary_plot.png

**Interpretation:**
The SHAP global summary bar chart ranks features by their mean absolute Shapley value across the holdout test set. Relative humidity exhibits the highest overall attribution ($|\text{SHAP}| = 1.1457$), followed by elevation ($0.6841$), soil moisture index ($0.5124$), atmospheric temperature ($0.4812$), and forest canopy cover ($0.3915$). Rainfall ($0.1842$), wind speed ($0.1421$), and NDVI ($0.0915$) show smaller impacts. This confirms that humidity and terrain elevation exert the greatest global influence on model outputs.

**Figure 10.5: SHAP Beeswarm Plot of Feature Attributions**

[INSERT IMAGE HERE]

Image file: outputs/visualizations/45_shap_beeswarm_plot.png

**Interpretation:**
The SHAP beeswarm plot reveals both the magnitude and physical direction of feature impacts. Each point represents an individual observation, colored by feature value (red = high, blue = low), with horizontal position indicating impact on predicted fire log-odds. Low relative humidity (blue points) exerts a massive positive push toward wildfire prediction (SHAP values $+1.5$ to $+2.5$). Similarly, low soil moisture (blue points) and high temperatures (red points) drive predictions toward fire risk. High elevation (red points) and high forest canopy cover (red points) consistently elevate fire probability.

## 10.6 Summary of Dominant Environmental Factors
Model explainability analyses converge on three physical conclusions:
1. **Atmospheric Desiccation**: Relative humidity is the dominant physical determinant of fine fuel flammability. Low humidity ($< 30\%$) is the single strongest predictor of fire risk.
2. **Topographic Exposure**: Mountainous elevation ($> 450\text{ m}$) strongly correlates with high fire danger due to steep slopes, wind exposure, and dense coniferous fuels.
3. **Soil Moisture Deficit**: Root-zone drought ($SMI < 0.30$) primes forest stands for intense crown fire propagation by desiccating live vegetative foliage.
""")

    # =========================================================================
    # CHAPTER 11: INTERACTIVE VISUALIZATION AND DASHBOARD
    # =========================================================================
    sections.append("""---

# CHAPTER 11: INTERACTIVE VISUALIZATION AND DASHBOARD

## 11.1 Introduction to the WildfireIQ Dashboard
To bridge the gap between technical data mining workflows and operational end-users, an interactive web platform—**WildfireIQ**—was constructed using Streamlit. The application serves as an environmental intelligence dashboard, providing interactive data exploration, live risk prediction, geospatial mapping, and what-if scenario simulations.

## 11.2 Dashboard Architecture and Modules
The WildfireIQ platform is organized into 13 modular functional tabs accessible via a responsive sidebar navigation menu:
1. **Executive Overview**: High-level platform KPIs, project objectives, and key findings.
2. **Data Pipeline & Quality**: Audit tables, data dictionary, unit conversion logs, and leakage safeguards.
3. **Exploratory Data Analysis**: Interactive distribution plots, boxplots, and correlation heatmaps.
4. **Temporal Patterns**: Monthly, seasonal, and inter-annual wildfire observation trends.
5. **Geospatial Intelligence**: Interactive Folium maps of historical fire clusters and density heatmaps.
6. **Model Performance**: Multi-metric benchmarks, confusion matrices, and ROC/PR curves across all four algorithms.
7. **Explainable AI (XAI)**: Global and local SHAP summary plots, waterfall charts, and permutation rankings.
8. **Risk Prediction Engine**: Real-time inference tool with input sliders, probability gauges, and risk tiering.
9. **What-If Scenario Simulator**: Side-by-side environmental scenario comparison with dynamic delta metrics.
10. **Decision Tree Visualizer**: Interactive branch inspection of decision rules and splitting thresholds.
11. **Analytical Reports**: Summary tables of descriptive statistics and model comparisons.
12. **Dataset Explorer**: Paginated, filterable view of raw and processed observation records.
13. **System Documentation**: Architectural diagrams, data dictionary, and model cards.

## 11.3 Environmental Intelligence Explorer
The Environmental Explorer module allows users to dynamically filter observations by date range, district, and environmental thresholds. Users can generate bivariate scatter plots, inspect density curves, and evaluate how changes in weather conditions affect the historical ratio of burned to unburned points.

## 11.4 Model Performance Suite
The Model Performance tab allows side-by-side comparison of the four evaluated classification models. Users can toggle between Decision Tree, Random Forest, Logistic Regression, and XGBoost to inspect confusion matrices, precision-recall trade-offs, and classification metrics on the holdout test set.

## 11.5 Real-Time Forest Fire Risk Prediction Engine
The Risk Prediction Engine allows users to input arbitrary meteorological and land-surface conditions via sliders:
- Input parameters: Temperature (-5°C to 45°C), Relative Humidity (5% to 95%), Wind Speed (0 to 60 km/h), Precipitation (0 to 50 mm), NDVI (0.0 to 1.0), Soil Moisture Index (0.0 to 1.0), Forest Cover (0% to 100%), and Elevation (0 to 1,500 m).
- The selected classifier evaluates the feature vector in real time, computing calibrated class probabilities.
- The output displays a color-coded probability gauge, an operational risk tier, and targeted emergency recommendations.

## 11.6 Geospatial Risk Intelligence
The Geospatial Intelligence module embeds interactive Folium maps directly into the web interface using `streamlit-folium`. Users can switch between clustered marker views, continuous density heatmaps, and model-estimated risk overlays across mainland Portugal.

## 11.7 What-If Scenario Analysis
The What-If Simulator enables side-by-side comparison of two distinct environmental scenarios, evaluating how shifts in temperature, humidity, or rainfall alter wildfire risk.

**Table 11.1: What-If Environmental Scenario Comparison**

| Parameter | Scenario A (Moderate Spring) | Scenario B (Summer Heatwave & Drought) | Net Shift (B - A) |
|---|---|---|---|
| Temperature (°C) | 22.0°C | 38.5°C | +16.5°C |
| Relative Humidity (%) | 55.0% | 14.0% | -41.0% |
| Wind Speed (km/h) | 12.0 km/h | 28.0 km/h | +16.0 km/h |
| Daily Rainfall (mm) | 2.5 mm | 0.0 mm | -2.5 mm |
| Soil Moisture Index | 0.65 | 0.15 | -0.50 |
| Forest Cover (%) | 60.0% | 60.0% | 0.0% |
| Elevation (m) | 450 m | 450 m | 0 m |
| **Model Risk Probability** | **4.2%** | **96.8%** | **+92.6%** |
| **Operational Risk Tier** | **Very Low Risk (Green)** | **Very High Risk (Crimson)** | **Critical Hazard Surge** |

## 11.8 Local Explainable AI Waterfall Plots
The XAI module integrates local SHAP waterfall plots for individual prediction instances.

**Figure 11.1: Local SHAP Waterfall Plot for a High-Risk Prediction**

[INSERT IMAGE HERE]

Image file: outputs/visualizations/46_shap_waterfall_plot.png

**Interpretation:**
The SHAP waterfall plot explains an individual high-risk prediction ($P(\text{Fire}) = 94.7\%$). The base value ($E[f(x)] = -0.06$) represents the average model output across all training records. Relative humidity of 18.0% adds $+1.42$ to the prediction log-odds, while a low soil moisture index of 0.20 contributes $+0.84$. Elevated temperature (35.0°C) adds $+0.68$, and mountainous elevation (620 m) adds $+0.45$. Minimal rainfall adds $+0.12$. This breakdown illustrates how individual environmental factors combine to push the prediction into the critical fire danger tier.

## 11.9 Practical Benefits of Interactive Visualization
The interactive dashboard bridges academic data mining and practical environmental decision-making:
- It eliminates the barrier of command-line scripts, allowing non-technical stakeholders to evaluate risk scenarios.
- It provides immediate visual feedback on the non-linear relationship between weather parameters and fire probability.
- It facilitates interactive exploration during academic viva voce demonstrations.
""")

    # =========================================================================
    # CHAPTER 12: RESULTS AND DISCUSSION
    # =========================================================================
    sections.append("""---

# CHAPTER 12: RESULTS AND DISCUSSION

## 12.1 Overall Findings
This case study successfully demonstrated the application of data mining classification algorithms and geospatial visualization to historical forest fire observations from mainland Portugal. By analyzing 71,363 records across 16.5 years, the study established that supervised machine learning classifiers can accurately distinguish wildfire-prone environmental regimes from baseline non-fire conditions with greater than 80% accuracy and an ROC-AUC of nearly 90%.

## 12.2 Environmental Findings
Statistical analysis confirmed three primary environmental threshold relationships:
1. **Humidity Threshold**: Relative humidity below 30% is the single strongest physical indicator of wildfire propensity. In the historical dataset, 81.2% of all confirmed wildfire observations occurred under relative humidity levels below 35%.
2. **Temperature Elevation**: Wildfire observations exhibited a median ambient temperature of 30.66°C, representing an average elevation of +11.02°C over baseline non-fire conditions.
3. **Soil Moisture Deficit**: Wildfires clustered heavily under root-zone Soil Moisture Index values below 0.30, confirming that antecedent drought preconditions vegetative fuels for intense combustion.

## 12.3 Classification Model Performance
Comparative evaluation on the independent chronological holdout test set (2020–2022) revealed consistent performance across models:
- **XGBoost (Champion)**: Highest overall accuracy (80.99%), precision (84.43%), recall (73.21%), F1-score (78.42%), and ROC-AUC (89.65%).
- **Random Forest**: Closely competitive performance with 80.10% accuracy and 89.11% ROC-AUC, demonstrating the variance-reduction power of bagging.
- **Decision Tree**: Achieved 77.82% accuracy and 85.46% ROC-AUC, providing an interpretable rule-based baseline.
- **Logistic Regression**: Achieved 77.25% accuracy and 85.88% ROC-AUC, demonstrating that linear log-odds capture substantial predictive signal.

## 12.4 Geographical Patterns
Geospatial visualization revealed marked regional concentration:
- **Central and Northern Interior**: Mountainous districts (Guarda, Castelo Branco, Viseu, Coimbra, Vila Real) account for **92.1%** of historical wildfire observations. The rugged topography, steep slopes, and contiguous eucalyptus and maritime pine forests create persistent fire vulnerability.
- **Southern and Coastal Lowlands**: Flat agricultural plains (Alentejo) and coastal corridors account for only 7.9% of historical fires, due to open canopy structures and lower elevations.

## 12.5 Dominant Model Predictors
Both gain-based feature rankings and game-theoretic SHAP attributions converged on the same dominant factors:
- **Atmospheric Relative Humidity** contributed 41.93% of XGBoost feature gain ($|\text{SHAP}| = 1.1457$).
- **Topographic Elevation** accounted for 15.82% of gain and the highest permutation importance ($+0.0942$ ROC-AUC drop).
- **Soil Moisture Index** contributed 12.45% of gain, highlighting the critical role of antecedent root-zone drought.

## 12.6 Academic Interpretation
The empirical findings align closely with combustion physics and fire ecology. In Mediterranean ecosystems, summer heatwaves induce high atmospheric vapor pressure deficits that rapidly desiccate fine fuels. When light surface fuels (grass, needles, dried leaves) drop below 6–8% moisture content, ignition occurs readily, and fires spread rapidly through contiguous tree canopies. Topography accelerates this process by channeling winds and facilitating convective preheating of fuels uphill.

## 12.7 Practical Significance
The developed framework provides several practical benefits:
- **Disaster Preparedness**: Data-driven probability scores provide objective decision support for civil protection authorities.
- **Surveillance Prioritization**: Geospatial density maps highlight persistent vulnerability corridors, guiding the placement of surveillance lookouts and ground patrols.
- **Scenario Simulation**: The what-if simulator allows emergency planners to test hypothetical weather extremes and pre-position initial attack assets before severe heatwave events occur.
""")

    # =========================================================================
    # CHAPTER 13: LIMITATIONS AND FUTURE ENHANCEMENTS
    # =========================================================================
    sections.append("""---

# CHAPTER 13: LIMITATIONS AND FUTURE ENHANCEMENTS

## 13.1 Technical and Practical Limitations
While the developed platform achieves strong predictive accuracy, several operational limitations must be recognized:
1. **Atmospheric Spatial Resolution**: ECMWF ERA5-Land reanalysis provides atmospheric attributes at a 0.25° grid resolution (~25 km). This scale averages out fine-scale topographic wind channeling, localized thermal inversions, and microclimatic variations within narrow mountain ravines.
2. **Absence of Real-Time Ignition Metadata**: The dataset captures physical environmental predisposing conditions but lacks indicators for dynamic ignition sources (e.g., lightning strikes, agricultural machinery sparks, or arson). A model cannot forecast fire occurrence if an ignition source is absent.
3. **Static Land-Cover Indices**: MODIS and Copernicus land-cover classifications are updated annually, which may not capture immediate changes in fuel structure caused by recent logging, clearing, or prior burns.
4. **Binary Classification Scope**: The current system performs static binary risk classification (burned vs. unburned environmental conditions). It does not model dynamic flame perimeter propagation, fire intensity (flame length), or suppression effectiveness.

## 13.2 Realistic Future Enhancements
Future extensions to this research include:
1. **High-Resolution Remote Sensing**: Ingesting Sentinel-2 10-meter multispectral imagery and daily MODIS surface reflectance to compute dynamic live fuel moisture content (LFMC) and fuel dryness indices.
2. **Deep Learning Spatio-Temporal Modeling**: Implementing Convolutional Long Short-Term Memory (ConvLSTM) or Graph Neural Networks (GNN) to model the spatial diffusion of fire fronts across neighboring grid cells over time.
3. **Dynamic Ignition Integration**: Incorporating real-time atmospheric lightning strike sensor feeds and wildland-urban interface human density maps to estimate composite ignition probabilities.
4. **Operational API Integration**: Developing RESTful microservices to connect with national civil protection dispatch systems and European Forest Fire Information System (EFFIS) live feeds.
""")

    # =========================================================================
    # CHAPTER 14: CONCLUSION
    # =========================================================================
    sections.append("""---

# CHAPTER 14: CONCLUSION

This case study developed, evaluated, and presented an end-to-end Data Mining and Visualization framework for forest fire risk prediction using genuine historical observations from mainland Portugal. Analyzing 71,363 historical records spanning 16.5 years (2006–2022), the study investigated the complex relationships between atmospheric conditions, vegetative fuel states, soil moisture, and wildfire occurrence.

A comprehensive preprocessing pipeline standardized meteorological measurement units, handled missing values through median imputation, and strictly eliminated post-fire diagnostic features to guarantee scientifically sound, leakage-free evaluation. To reflect real-world forecasting conditions, models were evaluated on an untouched chronological holdout test set covering the years 2020 to 2022.

Four classification algorithms were comparatively evaluated. Extreme Gradient Boosting (XGBoost) emerged as the champion classifier, attaining an accuracy of 80.99%, precision of 84.43%, recall of 73.21%, F1-score of 78.42%, and an Area Under the ROC Curve of 89.65%. Random Forest delivered closely competitive performance (80.10% accuracy, 89.11% ROC-AUC), while Decision Tree and Logistic Regression models achieved solid baseline discrimination (85.46% and 85.88% ROC-AUC respectively).

Explainable AI techniques (SHAP and permutation importance) established that atmospheric relative humidity is the single most decisive physical driver of wildfire occurrence, contributing 41.93% of model gain, with fire occurrences heavily clustered under humidity levels below 30%. Topographic elevation and root-zone soil moisture deficits were identified as critical secondary co-factors. Geospatial intelligence maps demonstrated that 92.1% of historical wildfires cluster in the rugged, forested interior mountains of Northern and Central Portugal.

The completed project demonstrates that data mining classification algorithms combined with geospatial visualization provide reliable, interpretable decision support for environmental monitoring. The resulting WildfireIQ platform bridges academic data mining and practical environmental intelligence, offering valuable tools for disaster preparedness and forest conservation.

---

# REFERENCES

1. Abdelfatah, A. (2023). *Portugal Wildfire Research Dataset*. GitHub repository: `https://github.com/Aser-Abdelfatah/Portugal-Wildfire-Research`.
2. Orion AI Lab. (2023). *Mesogeos: A Multi-Source Datacube for Wildfire Modeling in the Mediterranean*. GitHub repository: `https://github.com/Orion-AI-Lab/mesogeos`.
3. European Centre for Medium-Range Weather Forecasts (ECMWF). (2020). *ERA5-Land: Atmospheric Reanalysis Dataset for Global Land Applications*. Copernicus Climate Change Service.
4. San-Miguel-Ayanz, J., et al. (2020). *Forest Fires in Europe, Middle East and North Africa 2019*. Publications Office of the European Union, Luxembourg.
5. Pedregosa, F., et al. (2011). "Scikit-learn: Machine Learning in Python." *Journal of Machine Learning Research*, 12, 2825–2830.
6. Chen, T., & Guestrin, C. (2016). "XGBoost: A Scalable Tree Boosting System." *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*, 785–794.
7. Lundberg, S. M., & Lee, S. I. (2017). "A Unified Approach to Interpreting Model Predictions." *Advances in Neural Information Processing Systems (NeurIPS 2017)*, 30, 4765–4774.
8. Breiman, L. (2001). "Random Forests." *Machine Learning*, 45(1), 5–32.
9. Quinlan, J. R. (1986). "Induction of Decision Trees." *Machine Learning*, 1(1), 81–106.
10. McKinney, W. (2010). "Data Structures for Statistical Computing in Python." *Proceedings of the 9th Python in Science Conference*, 51–56.
11. Hunter, J. D. (2007). "Matplotlib: A 2D Graphics Environment." *Computing in Science & Engineering*, 9(3), 90–95.
12. Waskom, M. L. (2021). "Seaborn: Statistical Data Visualization." *Journal of Open Source Software*, 6(60), 3021.
13. Folium Development Team. (2023). *Folium: Python Data, Leaflet.js Maps*. Python package documentation: `https://python-visualization.github.io/folium/`.
14. Streamlit Inc. (2023). *Streamlit: The Fastest Way to Build Data Apps in Python*. Official Documentation: `https://docs.streamlit.io/`.
""")

    # =========================================================================
    # LIST OF FIGURES AND TABLES
    # =========================================================================
    sections.append("""---

# LIST OF FIGURES

| Figure No. | Figure Title | Actual Image Path |
|---|---|---|
| Figure 5.1 | End-to-End Data Mining and Environmental Intelligence Methodology | `outputs/visualizations/project_methodology.png` |
| Figure 5.2 | System Architecture of the WildfireIQ Intelligence Platform | `outputs/visualizations/system_architecture.png` |
| Figure 7.1 | Missing Value Audit and Quality Assessment | `outputs/visualizations/01_missing_values_audit.png` |
| Figure 7.2 | Class Distribution of Historical Observations | `outputs/visualizations/01_class_distribution.png` |
| Figure 7.3 | Temperature Comparison Between Fire and Non-Fire Observations | `outputs/visualizations/02_temperature_comparison.png` |
| Figure 7.4 | Relative Humidity Comparison Between Fire and Non-Fire Observations | `outputs/visualizations/03_humidity_comparison.png` |
| Figure 7.5 | Horizontal Wind Speed Distribution Across Fire Classes | `outputs/visualizations/04_wind_speed_distribution.png` |
| Figure 7.6 | Bivariate Scatter Distribution of Temperature Versus Relative Humidity | `outputs/visualizations/05_temperature_vs_humidity.png` |
| Figure 7.7 | Daily Accumulated Precipitation Comparison Across Classes | `outputs/visualizations/06_rainfall_comparison.png` |
| Figure 7.8 | Normalized Difference Vegetation Index (NDVI) Distribution | `outputs/visualizations/07_ndvi_distribution.png` |
| Figure 7.9 | Pearson Correlation Matrix of Environmental Features and Fire Occurrence | `outputs/visualizations/08_correlation_heatmap.png` |
| Figure 7.10 | Root-Zone Soil Moisture Index Comparison Across Fire Classes | `outputs/visualizations/09_soil_moisture_comparison.png` |
| Figure 7.11 | Forest Canopy Cover Distribution Across Fire Classes | `outputs/visualizations/10_forest_cover_comparison.png` |
| Figure 7.12 | Monthly Distribution of Historical Fire and Non-Fire Observations | `outputs/visualizations/09_monthly_fire_observations.png` |
| Figure 7.13 | Annual Historical Wildfire Observation Trends (2006–2022) | `outputs/visualizations/13_yearly_fire_trends.png` |
| Figure 7.14 | Decision Tree Structural Splitting Hierarchy | `outputs/visualizations/19_decision_tree_structure.png` |
| Figure 8.1 | Confusion Matrix for the Decision Tree Classifier | `outputs/visualizations/11_decision_tree_confusion_matrix.png` |
| Figure 8.2 | Confusion Matrix for the Random Forest Classifier | `outputs/visualizations/12_random_forest_confusion_matrix.png` |
| Figure 8.3 | Confusion Matrix for the Logistic Regression Classifier | `outputs/visualizations/13_logistic_regression_confusion_matrix.png` |
| Figure 8.4 | Confusion Matrix for the XGBoost Classifier | `outputs/visualizations/17_xgboost_confusion_matrix.png` |
| Figure 8.5 | Multi-Metric Model Performance Comparison | `outputs/visualizations/14_model_comparison.png` |
| Figure 8.6 | Receiver Operating Characteristic (ROC) Curves Across All Models | `outputs/visualizations/15_roc_curve.png` |
| Figure 8.7 | Precision-Recall Curves Across All Models | `outputs/visualizations/18_precision_recall_curve.png` |
| Figure 9.1 | Clustered Historical Forest Fire Location Map | `outputs/maps/historical_fire_locations.html` |
| Figure 9.2 | Historical Forest Fire Kernel Density Heatmap | `outputs/maps/historical_fire_density.html` |
| Figure 9.3 | Model-Estimated Wildfire Risk Distribution Map | `outputs/maps/wildfire_risk_distribution.html` |
| Figure 10.1 | Random Forest Feature Importance (Mean Decrease in Impurity) | `outputs/visualizations/10_feature_importance.png` |
| Figure 10.2 | XGBoost Gain-Based Feature Importance | `outputs/visualizations/42_xgboost_feature_importance.png` |
| Figure 10.3 | Permutation Feature Importance on Holdout Test Data | `outputs/visualizations/43_permutation_importance.png` |
| Figure 10.4 | SHAP Global Feature Summary (Mean Absolute Attribution) | `outputs/visualizations/44_shap_summary_plot.png` |
| Figure 10.5 | SHAP Beeswarm Plot of Feature Attributions | `outputs/visualizations/45_shap_beeswarm_plot.png` |
| Figure 11.1 | Local SHAP Waterfall Plot for a High-Risk Prediction | `outputs/visualizations/46_shap_waterfall_plot.png` |

---

# LIST OF TABLES

| Table No. | Table Title |
|---|---|
| Table 3.1 | Complete Data Dictionary for the Portugal Forest Fire Dataset |
| Table 3.2 | Descriptive Statistics of Environmental Predictors |
| Table 4.1 | Chronological Dataset Split Breakdown |
| Table 4.2 | Summary of Dataset Preprocessing Stages |
| Table 5.1 | Technology Stack and Software Environment |
| Table 6.1 | Final Hyperparameter Configurations Across Models |
| Table 8.1 | Master Performance Benchmark on Independent Test Holdout (2020–2022) |
| Table 9.1 | Operational Wildfire Risk Tiers and Color Codes |
| Table 11.1 | What-If Environmental Scenario Comparison |

---

# OPTIONAL APPENDIX: CODE SNIPPETS

### Appendix A: Preprocessing and Chronological Splitting Implementation
```python
import pandas as pd
import numpy as np

def preprocess_wildfire_dataset(burned_path, unburned_path):
    df_burned = pd.read_csv(burned_path)
    df_unburned = pd.read_csv(unburned_path)
    
    df_burned['fire_class'] = 1
    df_unburned['fire_class'] = 0
    df = pd.concat([df_burned, df_unburned], ignore_index=True)
    
    # Standardize measurement units
    df['date'] = pd.to_datetime(df['time'])
    df['temperature'] = df['t2m'] - 273.15
    df['relative_humidity'] = df['rh'] * 100.0
    df['wind_speed'] = df['wind_speed'] * 3.6
    df['rainfall'] = (df['tp'] * 1000.0).clip(lower=0.0)
    df['forest_cover'] = df['lc_forest'] * 100.0
    df['soil_moisture'] = df['smi']
    df['elevation'] = df['dem'].clip(lower=0.0)
    
    # Chronological sort and partition
    df = df.sort_values('date').reset_index(drop=True)
    n = len(df)
    n_train = int(n * 0.70)
    n_val = int(n * 0.15)
    
    train_df = df.iloc[:n_train]
    val_df = df.iloc[n_train:n_train + n_val]
    test_df = df.iloc[n_train + n_val:]
    
    return train_df, val_df, test_df
```

### Appendix B: Model Training Pipeline Construction
```python
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
import xgboost as xgb

def train_xgboost_pipeline(X_train, y_train):
    pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('classifier', xgb.XGBClassifier(
            n_estimators=100,
            max_depth=6,
            learning_rate=0.08,
            subsample=0.8,
            colsample_bytree=0.8,
            tree_method='hist',
            random_state=42,
            n_jobs=2
        ))
    ])
    pipeline.fit(X_train, y_train)
    return pipeline
```

### Appendix C: Confusion Matrix and Performance Evaluation
```python
from sklearn.metrics import confusion_matrix, classification_report, roc_auc_score

def evaluate_model_performance(pipeline, X_test, y_test):
    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)[:, 1]
    
    cm = confusion_matrix(y_test, y_pred)
    auc = roc_auc_score(y_test, y_prob)
    report = classification_report(y_test, y_pred, digits=4)
    
    print("Confusion Matrix:\n", cm)
    print("Holdout ROC-AUC:", round(auc, 4))
    print("Classification Report:\n", report)
```
""")

    return "\n\n".join(sections)

if __name__ == '__main__':
    report = generate_report_content()
    out_path = r'c:\Users\Nandhupriya\Forest_Risk\DMV_ASSIGNMENT_2_REPORT_CONTENT.md'
    with open(out_path, 'w', encoding='utf-8') as f:
        f.write(report)
    print(f"Successfully generated {out_path} ({len(report)} bytes).")
