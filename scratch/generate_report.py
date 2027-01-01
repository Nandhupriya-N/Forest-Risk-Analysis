import os

def build_report():
    parts = []

    # =========================================================================
    # HEADER
    # =========================================================================
    parts.append("""# DATA MINING AND VISUALIZATION ASSIGNMENT – 2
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

    return "".join(parts)

if __name__ == '__main__':
    content = build_report()
    print(f"Generated {len(content)} characters of initial report content.")
