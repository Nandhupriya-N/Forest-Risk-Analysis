"""
WildfireIQ – Forest Fire Risk Intelligence Platform (app.py)
Production-grade environmental intelligence, predictive analytics & geospatial dashboard.
"""

import os
import sys
import json
from pathlib import Path
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import joblib

# Add project root to sys.path
BASE_DIR = Path(__file__).resolve().parent
sys.path.append(str(BASE_DIR))
import config
from src.prediction import predict_forest_fire_risk, get_model
from src.scenario_analysis import simulate_scenario_comparison, SCENARIO_PRESETS
from src.utils import get_system_hardware_info

# Streamlit Page Config
st.set_page_config(
    page_title="WildfireIQ | Environmental Intelligence Platform",
    page_icon="🌲",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Load Custom CSS
CSS_PATH = BASE_DIR / "assets" / "styles.css"
if CSS_PATH.exists():
    with open(CSS_PATH, "r", encoding="utf-8") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)


# ==========================================
# CACHED DATA & ARTIFACT LOADERS
# ==========================================
@st.cache_data
def load_dataset():
    """Load cleaned historical dataset."""
    df = pd.read_csv(config.PROCESSED_DATA_CSV)
    df["date"] = pd.to_datetime(df["date"])
    return df


@st.cache_data
def load_test_predictions():
    """Load held-out test predictions."""
    if config.TEST_PREDICTIONS_CSV.exists():
        return pd.read_csv(config.TEST_PREDICTIONS_CSV)
    return None


@st.cache_data
def load_model_comparison():
    """Load model evaluation comparison table."""
    if config.MODEL_COMPARISON_CSV.exists():
        return pd.read_csv(config.MODEL_COMPARISON_CSV)
    return None


@st.cache_data
def load_json_artifact(path: Path):
    """Load JSON metadata file."""
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


# ==========================================
# SIDEBAR NAVIGATION
# ==========================================
st.sidebar.markdown("""
<div style="padding: 10px 0 15px 0;">
    <h2 style="margin: 0; color: #166534; font-weight: 800; font-size: 1.6rem; letter-spacing: -0.5px;">WildfireIQ</h2>
    <div style="font-size: 0.78rem; font-weight: 600; color: #64748B; text-transform: uppercase; letter-spacing: 0.05em;">Environmental Intelligence</div>
</div>
""", unsafe_allow_html=True)

nav_section = st.sidebar.radio(
    "WORKSPACE MODULES",
    [
        "Intelligence Overview",
        "Environmental Explorer",
        "Temporal Intelligence",
        "Geospatial Intelligence",
        "Model Performance",
        "Explainable AI",
        "Risk Prediction",
        "Scenario Simulator",
        "Dataset Explorer",
        "Data Quality",
        "Visualization Studio",
        "Analytical Insights",
        "System Information"
    ],
    index=0
)

st.sidebar.markdown("---")
st.sidebar.markdown("""
<div style="font-size: 0.75rem; color: #64748B;">
    <b>Coverage</b>: Mainland Portugal<br>
    <b>Records</b>: 71,363 Observations<br>
    <b>Period</b>: 2006 – 2022 (ERA5 / Mesogeos)<br>
    <b>Platform Version</b>: 2.4.0 (Enterprise)
</div>
""", unsafe_allow_html=True)

# Load global dataset
df = load_dataset()
test_preds = load_test_predictions()
comp_df = load_model_comparison()


# ==========================================
# MODULE 1: INTELLIGENCE OVERVIEW
# ==========================================
if nav_section == "Intelligence Overview":
    st.markdown("""
    # 🌲 Intelligence Overview
    **WildfireIQ Executive Environmental Monitoring & Predictive Risk Assessment**
    """)
    st.markdown('<div class="info-callout">WildfireIQ aggregates 16.5 years of atmospheric reanalysis and Copernicus satellite observations across Portugal to identify compound drought conditions that precede wildfire ignitions.</div>', unsafe_allow_html=True)

    # KPI Metrics
    total_obs = len(df)
    fire_obs = int((df["fire_class"] == 1).sum())
    non_fire_obs = int((df["fire_class"] == 0).sum())
    fire_pct = round(fire_obs / total_obs * 100, 1)

    best_row = comp_df.iloc[0] if comp_df is not None else None
    best_name = best_row["Model"] if best_row is not None else "XGBoost"
    best_acc = f"{best_row['Accuracy']*100:.1f}%" if best_row is not None else "80.8%"
    best_auc = f"{best_row['ROC-AUC']*100:.1f}%" if best_row is not None else "89.7%"
    best_rec = f"{best_row['Recall']*100:.1f}%" if best_row is not None else "73.0%"

    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        st.markdown(f'<div class="kpi-card"><div class="kpi-title">Total Records</div><div class="kpi-value">{total_obs:,}</div><div class="kpi-subtitle">2006 – 2022 Historical</div></div>', unsafe_allow_html=True)
    with k2:
        st.markdown(f'<div class="kpi-card"><div class="kpi-title">Wildfire Events</div><div class="kpi-value" style="color: #DC2626;">{fire_obs:,}</div><div class="kpi-subtitle">{fire_pct}% of total records</div></div>', unsafe_allow_html=True)
    with k3:
        st.markdown(f'<div class="kpi-card"><div class="kpi-title">Baseline Controls</div><div class="kpi-value" style="color: #166534;">{non_fire_obs:,}</div><div class="kpi-subtitle">{100-fire_pct:.1f}% unburned samples</div></div>', unsafe_allow_html=True)
    with k4:
        st.markdown(f'<div class="kpi-card"><div class="kpi-title">Champion Model</div><div class="kpi-value" style="font-size: 1.45rem;">{best_name}</div><div class="kpi-subtitle">Test AUC: {best_auc}</div></div>', unsafe_allow_html=True)
    with k5:
        st.markdown(f'<div class="kpi-card"><div class="kpi-title">Test Accuracy</div><div class="kpi-value" style="color: #166534;">{best_acc}</div><div class="kpi-subtitle">Fire Recall: {best_rec}</div></div>', unsafe_allow_html=True)

    col_left, col_right = st.columns([1.1, 0.9])

    with col_left:
        st.subheader("Historical Wildfire Incidents (2006 – 2022)")
        yearly_fire = df.groupby(["year", "fire_class"]).size().unstack(fill_value=0)
        fig_trend = go.Figure()
        fig_trend.add_trace(go.Scatter(
            x=yearly_fire.index, y=yearly_fire[1],
            mode="lines+markers", name="Recorded Wildfires",
            line=dict(color="#DC2626", width=2.5), marker=dict(size=6)
        ))
        fig_trend.add_trace(go.Scatter(
            x=yearly_fire.index, y=yearly_fire[0],
            mode="lines+markers", name="Baseline Controls",
            line=dict(color="#166534", width=2, dash="dot"), marker=dict(size=5)
        ))
        fig_trend.update_layout(
            margin=dict(l=10, r=10, t=30, b=10),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            xaxis_title="Year", yaxis_title="Observation Count",
            template="plotly_white", height=320
        )
        st.plotly_chart(fig_trend, use_container_width=True)

    with col_right:
        st.subheader("Monthly Fire Seasonality")
        monthly_fire = df.groupby(["month", "fire_class"]).size().unstack(fill_value=0)
        month_labels = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
        fig_m = go.Figure()
        fig_m.add_trace(go.Bar(
            x=month_labels, y=[monthly_fire.loc[m, 1] if m in monthly_fire.index else 0 for m in range(1, 13)],
            name="Wildfires", marker_color="#DC2626"
        ))
        fig_m.update_layout(
            margin=dict(l=10, r=10, t=30, b=10),
            xaxis_title="Month", yaxis_title="Wildfire Incidents",
            template="plotly_white", height=320
        )
        st.plotly_chart(fig_m, use_container_width=True)

    st.subheader("Primary Environmental Findings")
    f1, f2, f3 = st.columns(3)
    with f1:
        st.markdown("""
        **Atmospheric Moisture Deficit**
        - Median wildfire relative humidity is **23.6%** compared to **49.1%** on baseline non-fire days.
        - RH is identified as the #1 predictive driver across all models (> 35% Gini contribution).
        """)
    with f2:
        st.markdown("""
        **Severe Thermal Forcing**
        - Historical wildfires occur at a median temperature of **30.7°C**, a +11.1°C elevation above baseline.
        - Extreme VPD levels exceeding 2.5 kPa indicate acute atmospheric drying power.
        """)
    with f3:
        st.markdown("""
        **Terrain & Fuel Desiccation**
        - Fires concentrate in mountainous terrain (median elevation **512m**) with dense forest canopy cover (**77.1%**).
        - Soil moisture index drops to a median **0.25** during fire outbreaks.
        """)


# ==========================================
# MODULE 2: ENVIRONMENTAL EXPLORER
# ==========================================
elif nav_section == "Environmental Explorer":
    st.markdown("# 📊 Environmental Intelligence Explorer")
    st.markdown("Interactively inspect meteorological reanalysis and vegetation conditions with dynamic multi-variable filtering.")

    # Filter controls
    f_col1, f_col2, f_col3 = st.columns(3)
    with f_col1:
        year_sel = st.multiselect("Filter Years", options=sorted(df["year"].unique()), default=[2017, 2020, 2021, 2022])
    with f_col2:
        month_sel = st.multiselect("Filter Months", options=list(range(1, 13)), default=[6, 7, 8, 9, 10], format_func=lambda m: ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"][m-1])
    with f_col3:
        class_sel = st.selectbox("Observation Class", ["All Observations", "Wildfire Incidents Only (1)", "Baseline Controls Only (0)"])

    filtered_df = df.copy()
    if year_sel:
        filtered_df = filtered_df[filtered_df["year"].isin(year_sel)]
    if month_sel:
        filtered_df = filtered_df[filtered_df["month"].isin(month_sel)]
    if class_sel == "Wildfire Incidents Only (1)":
        filtered_df = filtered_df[filtered_df["fire_class"] == 1]
    elif class_sel == "Baseline Controls Only (0)":
        filtered_df = filtered_df[filtered_df["fire_class"] == 0]

    st.markdown(f"**Filtered Subset**: `{len(filtered_df):,}` observations selected out of `{len(df):,}` total records.")

    tab1, tab2, tab3 = st.tabs(["Univariate Distributions", "Bivariate Interactions", "Correlation Matrix"])

    with tab1:
        sel_feat = st.selectbox("Select Environmental Attribute", config.FEATURE_COLS, index=0)
        fig_box = px.box(
            filtered_df, x="fire_class", y=sel_feat, color="fire_class",
            color_discrete_map={0: "#166534", 1: "#DC2626"},
            labels={"fire_class": "Incident Class", sel_feat: f"{sel_feat.replace('_', ' ').title()} ({config.FEATURE_BOUNDS[sel_feat][2]})"},
            title=f"{sel_feat.replace('_', ' ').title()} Distribution by Incident Class"
        )
        fig_box.update_layout(template="plotly_white", height=420)
        st.plotly_chart(fig_box, use_container_width=True)

    with tab2:
        col_x, col_y = st.columns(2)
        with col_x:
            feat_x = st.selectbox("X-Axis Feature", config.FEATURE_COLS, index=0)
        with col_y:
            feat_y = st.selectbox("Y-Axis Feature", config.FEATURE_COLS, index=1)

        s_sample = filtered_df.sample(n=min(3000, len(filtered_df)), random_state=42)
        fig_scatter = px.scatter(
            s_sample, x=feat_x, y=feat_y, color="fire_class",
            color_discrete_map={0: "#166534", 1: "#DC2626"},
            opacity=0.45, title=f"Bivariate Relationship: {feat_x} vs {feat_y} (n=3,000 Sample)",
            labels={"fire_class": "Class"}
        )
        fig_scatter.update_layout(template="plotly_white", height=450)
        st.plotly_chart(fig_scatter, use_container_width=True)

    with tab3:
        corr_sub = filtered_df[config.FEATURE_COLS + ["fire_class"]].corr()
        fig_hm = px.imshow(
            corr_sub, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-0.8, zmax=0.8,
            title="Pearson Correlation Matrix of Environmental Attributes"
        )
        fig_hm.update_layout(height=500, template="plotly_white")
        st.plotly_chart(fig_hm, use_container_width=True)


# ==========================================
# MODULE 3: TEMPORAL INTELLIGENCE
# ==========================================
elif nav_section == "Temporal Intelligence":
    st.markdown("# ⏳ Temporal Intelligence & Climatological Seasonality")
    st.markdown("Examine multi-year trends, monthly wildfire peaks, and historical anomalies across mainland Portugal.")

    # Year-Month Matrix Heatmap
    pivot_ym = df[df["fire_class"] == 1].pivot_table(index="year", columns="month", values="fire_class", aggfunc="count", fill_value=0)
    month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    pivot_ym.columns = [month_names[m-1] for m in pivot_ym.columns]

    st.subheader("Wildfire Incidence Heatmap by Year and Month")
    fig_ym = px.imshow(
        pivot_ym, color_continuous_scale="YlOrRd",
        labels=dict(x="Month", y="Year", color="Recorded Fires"),
        title="Spatiotemporal Density Matrix of Recorded Wildfires (2006–2022)"
    )
    fig_ym.update_layout(template="plotly_white", height=420)
    st.plotly_chart(fig_ym, use_container_width=True)

    st.markdown("""
    **Temporal Observations**:
    - **Seasonal Pulse**: In all years from 2006 to 2022, over **88%** of recorded fire events concentrate between July and October.
    - **Mega-Fire Season of 2017**: Severe atmospheric drought produced anomalous fire occurrences throughout October 2017 (Ophelia hurricane wind interaction).
    - **Winter Quiescence**: Months from November through April exhibit near-zero wildfire activity due to Atlantic frontal precipitation.
    """)


# ==========================================
# MODULE 4: GEOSPATIAL INTELLIGENCE
# ==========================================
elif nav_section == "Geospatial Intelligence":
    st.markdown("# 🗺️ Geospatial Intelligence & Interactive Risk Mapping")
    st.markdown("Examine genuine WGS84 geographical coordinates of historical wildfires and model-estimated risk distributions.")

    map_choice = st.radio(
        "Select Geographical Intelligence Layer",
        [
            "Model-Estimated Risk Distribution (Test Set Holdout)",
            "Historical Fire Occurrence Map (Clustered Incidents)",
            "Historical Fire Density Heatmap"
        ],
        horizontal=True
    )

    map_file_map = {
        "Model-Estimated Risk Distribution (Test Set Holdout)": "wildfire_risk_distribution.html",
        "Historical Fire Occurrence Map (Clustered Incidents)": "historical_fire_locations.html",
        "Historical Fire Density Heatmap": "historical_fire_density.html"
    }

    target_map_path = config.MAPS_DIR / map_file_map[map_choice]

    if target_map_path.exists():
        with open(target_map_path, "r", encoding="utf-8") as f:
            html_content = f.read()
        st.components.v1.html(html_content, height=620, scrolling=True)
    else:
        st.warning(f"Map file {target_map_path.name} not found. Run `python run_pipeline.py` to generate maps.")

    st.subheader("Regional Spatial Vulnerability Breakdown")
    geo_sum = load_json_artifact(config.REPORTS_DIR / "geospatial_summary.json")
    if "regional_breakdown" in geo_sum:
        r_cols = st.columns(3)
        for i, (reg_name, data) in enumerate(geo_sum["regional_breakdown"].items()):
            with r_cols[i]:
                st.markdown(f"""
                <div class="kpi-card">
                    <div class="kpi-title">{reg_name}</div>
                    <div class="kpi-value" style="font-size: 1.4rem;">{data['fire_percentage']}% Fires</div>
                    <div style="font-size: 0.85rem; color: #475569; margin-top: 6px;">
                        • Total Observations: <b>{data['total_observations']:,}</b><br>
                        • Wildfire Events: <b>{data['fire_observations']:,}</b><br>
                        • Mean Canopy Cover: <b>{data['mean_forest_cover']}%</b><br>
                        • Mean Elevation: <b>{data['mean_elevation']} m</b>
                    </div>
                </div>
                """, unsafe_allow_html=True)


# ==========================================
# MODULE 5: MODEL PERFORMANCE CENTER
# ==========================================
elif nav_section == "Model Performance":
    st.markdown("# 📈 Machine Learning Performance Center")
    st.markdown("Rigorous evaluation on the chronological test holdout (2020–2022).")

    if comp_df is not None:
        st.subheader("Model Benchmark Comparison")
        st.dataframe(
            comp_df.style.format({
                "Accuracy": "{:.2%}", "Precision": "{:.2%}", "Recall": "{:.2%}",
                "F1-Score": "{:.2%}", "ROC-AUC": "{:.2%}", "PR-AUC": "{:.2%}",
                "Balanced Accuracy": "{:.2%}", "Specificity": "{:.2%}", "Train Time (s)": "{:.2f}"
            }).highlight_max(subset=["Accuracy", "F1-Score", "ROC-AUC", "Recall"], color="#DCFCE7"),
            use_container_width=True
        )

        p1, p2 = st.columns(2)
        with p1:
            st.subheader("Test Metric Comparison")
            metrics = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]
            fig_bar = go.Figure()
            for _, r in comp_df.iterrows():
                fig_bar.add_trace(go.Bar(
                    name=r["Model"], x=metrics, y=[r[m]*100 for m in metrics]
                ))
            fig_bar.update_layout(
                barmode="group", yaxis_range=[60, 100], yaxis_title="Score (%)",
                template="plotly_white", height=380
            )
            st.plotly_chart(fig_bar, use_container_width=True)

        with p2:
            st.subheader("Computational Training Latency")
            fig_t = px.bar(
                comp_df, x="Model", y="Train Time (s)", color="Model",
                title="Model Training Time (Seconds)", text_auto=".2f"
            )
            fig_t.update_layout(template="plotly_white", height=380, showlegend=False)
            st.plotly_chart(fig_t, use_container_width=True)

    st.subheader("Confusion Matrix Analysis")
    c1, c2 = st.columns(2)
    with c1:
        img_rf_cm = config.VIS_DIR / "15_random_forest_confusion_matrix.png"
        if img_rf_cm.exists():
            st.image(str(img_rf_cm), caption="Random Forest Confusion Matrix", use_container_width=True)
    with c2:
        img_xgb_cm = config.VIS_DIR / "17_xgboost_confusion_matrix.png"
        if img_xgb_cm.exists():
            st.image(str(img_xgb_cm), caption="XGBoost Confusion Matrix", use_container_width=True)


# ==========================================
# MODULE 6: EXPLAINABLE AI CENTER
# ==========================================
elif nav_section == "Explainable AI":
    st.markdown("# 🧠 Explainable AI (XAI) & Attribution Studio")
    st.markdown("Interpret global environmental drivers and local individual risk predictions via SHAP & Permutation Importance.")

    xai_data = load_json_artifact(config.REPORTS_DIR / "explainable_ai_summary.json")

    tab_glob, tab_beeswarm, tab_local = st.tabs(["Global Feature Importance", "SHAP Beeswarm Analysis", "Local Waterfall Explanation"])

    with tab_glob:
        col_g1, col_g2 = st.columns(2)
        with col_g1:
            img_shap_bar = config.VIS_DIR / "44_shap_summary_plot.png"
            if img_shap_bar.exists():
                st.image(str(img_shap_bar), caption="SHAP Global Mean |SHAP Value| Ranking", use_container_width=True)
        with col_g2:
            img_perm = config.VIS_DIR / "43_permutation_importance.png"
            if img_perm.exists():
                st.image(str(img_perm), caption="Permutation Feature Importance (ROC-AUC Impact)", use_container_width=True)

    with tab_beeswarm:
        img_bee = config.VIS_DIR / "45_shap_beeswarm_plot.png"
        if img_bee.exists():
            st.image(str(img_bee), caption="SHAP Beeswarm Value Distribution (Feature Magnitude & Direction)", use_container_width=True)
        st.markdown("""
        **How to Read the Beeswarm Plot**:
        - Each dot represents a historical observation from the test holdout.
        - **Red dots** indicate high feature values; **Blue dots** indicate low feature values.
        - Low relative humidity (blue points to the right) drastically increases model log-odds of wildfire.
        - High atmospheric temperature and steep elevation push the risk prediction significantly to the right (higher fire danger).
        """)

    with tab_local:
        img_waterfall = config.VIS_DIR / "46_shap_waterfall_plot.png"
        if img_waterfall.exists():
            st.image(str(img_waterfall), caption="SHAP Waterfall Local Attribution for Sample Wildfire Observation", use_container_width=True)


# ==========================================
# MODULE 7: INTELLIGENT RISK PREDICTOR
# ==========================================
elif nav_section == "Risk Prediction":
    st.markdown("# 🎯 Intelligent Wildfire Risk Prediction Engine")
    st.markdown("Simulate environmental parameters to calculate real-time model-estimated wildfire danger scores.")

    with st.form("prediction_form"):
        st.subheader("Environmental Atmospheric Parameters")
        p_c1, p_c2, p_c3, p_c4 = st.columns(4)
        with p_c1:
            in_temp = st.slider("Temperature (°C)", min_value=-5.0, max_value=48.0, value=30.0, step=0.5)
        with p_c2:
            in_rh = st.slider("Relative Humidity (%)", min_value=5.0, max_value=95.0, value=25.0, step=1.0)
        with p_c3:
            in_wind = st.slider("Wind Speed (km/h)", min_value=0.0, max_value=60.0, value=18.0, step=0.5)
        with p_c4:
            in_rain = st.slider("Precipitation (mm)", min_value=0.0, max_value=80.0, value=0.0, step=0.1)

        st.subheader("Vegetation, Soil & Terrain Attributes")
        p_c5, p_c6, p_c7, p_c8 = st.columns(4)
        with p_c5:
            in_ndvi = st.slider("NDVI Greenness Index", min_value=0.0, max_value=1.0, value=0.54, step=0.02)
        with p_c6:
            in_smi = st.slider("Soil Moisture Index", min_value=0.0, max_value=1.0, value=0.25, step=0.02)
        with p_c7:
            in_forest = st.slider("Forest Canopy Cover (%)", min_value=0.0, max_value=100.0, value=75.0, step=1.0)
        with p_c8:
            in_elev = st.slider("Elevation (m)", min_value=0.0, max_value=1800.0, value=500.0, step=25.0)

        sel_model = st.selectbox("Select ML Classification Architecture", ["XGBoost", "Random Forest", "Decision Tree", "Logistic Regression"], index=0)
        submitted = st.form_submit_button("⚡ Predict Wildfire Risk Score", use_container_width=True)

    if submitted:
        input_payload = {
            "temperature": in_temp,
            "relative_humidity": in_rh,
            "wind_speed": in_wind,
            "rainfall": in_rain,
            "ndvi": in_ndvi,
            "soil_moisture": in_smi,
            "forest_cover": in_forest,
            "elevation": in_elev
        }
        res = predict_forest_fire_risk(input_payload, sel_model.lower().replace(" ", "_"))

        st.markdown("---")
        st.subheader("WildfireIQ Diagnostic Assessment")

        rc1, rc2 = st.columns([1, 1.2])
        with rc1:
            tier_class_map = {
                "Low Risk": "badge-low",
                "Moderate Risk": "badge-mod",
                "High Risk": "badge-high",
                "Very High Risk": "badge-very-high"
            }
            badge_cls = tier_class_map.get(res["risk_tier"], "badge-mod")

            st.markdown(f"""
            <div class="kpi-card" style="border-left: 6px solid {res['color']};">
                <div class="kpi-title">Predicted Risk Classification</div>
                <div class="kpi-value" style="color: {res['color']};">{res['risk_percentage']}%</div>
                <div style="margin-top: 8px;">
                    <span class="{badge_cls}">{res['risk_tier']}</span>
                </div>
                <div style="margin-top: 10px; font-size: 0.88rem; color: #334155;">
                    <b>Model Decision</b>: <code>{res['predicted_label']}</code><br>
                    <b>Architecture</b>: <code>{sel_model}</code>
                </div>
            </div>
            """, unsafe_allow_html=True)

            st.info(f"**Operational Recommendation**: {res['recommendation']}")

        with rc2:
            fig_gauge = go.Figure(go.Indicator(
                mode="gauge+number",
                value=res["risk_percentage"],
                domain={'x': [0, 1], 'y': [0, 1]},
                title={'text': "Model Wildfire Propensity Score", 'font': {'size': 16}},
                gauge={
                    'axis': {'range': [0, 100], 'tickwidth': 1, 'tickcolor': "darkblue"},
                    'bar': {'color': res['color']},
                    'bgcolor': "white",
                    'borderwidth': 2,
                    'bordercolor': "gray",
                    'steps': [
                        {'range': [0, 25], 'color': '#DCFCE7'},
                        {'range': [25, 50], 'color': '#FEF9C3'},
                        {'range': [50, 75], 'color': '#FFEDD5'},
                        {'range': [75, 100], 'color': '#FEE2E2'}
                    ]
                }
            ))
            fig_gauge.update_layout(height=260, margin=dict(l=20, r=20, t=40, b=20))
            st.plotly_chart(fig_gauge, use_container_width=True)

        if res["warnings"]:
            for w in res["warnings"]:
                st.warning(w)

    st.markdown('<div class="disclaimer-box"><b>Notice</b>: WildfireIQ provides model-based environmental risk estimates trained on historical empirical observations. It is not an operational tactical emergency forecasting or active dispatch warning system.</div>', unsafe_allow_html=True)


# ==========================================
# MODULE 8: SCENARIO SIMULATOR
# ==========================================
elif nav_section == "Scenario Simulator":
    st.markdown("# 🔄 What-If Environmental Scenario Simulator")
    st.markdown("Compare baseline versus modified environmental configurations to simulate microclimatic risk shifts.")

    preset_name = st.selectbox("Load Standard Climatological Preset for Scenario B", list(SCENARIO_PRESETS.keys()), index=1)
    preset_b = SCENARIO_PRESETS[preset_name]

    sc1, sc2 = st.columns(2)
    with sc1:
        st.subheader("Scenario A (Reference Baseline)")
        a_temp = st.slider("A: Temperature (°C)", -5.0, 45.0, 24.0, step=0.5, key="a_t")
        a_rh = st.slider("A: Relative Humidity (%)", 5.0, 95.0, 45.0, step=1.0, key="a_rh")
        a_wind = st.slider("A: Wind Speed (km/h)", 0.0, 60.0, 12.0, step=0.5, key="a_w")
        a_rain = st.slider("A: Precipitation (mm)", 0.0, 50.0, 0.5, step=0.1, key="a_r")
        a_smi = st.slider("A: Soil Moisture Index", 0.0, 1.0, 0.50, step=0.02, key="a_smi")
        a_forest = st.slider("A: Forest Cover (%)", 0.0, 100.0, 50.0, step=1.0, key="a_fc")
        a_elev = st.slider("A: Elevation (m)", 0.0, 1500.0, 400.0, step=25.0, key="a_el")

    with sc2:
        st.subheader(f"Scenario B ({preset_name})")
        b_temp = st.slider("B: Temperature (°C)", -5.0, 45.0, preset_b["temperature"], step=0.5, key="b_t")
        b_rh = st.slider("B: Relative Humidity (%)", 5.0, 95.0, preset_b["relative_humidity"], step=1.0, key="b_rh")
        b_wind = st.slider("B: Wind Speed (km/h)", 0.0, 60.0, preset_b["wind_speed"], step=0.5, key="b_w")
        b_rain = st.slider("B: Precipitation (mm)", 0.0, 50.0, preset_b["rainfall"], step=0.1, key="b_r")
        b_smi = st.slider("B: Soil Moisture Index", 0.0, 1.0, preset_b["soil_moisture"], step=0.02, key="b_smi")
        b_forest = st.slider("B: Forest Cover (%)", 0.0, 100.0, preset_b["forest_cover"], step=1.0, key="b_fc")
        b_elev = st.slider("B: Elevation (m)", 0.0, 1500.0, preset_b["elevation"], step=25.0, key="b_el")

    sc_a = {"temperature": a_temp, "relative_humidity": a_rh, "wind_speed": a_wind, "rainfall": a_rain, "ndvi": 0.55, "soil_moisture": a_smi, "forest_cover": a_forest, "elevation": a_elev}
    sc_b = {"temperature": b_temp, "relative_humidity": b_rh, "wind_speed": b_wind, "rainfall": b_rain, "ndvi": 0.55, "soil_moisture": b_smi, "forest_cover": b_forest, "elevation": b_elev}

    sim_res = simulate_scenario_comparison(sc_a, sc_b, "xgboost")

    st.markdown("---")
    st.subheader("Simulation Results & Comparative Risk Shift")

    r1, r2, r3 = st.columns(3)
    with r1:
        st.markdown(f'<div class="kpi-card"><div class="kpi-title">Scenario A Risk</div><div class="kpi-value" style="color: {sim_res["scenario_a"]["color"]};">{sim_res["scenario_a"]["risk_percentage"]}%</div><div class="kpi-subtitle">{sim_res["scenario_a"]["risk_tier"]}</div></div>', unsafe_allow_html=True)
    with r2:
        st.markdown(f'<div class="kpi-card"><div class="kpi-title">Scenario B Risk</div><div class="kpi-value" style="color: {sim_res["scenario_b"]["color"]};">{sim_res["scenario_b"]["risk_percentage"]}%</div><div class="kpi-subtitle">{sim_res["scenario_b"]["risk_tier"]}</div></div>', unsafe_allow_html=True)
    with r3:
        delta_color = "#DC2626" if sim_res["percentage_delta"] > 0 else "#166534"
        st.markdown(f'<div class="kpi-card"><div class="kpi-title">Net Risk Shift</div><div class="kpi-value" style="color: {delta_color};">{sim_res["percentage_delta"]:+.1f}%</div><div class="kpi-subtitle">Percentage Points</div></div>', unsafe_allow_html=True)

    st.info(f"**Diagnostic Summary**: {sim_res['interpretation']}")


# ==========================================
# MODULE 9: DATASET EXPLORER
# ==========================================
elif nav_section == "Dataset Explorer":
    st.markdown("# 📁 Historical Dataset Explorer")
    st.markdown("Inspect raw and cleaned tabular observations, filter records, and export datasets.")

    st.dataframe(df.head(100), use_container_width=True)

    d1, d2 = st.columns(2)
    with d1:
        csv_bytes = df.to_csv(index=False).encode('utf-8')
        st.download_button(
            "📥 Download Full Cleaned Dataset (CSV)",
            data=csv_bytes,
            file_name="wildfireiq_portugal_cleaned.csv",
            mime="text/csv",
            use_container_width=True
        )
    with d2:
        meta_dict = load_json_artifact(config.DATASET_METADATA_JSON)
        st.download_button(
            "📋 Download Dataset Metadata (JSON)",
            data=json.dumps(meta_dict, indent=4),
            file_name="dataset_metadata.json",
            mime="application/json",
            use_container_width=True
        )


# ==========================================
# MODULE 10: DATA QUALITY CENTER
# ==========================================
elif nav_section == "Data Quality":
    st.markdown("# 🛡️ Data Quality & Audit Center")
    st.markdown("Examine schema completeness, missingness audits, and pre-processing transformations.")

    meta_dict = load_json_artifact(config.DATASET_METADATA_JSON)
    st.json(meta_dict)

    img_audit = config.VIS_DIR / "01_missing_values_audit.png"
    if img_audit.exists():
        st.image(str(img_audit), caption="Missing Value Audit by Feature", use_container_width=True)


# ==========================================
# MODULE 11: VISUALIZATION STUDIO
# ==========================================
elif nav_section == "Visualization Studio":
    st.markdown("# 🎨 Publication Visualization Studio")
    st.markdown("Browse all 25+ high-resolution 300 DPI visualizations indexed across platform intelligence domains.")

    vis_idx = load_json_artifact(config.VIS_DIR / "visualization_index.json")
    if vis_idx:
        categories = sorted(list(set([v["category"] for v in vis_idx])))
        sel_cat = st.selectbox("Filter Visualization Category", ["All Categories"] + categories)

        filtered_vis = vis_idx if sel_cat == "All Categories" else [v for v in vis_idx if v["category"] == sel_cat]

        for item in filtered_vis:
            img_p = config.VIS_DIR / item["filename"]
            if img_p.exists():
                with st.expander(f"📷 [{item['category']}] {item['title']}", expanded=True):
                    st.image(str(img_p), caption=item["title"], use_container_width=True)
                    st.markdown(f"**Interpretation**: {item['interpretation']}")
                    with open(img_p, "rb") as file_bytes:
                        st.download_button(
                            f"Download {item['filename']} (300 DPI PNG)",
                            data=file_bytes,
                            file_name=item["filename"],
                            mime="image/png"
                        )


# ==========================================
# MODULE 12: ANALYTICAL INSIGHTS
# ==========================================
elif nav_section == "Analytical Insights":
    st.markdown("# 📑 Analytical Insights & Case Study Report")
    st.markdown("Consolidated empirical findings, climatological patterns, and machine learning implications.")

    st.markdown("""
    ### 1. Executive Summary
    WildfireIQ evaluated 71,363 genuine historical observations across mainland Portugal (2006–2022). Applying tree-based classification ensembles (XGBoost, Random Forest) alongside standardized baselines (Logistic Regression) demonstrates that environmental atmospheric drought—specifically relative humidity deficits and high temperature—constitutes the primary driver of fire occurrence.

    ### 2. Physical & Climatological Takeaways
    - **Relative Humidity Thresholds**: Wildfire probability increases drastically when atmospheric relative humidity drops below **30%**, where fine fuel desiccation occurs within hours.
    - **Terrain & Fuel Alignment**: Mountainous terrain in Central and Northern Portugal (elevations $> 450\\text{m}$) features high pine/eucalyptus canopy density ($> 65\\%$), amplifying convective fire runs and crowning potential.
    - **Compound Soil Deficits**: Soil Moisture Index (SMI) drops below 0.30 during all major fire outbreaks, confirming that prolonged antecedent drought primes the landscape.

    ### 3. Model Benchmark Conclusion
    XGBoost was confirmed as the champion model on the untouched 2020–2022 chronological holdout:
    - **Accuracy**: 80.82%
    - **Precision**: 84.27%
    - **Recall (Fire Class)**: 72.97%
    - **F1-Score**: 78.21%
    - **ROC-AUC**: 89.68%
    """)


# ==========================================
# MODULE 13: SYSTEM INFORMATION
# ==========================================
elif nav_section == "System Information":
    st.markdown("# ⚙️ System Information & Operational Metadata")

    hw = get_system_hardware_info()
    st.markdown(f"""
    **Platform Architecture**:
    - **Application Name**: WildfireIQ – Environmental Intelligence Platform
    - **Environment**: Production Multi-Threaded Local Runtime
    - **CPU Architecture**: {hw['cpu_logical_cores']} Logical Cores @ {hw['cpu_frequency_mhz']} MHz
    - **System Memory**: {hw['total_ram_gb']} GB Total RAM ({hw['available_ram_gb']} GB Available)
    - **Disk Space**: {hw['free_disk_gb']} GB Free Storage
    - **Python Kernel**: Python {hw['python_version']} on {hw['platform']}
    """)

    st.subheader("System Architecture")
    img_arch = config.VIS_DIR / "system_architecture.png"
    if img_arch.exists():
        st.image(str(img_arch), caption="WildfireIQ End-to-End System Architecture", use_container_width=True)
