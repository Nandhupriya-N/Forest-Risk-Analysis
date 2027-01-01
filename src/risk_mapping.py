"""
WildfireIQ – Geospatial Risk Mapping Module (src/risk_mapping.py)
Generates 3 interactive Folium intelligence maps:
1. historical_fire_locations.html (Clustered fire vs non-fire observations)
2. historical_fire_density.html (Spatial concentration heatmap)
3. wildfire_risk_distribution.html (Model-estimated risk scores & heatmaps)
"""

import sys
from pathlib import Path
import folium
from folium.plugins import MarkerCluster, HeatMap
import pandas as pd
import numpy as np

sys.path.append(str(Path(__file__).resolve().parent.parent))
import config
from src.utils import logger, timer


def create_historical_fire_map(df: pd.DataFrame, max_points: int = 2500) -> Path:
    """Map 1: Clustered Historical Occurrence Map."""
    df_f = df[df[config.TARGET_COL] == 1]
    df_nf = df[df[config.TARGET_COL] == 0]
    n_each = max_points // 2
    s_f = df_f.sample(n=min(n_each, len(df_f)), random_state=config.RANDOM_STATE)
    s_nf = df_nf.sample(n=min(n_each, len(df_nf)), random_state=config.RANDOM_STATE)
    sample_df = pd.concat([s_f, s_nf]).sample(frac=1.0, random_state=config.RANDOM_STATE).reset_index(drop=True)

    m = folium.Map(location=config.PORTUGAL_CENTER, zoom_start=config.DEFAULT_ZOOM, tiles="OpenStreetMap")

    fg_burned = folium.FeatureGroup(name="Historical Wildfires (Burned)", show=True)
    fg_unburned = folium.FeatureGroup(name="Baseline Observations (Unburned)", show=True)
    cluster_b = MarkerCluster().add_to(fg_burned)
    cluster_u = MarkerCluster().add_to(fg_unburned)

    for _, row in sample_df.iterrows():
        lat, lon = row["latitude"], row["longitude"]
        is_fire = (row["fire_class"] == 1)
        popup_html = f"""
        <div style="font-family: Arial; font-size: 12px; width: 220px;">
            <h4 style="margin: 0 0 6px 0; color: {'#DC2626' if is_fire else '#166534'};">
                {'🔥 Wildfire Event' if is_fire else '🌲 Non-Fire Baseline'}
            </h4>
            <b>Date:</b> {row['date']}<br>
            <b>Coords:</b> {lat:.3f}°N, {lon:.3f}°W<br>
            <b>Temperature:</b> {row['temperature']:.1f} °C<br>
            <b>Relative Humidity:</b> {row['relative_humidity']:.1f} %<br>
            <b>Wind Speed:</b> {row['wind_speed']:.1f} km/h<br>
            <b>Rainfall:</b> {row['rainfall']:.2f} mm<br>
            <b>Soil Moisture:</b> {row['soil_moisture']:.2f}<br>
            <b>Forest Cover:</b> {row['forest_cover']:.1f} %<br>
            <b>Elevation:</b> {row['elevation']:.0f} m
        </div>
        """
        if is_fire:
            folium.CircleMarker(
                location=[lat, lon], radius=4, color="#991B1B", fill=True, fill_color="#DC2626", fill_opacity=0.75,
                popup=folium.Popup(popup_html, max_width=250)
            ).add_to(cluster_b)
        else:
            folium.CircleMarker(
                location=[lat, lon], radius=4, color="#166534", fill=True, fill_color="#22C55E", fill_opacity=0.75,
                popup=folium.Popup(popup_html, max_width=250)
            ).add_to(cluster_u)

    fg_burned.add_to(m)
    fg_unburned.add_to(m)

    legend_html = """
    <div style="position: fixed; bottom: 30px; left: 30px; z-index: 1000; background-color: white;
                padding: 12px 16px; border: 2px solid #ccc; border-radius: 8px; font-family: Arial; font-size: 12px; box-shadow: 2px 2px 6px rgba(0,0,0,0.15);">
        <b style="font-size: 13px;">Historical Wildfire Locations</b><br>
        <div style="margin-top: 6px;">
            <span style="height: 12px; width: 12px; background-color: #DC2626; border-radius: 50%; display: inline-block; margin-right: 6px;"></span>
            <b>Burned (Fire Incident)</b><br>
            <span style="height: 12px; width: 12px; background-color: #22C55E; border-radius: 50%; display: inline-block; margin-right: 6px; margin-top: 4px;"></span>
            <b>Unburned (Control Baseline)</b>
        </div>
    </div>
    """
    m.get_root().html.add_child(folium.Element(legend_html))
    folium.LayerControl(collapsed=False).add_to(m)

    out_path = config.MAPS_DIR / "historical_fire_locations.html"
    m.save(str(out_path))
    logger.info(f"Saved: {out_path}")
    return out_path


def create_historical_density_map(df: pd.DataFrame, max_points: int = 5000) -> Path:
    """Map 2: Historical Wildfire Concentration Heatmap."""
    fire_df = df[df[config.TARGET_COL] == 1]
    sample_df = fire_df.sample(n=min(max_points, len(fire_df)), random_state=config.RANDOM_STATE)

    m = folium.Map(location=config.PORTUGAL_CENTER, zoom_start=config.DEFAULT_ZOOM, tiles="OpenStreetMap")

    heat_data = [[row["latitude"], row["longitude"], 1.0] for _, row in sample_df.iterrows()]
    fg_heat = folium.FeatureGroup(name="Historical Wildfire Incident Density", show=True)
    HeatMap(heat_data, radius=18, blur=22, min_opacity=0.35, max_zoom=10).add_to(fg_heat)
    fg_heat.add_to(m)

    legend_html = """
    <div style="position: fixed; bottom: 30px; left: 30px; z-index: 1000; background-color: white;
                padding: 12px 16px; border: 2px solid #ccc; border-radius: 8px; font-family: Arial; font-size: 12px; box-shadow: 2px 2px 6px rgba(0,0,0,0.15);">
        <b style="font-size: 13px;">Wildfire Density Gradient</b><br>
        <div style="margin-top: 6px; font-size: 11px;">
            High Concentration: <span style="color: #DC2626; font-weight: bold;">Red / Hot</span><br>
            Moderate: <span style="color: #F97316; font-weight: bold;">Orange / Yellow</span><br>
            Low Concentration: <span style="color: #3B82F6; font-weight: bold;">Blue / Cyan</span>
        </div>
    </div>
    """
    m.get_root().html.add_child(folium.Element(legend_html))
    folium.LayerControl(collapsed=False).add_to(m)

    out_path = config.MAPS_DIR / "historical_fire_density.html"
    m.save(str(out_path))
    logger.info(f"Saved: {out_path}")
    return out_path


def create_risk_distribution_map(test_preds: pd.DataFrame, max_points: int = 3000) -> Path:
    """Map 3: Model-Estimated Wildfire Risk Distribution."""
    sample_df = test_preds.sample(n=min(max_points, len(test_preds)), random_state=config.RANDOM_STATE).copy()
    prob_col = "xgboost_prob" if "xgboost_prob" in sample_df.columns else "random_forest_prob"
    sample_df["risk_score"] = sample_df[prob_col]

    def assign_cat(score):
        if score < 0.25:
            return "Low Risk", "#166534", "#22C55E"
        elif score < 0.50:
            return "Moderate Risk", "#854D0E", "#EAB308"
        elif score < 0.75:
            return "High Risk", "#9A3412", "#F97316"
        else:
            return "Very High Risk", "#991B1B", "#DC2626"

    cat_data = sample_df["risk_score"].apply(assign_cat)
    sample_df["risk_label"] = [c[0] for c in cat_data]
    sample_df["border_color"] = [c[1] for c in cat_data]
    sample_df["fill_color"] = [c[2] for c in cat_data]

    m = folium.Map(location=config.PORTUGAL_CENTER, zoom_start=config.DEFAULT_ZOOM, tiles="OpenStreetMap")

    # HeatMap Layer
    heat_data = [[row["latitude"], row["longitude"], float(row["risk_score"])] for _, row in sample_df.iterrows()]
    fg_heat = folium.FeatureGroup(name="Model-Estimated Risk Heatmap", show=True)
    HeatMap(heat_data, radius=18, blur=20, min_opacity=0.3, max_zoom=10).add_to(fg_heat)
    fg_heat.add_to(m)

    for cat_name in ["Very High Risk", "High Risk", "Moderate Risk", "Low Risk"]:
        subset = sample_df[sample_df["risk_label"] == cat_name]
        fg = folium.FeatureGroup(name=f"{cat_name} ({len(subset):,} points)", show=True)
        cluster = MarkerCluster().add_to(fg)

        for _, row in subset.iterrows():
            lat, lon = row["latitude"], row["longitude"]
            score = row["risk_score"]
            actual = "Fire (1)" if row["fire_class"] == 1 else "Non-Fire (0)"

            popup_html = f"""
            <div style="font-family: Arial; font-size: 12px; width: 230px;">
                <h4 style="margin: 0 0 6px 0; color: {row['border_color']};">
                    {cat_name} ({score*100:.1f}%)
                </h4>
                <b>Observation Date:</b> {row['date']}<br>
                <b>Ground Truth:</b> {actual}<br>
                <b>Model Probability:</b> {score:.4f}<br>
                <hr style="margin: 4px 0;">
                <b>Temperature:</b> {row['temperature']:.1f} °C<br>
                <b>Relative Humidity:</b> {row['relative_humidity']:.1f} %<br>
                <b>Wind Speed:</b> {row['wind_speed']:.1f} km/h<br>
                <b>Rainfall:</b> {row['rainfall']:.2f} mm<br>
                <b>Soil Moisture:</b> {row['soil_moisture']:.2f}<br>
                <b>Forest Cover:</b> {row['forest_cover']:.1f} %<br>
                <b>Elevation:</b> {row['elevation']:.0f} m
            </div>
            """
            folium.CircleMarker(
                location=[lat, lon], radius=4, color=row["border_color"], fill=True, fill_color=row["fill_color"],
                fill_opacity=0.8, popup=folium.Popup(popup_html, max_width=260)
            ).add_to(cluster)

        fg.add_to(m)

    legend_html = """
    <div style="position: fixed; bottom: 30px; left: 30px; z-index: 1000; background-color: white;
                padding: 12px 16px; border: 2px solid #ccc; border-radius: 8px; font-family: Arial; font-size: 12px; box-shadow: 2px 2px 6px rgba(0,0,0,0.15);">
        <b style="font-size: 13px;">WildfireIQ Risk Score Tiers</b><br>
        <div style="margin-top: 6px;">
            <span style="height: 12px; width: 12px; background-color: #DC2626; border-radius: 50%; display: inline-block; margin-right: 6px;"></span>
            <b>Very High Risk (&ge; 75%)</b><br>
            <span style="height: 12px; width: 12px; background-color: #F97316; border-radius: 50%; display: inline-block; margin-right: 6px; margin-top: 4px;"></span>
            <b>High Risk (50% - 74%)</b><br>
            <span style="height: 12px; width: 12px; background-color: #EAB308; border-radius: 50%; display: inline-block; margin-right: 6px; margin-top: 4px;"></span>
            <b>Moderate Risk (25% - 49%)</b><br>
            <span style="height: 12px; width: 12px; background-color: #22C55E; border-radius: 50%; display: inline-block; margin-right: 6px; margin-top: 4px;"></span>
            <b>Low Risk (&lt; 25%)</b>
        </div>
    </div>
    """
    m.get_root().html.add_child(folium.Element(legend_html))
    folium.LayerControl(collapsed=False).add_to(m)

    out_path = config.MAPS_DIR / "wildfire_risk_distribution.html"
    m.save(str(out_path))

    # Also save forest_fire_risk_distribution.html for compatibility
    m.save(str(config.MAPS_DIR / "forest_fire_risk_distribution.html"))

    logger.info(f"Saved: {out_path}")
    return out_path


def generate_all_maps():
    """Generates all 3 geospatial maps."""
    with timer("Geospatial Map Generation"):
        config.MAPS_DIR.mkdir(parents=True, exist_ok=True)
        df = pd.read_csv(config.PROCESSED_DATA_CSV)
        test_preds = pd.read_csv(config.TEST_PREDICTIONS_CSV)

        create_historical_fire_map(df)
        create_historical_density_map(df)
        create_risk_distribution_map(test_preds)
        logger.info("All 3 geospatial maps generated successfully.")


if __name__ == "__main__":
    generate_all_maps()
