"""
WildfireIQ – Exploratory Data Analysis & Statistical Modeling (src/exploratory_analysis.py)
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

sys.path.append(str(Path(__file__).resolve().parent.parent))
import config
from src.utils import logger, timer, save_json


def run_exploratory_analysis(df: pd.DataFrame) -> dict:
    """Performs statistical comparisons between fire and non-fire environmental conditions."""
    with timer("Exploratory Data Analysis"):
        features = config.FEATURE_COLS
        target = config.TARGET_COL

        fire_df = df[df[target] == 1]
        non_fire_df = df[df[target] == 0]

        eda_results = {
            "total_records": int(len(df)),
            "fire_count": int(len(fire_df)),
            "non_fire_count": int(len(non_fire_df)),
            "fire_percentage": round(float(len(fire_df) / len(df) * 100), 2),
            "feature_comparisons": {}
        }

        for col in features:
            f_vals = fire_df[col].dropna()
            nf_vals = non_fire_df[col].dropna()

            # Statistical significance test (Mann-Whitney U for non-normal weather distributions)
            u_stat, p_val = stats.mannwhitneyu(f_vals, nf_vals, alternative="two-sided")

            # Cohen's d effect size
            n1, n2 = len(f_vals), len(nf_vals)
            s1, s2 = np.var(f_vals, ddof=1), np.var(nf_vals, ddof=1)
            pooled_std = np.sqrt(((n1 - 1) * s1 + (n2 - 1) * s2) / (n1 + n2 - 2))
            cohens_d = (np.mean(f_vals) - np.mean(nf_vals)) / (pooled_std + 1e-8)

            eda_results["feature_comparisons"][col] = {
                "fire_mean": round(float(f_vals.mean()), 2),
                "fire_median": round(float(f_vals.median()), 2),
                "fire_std": round(float(f_vals.std()), 2),
                "non_fire_mean": round(float(nf_vals.mean()), 2),
                "non_fire_median": round(float(nf_vals.median()), 2),
                "non_fire_std": round(float(nf_vals.std()), 2),
                "mean_difference": round(float(f_vals.mean() - nf_vals.mean()), 2),
                "cohens_d": round(float(cohens_d), 3),
                "mann_whitney_p_value": float(f"{p_val:.2e}"),
                "statistically_significant": bool(p_val < 0.001)
            }

        # Monthly counts
        monthly_fire = df.groupby(["month", target]).size().unstack(fill_value=0)
        eda_results["monthly_distribution"] = {
            int(m): {
                "non_fire": int(monthly_fire.loc[m, 0]) if m in monthly_fire.index else 0,
                "fire": int(monthly_fire.loc[m, 1]) if m in monthly_fire.index else 0
            }
            for m in range(1, 13)
        }

        # Yearly counts
        yearly_fire = df.groupby(["year", target]).size().unstack(fill_value=0)
        eda_results["yearly_distribution"] = {
            int(y): {
                "non_fire": int(yearly_fire.loc[y, 0]) if y in yearly_fire.index else 0,
                "fire": int(yearly_fire.loc[y, 1]) if y in yearly_fire.index else 0
            }
            for y in sorted(df["year"].unique())
        }

        out_path = config.REPORTS_DIR / "exploratory_analysis_summary.json"
        save_json(eda_results, out_path)
        logger.info(f"Exploratory analysis complete. Summary saved to {out_path}")
        return eda_results


if __name__ == "__main__":
    df = pd.read_csv(config.PROCESSED_DATA_CSV)
    summary = run_exploratory_analysis(df)
    for col, data in summary["feature_comparisons"].items():
        print(f"{col:<20} | Fire: {data['fire_mean']:>6} | Non-Fire: {data['non_fire_mean']:>6} | Diff: {data['mean_difference']:>6} | d: {data['cohens_d']:>5}")
