"""
monitor.py — Multi-zone drift detection and model health monitoring.

Runs KS-test on each feature per zone to detect distribution shifts.
Logs results to drift_logs table and triggers alerts.

Run: python -m src.monitor
"""

import numpy as np
import pandas as pd
from scipy import stats
from datetime import datetime, timedelta, timezone

from configs.settings import ZONE_LIST, DRIFT_THRESHOLD
from src.database import get_connection, bulk_insert, run_query
from src.feature_engineering import load_all_data, build_zone_features, get_node_feature_columns


def detect_drift(
    reference_days: int = 30,
    current_days: int = 7,
    threshold: float = DRIFT_THRESHOLD,
) -> pd.DataFrame:
    """
    Run KS-test drift detection per zone per feature.

    Compares the distribution of features in the 'reference' window
    (older data) against the 'current' window (recent data).

    Args:
        reference_days: how far back for the reference distribution
        current_days: how many recent days for the current distribution
        threshold: p-value below which we flag drift

    Returns:
        DataFrame with drift results per zone per feature
    """
    print("\n🔍 Running Drift Detection...")

    data = load_all_data()
    zone_features = build_zone_features(data)

    if zone_features.empty:
        print("  ❌ No data for drift detection")
        return pd.DataFrame()

    zone_features["hour_utc"] = pd.to_datetime(zone_features["hour_utc"])

    now = zone_features["hour_utc"].max()
    ref_start = now - timedelta(days=reference_days)
    cur_start = now - timedelta(days=current_days)

    feature_cols = get_node_feature_columns() + ["price_eur"]
    results = []

    for zone in ZONE_LIST:
        zdf = zone_features[zone_features["price_zone"] == zone]
        ref_data = zdf[(zdf["hour_utc"] >= ref_start) & (zdf["hour_utc"] < cur_start)]
        cur_data = zdf[zdf["hour_utc"] >= cur_start]

        if len(ref_data) < 24 or len(cur_data) < 24:
            continue

        for feat in feature_cols:
            if feat not in zdf.columns:
                continue
            ref_vals = ref_data[feat].dropna().values
            cur_vals = cur_data[feat].dropna().values

            if len(ref_vals) < 10 or len(cur_vals) < 10:
                continue

            ks_stat, p_value = stats.ks_2samp(ref_vals, cur_vals)
            drift_detected = int(p_value < threshold)

            results.append({
                "price_zone": zone,
                "feature_name": feat,
                "ks_statistic": round(float(ks_stat), 6),
                "p_value": round(float(p_value), 6),
                "drift_detected": drift_detected,
            })

    df = pd.DataFrame(results)

    if not df.empty:
        # Store in DB
        try:
            bulk_insert("drift_logs", df)
        except Exception as e:
            print(f"  ⚠️ DB store failed: {e}")

        drifted = df[df["drift_detected"] == 1]
        total = len(df)
        n_drift = len(drifted)

        print(f"\n  📊 Drift Summary: {n_drift}/{total} feature-zone pairs drifted")

        if n_drift > 0:
            print(f"\n  ⚠️  Drifted features:")
            for _, row in drifted.iterrows():
                print(f"    {row['price_zone']}.{row['feature_name']} "
                      f"(KS={row['ks_statistic']:.4f}, p={row['p_value']:.4f})")

            # Check if enough drift to recommend retraining
            zones_with_price_drift = drifted[drifted["feature_name"] == "price_eur"]["price_zone"].tolist()
            if zones_with_price_drift:
                print(f"\n  🔴 Price drift detected in: {', '.join(zones_with_price_drift)}")
                print(f"     RECOMMENDATION: Retrain model!")
        else:
            print(f"  ✅ No significant drift detected.")

    return df


def get_model_health() -> dict:
    """Quick model health check — latest metrics + drift status."""
    conn = get_connection()

    # Latest metrics
    metrics_df = pd.read_sql(
        "SELECT * FROM model_metrics ORDER BY trained_at DESC LIMIT 3", conn,
    )

    # Latest drift
    drift_df = pd.read_sql(
        "SELECT price_zone, feature_name, ks_statistic, p_value, drift_detected "
        "FROM drift_logs WHERE checked_at > datetime('now', '-1 day') "
        "ORDER BY checked_at DESC",
        conn,
    )

    # Latest predictions
    pred_df = pd.read_sql(
        "SELECT COUNT(*) as count, MAX(predicted_at) as latest "
        "FROM predictions", conn,
    )

    conn.close()

    health = {
        "latest_models": metrics_df.to_dict("records") if not metrics_df.empty else [],
        "drift_detected": int(drift_df["drift_detected"].sum()) if not drift_df.empty else 0,
        "total_features_checked": len(drift_df),
        "total_predictions": int(pred_df["count"].iloc[0]) if not pred_df.empty else 0,
        "last_prediction": str(pred_df["latest"].iloc[0]) if not pred_df.empty else None,
        "checked_at": datetime.now(timezone.utc).isoformat(),
    }

    return health


if __name__ == "__main__":
    drift_results = detect_drift()
    print("\n" + "─" * 40)
    health = get_model_health()
    print(f"\n🏥 Model Health:")
    for k, v in health.items():
        print(f"  {k}: {v}")
