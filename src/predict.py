"""
predict.py — Inference for next-24-hour price predictions across all 12 zones.

Loads the best trained model, builds the latest graph snapshot sequence,
and forecasts the next hour's prices. Can be called hourly via scheduler.

Run: python -m src.predict
"""

import json
import pickle
import numpy as np
import torch
from datetime import datetime, timezone
from pathlib import Path

from configs.settings import (
    ARTIFACTS_DIR, ZONE_LIST, TEMPORAL_CONFIG,
    GNN_CONFIG, XGBOOST_PARAMS,
)
from src.database import get_connection, bulk_insert
from src.feature_engineering import (
    load_all_data, build_zone_features, build_all_graph_snapshots,
    get_node_feature_columns, ZONE_TO_IDX, NUM_ZONES,
)
from src.knowledge_graph import NordicEnergyGraph
from src.dataset import NordicGraphSequenceDataset
from src.model import NordicPriceForecastModel, NordicLSTMModel

import pandas as pd


def load_best_model(model_name: str = "gnn_transformer") -> tuple:
    """Load the best saved model and its metadata."""
    model_path = ARTIFACTS_DIR / f"best_{model_name}.pt"
    metrics_path = ARTIFACTS_DIR / f"metrics_{model_name}.json"

    if not model_path.exists():
        print(f"  ❌ No saved model at {model_path}")
        return None, None

    metrics = {}
    if metrics_path.exists():
        with open(metrics_path) as f:
            metrics = json.load(f)

    node_feat_dim = len(get_node_feature_columns())
    kg = NordicEnergyGraph()
    static_dim = kg.static_node_features.shape[1]

    # ── Auto-detect the seq_length the model was trained with ──
    # The pos_encoding tensor has shape (1, seq_length, hidden_dim)
    state_dict = torch.load(model_path, weights_only=True, map_location="cpu")
    detected_seq_length = TEMPORAL_CONFIG["seq_length"]  # default fallback
    if "temporal_transformer.pos_encoding" in state_dict:
        detected_seq_length = state_dict["temporal_transformer.pos_encoding"].shape[1]
        print(f"  ℹ️  Detected seq_length={detected_seq_length} from checkpoint")

    if model_name == "gnn_lstm":
        model = NordicLSTMModel(
            node_feature_dim=node_feat_dim,
            static_feature_dim=static_dim,
            num_zones=NUM_ZONES,
            seq_length=detected_seq_length,
        )
    else:
        model = NordicPriceForecastModel(
            node_feature_dim=node_feat_dim,
            static_feature_dim=static_dim,
            num_zones=NUM_ZONES,
            seq_length=detected_seq_length,
        )

    model.load_state_dict(state_dict)
    model.eval()
    model._detected_seq_length = detected_seq_length  # remember for prediction

    print(f"  ✅ Loaded {model_name} (R²={metrics.get('overall_r2', 'N/A')})")
    return model, metrics


def predict_next_hour(model_name: str = "gnn_transformer") -> pd.DataFrame:
    """
    Generate predictions for the next hour across all 12 zones.

    Steps:
    1. Load latest data from DB
    2. Build features + graph snapshots
    3. Take the last seq_length snapshots as input
    4. Run the model
    5. Store predictions in DB

    Returns:
        DataFrame with columns: hour_utc, price_zone, predicted_price_eur
    """
    print("\n🔮 Generating predictions...")

    # Load model
    model, metrics = load_best_model(model_name)
    if model is None:
        return pd.DataFrame()

    # Build latest features
    data = load_all_data()
    zone_features = build_zone_features(data)
    if zone_features.empty:
        print("  ❌ No feature data available")
        return pd.DataFrame()

    snapshots = build_all_graph_snapshots(zone_features, data)
    kg = NordicEnergyGraph()

    # Use the seq_length the model was trained with (auto-detected during load)
    model_seq_length = getattr(model, "_detected_seq_length", TEMPORAL_CONFIG["seq_length"])
    seq_length = min(model_seq_length, len(snapshots) - 1)
    if seq_length < 24:
        print(f"  ❌ Only {len(snapshots)} snapshots, need at least 25")
        return pd.DataFrame()

    # Build dataset just for normalization params
    ds = NordicGraphSequenceDataset(
        snapshots, kg.static_node_features, seq_length=seq_length,
    )

    # Take the last seq_length snapshots
    recent = snapshots[-seq_length:]
    node_seq = np.stack([
        (s["node_features"] - ds.node_mean) / ds.node_std
        if ds.node_mean is not None else s["node_features"]
        for s in recent
    ])
    edge_seq = np.stack([s["edge_features"] for s in recent])

    # Convert to tensors — add batch dimension
    node_tensor = torch.tensor(node_seq, dtype=torch.float32).unsqueeze(0)
    edge_idx = torch.tensor(recent[0]["edge_index"], dtype=torch.long)
    edge_tensor = torch.tensor(edge_seq, dtype=torch.float32).unsqueeze(0)
    static_tensor = torch.tensor(kg.static_node_features, dtype=torch.float32)

    # Predict
    with torch.no_grad():
        raw_preds = model(node_tensor, edge_idx, edge_tensor, static_tensor)
        preds = raw_preds.squeeze(0).numpy()

    # Denormalize
    if ds.target_mean is not None:
        preds = preds * ds.target_std + ds.target_mean

    # Build result
    now = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    next_hour = now.strftime("%Y-%m-%d %H:%M:%S")

    results = []
    for i, zone in enumerate(ZONE_LIST):
        price = float(preds[i]) if i < len(preds) else 0.0
        results.append({
            "hour_utc": next_hour,
            "price_zone": zone,
            "predicted_price_eur": round(price, 6),
            "model_type": model_name,
            "model_version": metrics.get("model_version", "unknown"),
        })

    df = pd.DataFrame(results)

    # Store in database
    try:
        bulk_insert("predictions", df[["hour_utc", "price_zone", "predicted_price_eur", "model_type", "model_version"]])
        print(f"  💾 Stored {len(df)} predictions in DB")
    except Exception as e:
        print(f"  ⚠️ DB store failed: {e}")

    # Display predictions
    print(f"\n  📊 Next-hour predictions ({next_hour} UTC):")
    print(f"  {'Zone':<6} {'Price (EUR/kWh)':>14} {'Price (EUR/MWh)':>15}")
    print(f"  {'─'*6} {'─'*14} {'─'*15}")
    for _, row in df.iterrows():
        eur_kwh = row["predicted_price_eur"]
        eur_mwh = eur_kwh * 1000
        print(f"  {row['price_zone']:<6} {eur_kwh:>14.4f} {eur_mwh:>15.2f}")

    return df


def predict_xgboost(zone: str = None) -> pd.DataFrame:
    """Run XGBoost baseline predictions for comparison."""
    print("\n🌳 XGBoost predictions...")

    data = load_all_data()
    zone_features = build_zone_features(data)
    feature_cols = get_node_feature_columns()
    zones = [zone] if zone else ZONE_LIST

    results = []
    now = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)

    for z in zones:
        model_path = ARTIFACTS_DIR / f"xgb_{z}.pkl"
        if not model_path.exists():
            continue

        with open(model_path, "rb") as f:
            xgb_model = pickle.load(f)

        zone_data = zone_features[zone_features["price_zone"] == z]
        if zone_data.empty:
            continue

        latest = zone_data.sort_values("hour_utc").iloc[-1]
        X = latest[feature_cols].values.reshape(1, -1)
        pred = xgb_model.predict(X)[0]

        results.append({
            "hour_utc": now.strftime("%Y-%m-%d %H:%M:%S"),
            "price_zone": z,
            "predicted_price_eur": round(float(pred), 6),
            "model_type": "xgboost",
        })

    return pd.DataFrame(results)


def get_latest_predictions(model_type: str = None, limit: int = 13) -> pd.DataFrame:
    """Fetch latest predictions from database."""
    conn = get_connection()
    query = "SELECT * FROM predictions ORDER BY predicted_at DESC LIMIT ?"
    params = [limit]
    if model_type:
        query = "SELECT * FROM predictions WHERE model_type = ? ORDER BY predicted_at DESC LIMIT ?"
        params = [model_type, limit]
    df = pd.read_sql(query, conn, params=params)
    conn.close()
    return df


if __name__ == "__main__":
    predictions = predict_next_hour()
    if not predictions.empty:
        print("\n✅ Predictions generated successfully!")
    else:
        print("\n❌ No predictions generated. Train a model first: python -m src.train")