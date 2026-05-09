"""
train.py — Training pipeline for GNN+Transformer and baseline models.

Trains:
1. GNN + Transformer (main model)
2. GNN + LSTM (comparison)
3. XGBoost per-zone (baseline from V1)

All tracked with MLflow.

Run: python -m src.train
"""

import json
import pickle
import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor
from datetime import datetime

import mlflow

from configs.settings import (
    TRAINING_CONFIG, XGBOOST_PARAMS, MLFLOW_TRACKING_URI,
    MLFLOW_EXPERIMENT_NAME, ARTIFACTS_DIR, ZONE_LIST,
    GNN_CONFIG, TEMPORAL_CONFIG,
)
from src.database import get_connection
from src.data_ingestion import run_ingestion
from src.feature_engineering import (
    load_all_data, build_zone_features, build_all_graph_snapshots,
    get_node_feature_columns, ZONE_TO_IDX, NUM_ZONES,
)
from src.knowledge_graph import NordicEnergyGraph
from src.dataset import create_datasets
from src.model import NordicPriceForecastModel, NordicLSTMModel


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# ── Training Loop ─────────────────────────────────────────────────

def train_epoch(model, dataloader, optimizer, criterion, device):
    model.train()
    total_loss = 0
    n_batches = 0

    for batch in dataloader:
        node_seq = batch["node_features_seq"].to(device)
        edge_idx = batch["edge_index"][0].to(device) if batch["edge_index"].dim() == 3 else batch["edge_index"].to(device)
        edge_seq = batch["edge_features_seq"].to(device)
        static = batch["static_features"][0].to(device) if batch["static_features"].dim() == 3 else batch["static_features"].to(device)
        targets = batch["targets"].to(device)

        optimizer.zero_grad()
        predictions = model(node_seq, edge_idx, edge_seq, static)
        loss = criterion(predictions, targets)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item()
        n_batches += 1

    return total_loss / max(n_batches, 1)


def evaluate(model, dataloader, criterion, device, dataset=None):
    model.eval()
    total_loss = 0
    all_preds = []
    all_targets = []
    n_batches = 0

    with torch.no_grad():
        for batch in dataloader:
            node_seq = batch["node_features_seq"].to(device)
            edge_idx = batch["edge_index"][0].to(device) if batch["edge_index"].dim() == 3 else batch["edge_index"].to(device)
            edge_seq = batch["edge_features_seq"].to(device)
            static = batch["static_features"][0].to(device) if batch["static_features"].dim() == 3 else batch["static_features"].to(device)
            targets = batch["targets"].to(device)

            predictions = model(node_seq, edge_idx, edge_seq, static)
            loss = criterion(predictions, targets)

            total_loss += loss.item()
            all_preds.append(predictions.cpu().numpy())
            all_targets.append(targets.cpu().numpy())
            n_batches += 1

    avg_loss = total_loss / max(n_batches, 1)
    preds = np.concatenate(all_preds, axis=0)
    targets = np.concatenate(all_targets, axis=0)

    # Denormalize if dataset has normalization params
    if dataset and dataset.target_mean is not None:
        preds = dataset.denormalize_targets(preds)
        targets = dataset.denormalize_targets(targets)

    return avg_loss, preds, targets


def compute_metrics(preds: np.ndarray, targets: np.ndarray, zone_list=None) -> dict:
    """Compute metrics overall and per-zone."""
    # Flatten for overall metrics
    p_flat = preds.flatten()
    t_flat = targets.flatten()

    # Remove NaN
    mask = ~(np.isnan(p_flat) | np.isnan(t_flat))
    p_flat = p_flat[mask]
    t_flat = t_flat[mask]

    metrics = {
        "overall_mae": float(mean_absolute_error(t_flat, p_flat)),
        "overall_rmse": float(np.sqrt(mean_squared_error(t_flat, p_flat))),
        "overall_r2": float(r2_score(t_flat, p_flat)) if len(t_flat) > 1 else 0.0,
    }

    # Per-zone metrics
    if zone_list and preds.shape[1] == len(zone_list):
        per_zone = {}
        for i, zone in enumerate(zone_list):
            z_pred = preds[:, i]
            z_true = targets[:, i]
            mask = ~(np.isnan(z_pred) | np.isnan(z_true))
            if mask.sum() < 2:
                continue
            per_zone[zone] = {
                "mae": float(mean_absolute_error(z_true[mask], z_pred[mask])),
                "rmse": float(np.sqrt(mean_squared_error(z_true[mask], z_pred[mask]))),
                "r2": float(r2_score(z_true[mask], z_pred[mask])),
            }
        metrics["per_zone"] = per_zone

    return metrics


# ── Main Training Functions ───────────────────────────────────────

def train_gnn_transformer(
    snapshots, static_features,
    model_name="gnn_transformer",
    seq_length=168,
    use_lstm=False,
):
    """Train the GNN+Transformer (or GNN+LSTM) model."""
    print(f"\n{'=' * 60}")
    print(f"🧠 Training {'GNN+LSTM' if use_lstm else 'GNN+Transformer'} Model")
    print(f"{'=' * 60}")

    device = get_device()
    print(f"  Device: {device}")

    # Adjust seq_length if not enough data
    if len(snapshots) < seq_length + 50:
        seq_length = max(24, len(snapshots) // 4)
        print(f"  ⚠️  Limited data, reducing seq_length to {seq_length}")

    # Create datasets
    train_ds, val_ds, test_ds = create_datasets(
        snapshots, static_features, seq_length=seq_length,
    )

    if len(train_ds) == 0:
        print("  ❌ Not enough training data!")
        return None, None

    cfg = TRAINING_CONFIG
    train_loader = DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=cfg["batch_size"], shuffle=False) if len(val_ds) > 0 else None
    test_loader = DataLoader(test_ds, batch_size=cfg["batch_size"], shuffle=False) if len(test_ds) > 0 else None

    node_feat_dim = len(get_node_feature_columns())
    static_dim = static_features.shape[1]

    ModelClass = NordicLSTMModel if use_lstm else NordicPriceForecastModel
    model = ModelClass(
        node_feature_dim=node_feat_dim,
        static_feature_dim=static_dim,
        num_zones=NUM_ZONES,
        seq_length=seq_length,
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)
    criterion = nn.MSELoss()

    # MLflow tracking
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    try:
        mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)
    except Exception:
        pass

    version = datetime.now().strftime("%Y%m%d_%H%M%S")
    best_val_loss = float("inf")
    patience_counter = 0

    with mlflow.start_run(run_name=f"{model_name}_{version}"):
        mlflow.log_param("model_type", model_name)
        mlflow.log_param("seq_length", seq_length)
        mlflow.log_param("node_features", node_feat_dim)
        mlflow.log_param("num_zones", NUM_ZONES)
        mlflow.log_param("device", str(device))

        for epoch in range(cfg["epochs"]):
            t0 = time.time()
            train_loss = train_epoch(model, train_loader, optimizer, criterion, device)

            val_loss = train_loss
            if val_loader and len(val_ds) > 0:
                val_loss, _, _ = evaluate(model, val_loader, criterion, device)

            scheduler.step(val_loss)
            elapsed = time.time() - t0

            if (epoch + 1) % 5 == 0 or epoch == 0:
                print(f"  Epoch {epoch+1:3d}/{cfg['epochs']} | "
                      f"Train Loss: {train_loss:.6f} | Val Loss: {val_loss:.6f} | "
                      f"LR: {optimizer.param_groups[0]['lr']:.6f} | {elapsed:.1f}s")

            mlflow.log_metrics({
                "train_loss": train_loss,
                "val_loss": val_loss,
            }, step=epoch)

            # Early stopping
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                torch.save(model.state_dict(), ARTIFACTS_DIR / f"best_{model_name}.pt")
            else:
                patience_counter += 1
                if patience_counter >= cfg["patience"]:
                    print(f"  ⏹️  Early stopping at epoch {epoch+1}")
                    break

        # Evaluate on test set
        model.load_state_dict(torch.load(ARTIFACTS_DIR / f"best_{model_name}.pt", weights_only=True))

        if test_loader and len(test_ds) > 0:
            test_loss, test_preds, test_targets = evaluate(
                model, test_loader, criterion, device, dataset=test_ds,
            )
            metrics = compute_metrics(test_preds, test_targets, ZONE_LIST)
            print(f"\n  📊 Test Results ({model_name}):")
            print(f"     Overall MAE:  {metrics['overall_mae']:.4f} EUR/kWh")
            print(f"     Overall RMSE: {metrics['overall_rmse']:.4f} EUR/kWh")
            print(f"     Overall R²:   {metrics['overall_r2']:.4f}")

            mlflow.log_metrics({
                "test_mae": metrics["overall_mae"],
                "test_rmse": metrics["overall_rmse"],
                "test_r2": metrics["overall_r2"],
            })

            # Save metrics
            metrics["model_version"] = version
            metrics["model_type"] = model_name
            metrics["trained_at"] = datetime.now().isoformat()
            with open(ARTIFACTS_DIR / f"metrics_{model_name}.json", "w") as f:
                json.dump(metrics, f, indent=2)

            # Log per-zone metrics
            if "per_zone" in metrics:
                print(f"\n  Per-zone R²:")
                for zone, zm in sorted(metrics["per_zone"].items()):
                    print(f"     {zone}: MAE={zm['mae']:.4f}, R²={zm['r2']:.4f}")

            # Store in DB
            conn = get_connection()
            conn.execute(
                "INSERT INTO model_metrics (model_type, model_version, mae, rmse, r2_score, training_rows) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (model_name, version, metrics["overall_mae"], metrics["overall_rmse"],
                 metrics["overall_r2"], len(train_ds)),
            )
            conn.commit()
            conn.close()

            return model, metrics

    return model, None


def train_xgboost_baseline(zone_features_df):
    """Train per-zone XGBoost models as baseline comparison."""
    print(f"\n{'=' * 60}")
    print(f"🌳 Training XGBoost Baseline (per-zone)")
    print(f"{'=' * 60}")

    feature_cols = get_node_feature_columns()
    all_metrics = {}

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    try:
        mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)
    except Exception:
        pass

    version = datetime.now().strftime("%Y%m%d_%H%M%S")

    with mlflow.start_run(run_name=f"xgboost_baseline_{version}"):
        mlflow.log_param("model_type", "xgboost_per_zone")

        for zone in ZONE_LIST:
            zone_data = zone_features_df[zone_features_df["price_zone"] == zone].copy()
            if len(zone_data) < 100:
                print(f"  ⚠️  Skipping {zone} — only {len(zone_data)} rows")
                continue

            zone_data = zone_data.sort_values("hour_utc")
            X = zone_data[feature_cols].values
            y = zone_data["price_eur"].values

            split = int(len(X) * 0.8)
            X_train, X_test = X[:split], X[split:]
            y_train, y_test = y[:split], y[split:]

            model = XGBRegressor(**XGBOOST_PARAMS)
            model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)

            y_pred = model.predict(X_test)
            mae = mean_absolute_error(y_test, y_pred)
            rmse = np.sqrt(mean_squared_error(y_test, y_pred))
            r2 = r2_score(y_test, y_pred)

            all_metrics[zone] = {"mae": mae, "rmse": rmse, "r2": r2}
            print(f"  {zone}: MAE={mae:.4f}, RMSE={rmse:.4f}, R²={r2:.4f}")

            # Save per-zone model
            with open(ARTIFACTS_DIR / f"xgb_{zone}.pkl", "wb") as f:
                pickle.dump(model, f)

        # Overall averages
        if all_metrics:
            avg_mae = np.mean([m["mae"] for m in all_metrics.values()])
            avg_r2 = np.mean([m["r2"] for m in all_metrics.values()])
            print(f"\n  📊 XGBoost Average: MAE={avg_mae:.4f}, R²={avg_r2:.4f}")

            mlflow.log_metrics({"xgb_avg_mae": avg_mae, "xgb_avg_r2": avg_r2})

            metrics = {
                "model_type": "xgboost_per_zone",
                "model_version": version,
                "overall_mae": avg_mae,
                "overall_r2": avg_r2,
                "per_zone": all_metrics,
                "trained_at": datetime.now().isoformat(),
            }
            with open(ARTIFACTS_DIR / f"metrics_xgboost.json", "w") as f:
                json.dump(metrics, f, indent=2)

            return all_metrics

    return None


# ── Full Training Pipeline ────────────────────────────────────────

def run_training_pipeline(skip_ingestion=False, seq_length=168):
    """Run the complete training pipeline for all models."""
    print("\n" + "=" * 60)
    print("🚀 NORDIC ENERGY FORECAST — TRAINING PIPELINE")
    print("=" * 60)

    # Step 1: Data
    if not skip_ingestion:
        print("\n📋 Step 1: Data Ingestion...")
        run_ingestion()
    else:
        print("\n📋 Step 1: Skipping ingestion (using existing data)")

    # Step 2: Feature Engineering
    print("\n📋 Step 2: Feature Engineering...")
    data = load_all_data()
    zone_features = build_zone_features(data)
    if zone_features.empty:
        print("❌ No features built. Check data ingestion.")
        return

    # Step 3: Knowledge Graph
    print("\n📋 Step 3: Building Knowledge Graph...")
    kg = NordicEnergyGraph()
    kg.print_summary()

    # Step 4: Graph Snapshots
    print("\n📋 Step 4: Building Graph Snapshots...")
    snapshots = build_all_graph_snapshots(zone_features, data)
    if len(snapshots) < seq_length + 50:
        print(f"  ⚠️  Only {len(snapshots)} snapshots, reducing seq_length")
        seq_length = max(24, len(snapshots) // 4)

    # Step 5: Train Models
    print("\n📋 Step 5: Training Models...")

    # 5a: GNN + Transformer (main model)
    gnn_t_model, gnn_t_metrics = train_gnn_transformer(
        snapshots, kg.static_node_features,
        model_name="gnn_transformer", seq_length=seq_length,
    )

    # 5b: GNN + LSTM (comparison)
    gnn_lstm_model, gnn_lstm_metrics = train_gnn_transformer(
        snapshots, kg.static_node_features,
        model_name="gnn_lstm", seq_length=seq_length, use_lstm=True,
    )

    # 5c: XGBoost baseline
    xgb_metrics = train_xgboost_baseline(zone_features)

    # Step 6: Summary
    print("\n" + "=" * 60)
    print("📊 MODEL COMPARISON SUMMARY")
    print("=" * 60)

    if gnn_t_metrics:
        print(f"  GNN+Transformer:  MAE={gnn_t_metrics['overall_mae']:.4f}, R²={gnn_t_metrics['overall_r2']:.4f}")
    if gnn_lstm_metrics:
        print(f"  GNN+LSTM:         MAE={gnn_lstm_metrics['overall_mae']:.4f}, R²={gnn_lstm_metrics['overall_r2']:.4f}")
    if xgb_metrics:
        avg_mae = np.mean([m["mae"] for m in xgb_metrics.values()])
        avg_r2 = np.mean([m["r2"] for m in xgb_metrics.values()])
        print(f"  XGBoost Baseline: MAE={avg_mae:.4f}, R²={avg_r2:.4f}")

    print(f"\n✅ Training complete! Artifacts saved to {ARTIFACTS_DIR}")
    print(f"  View MLflow: mlflow ui --backend-store-uri {MLFLOW_TRACKING_URI}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-ingestion", action="store_true")
    parser.add_argument("--seq-length", type=int, default=168)
    args = parser.parse_args()

    run_training_pipeline(
        skip_ingestion=args.skip_ingestion,
        seq_length=args.seq_length,
    )
