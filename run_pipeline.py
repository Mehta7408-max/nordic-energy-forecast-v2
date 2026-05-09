"""
run_pipeline.py — Master pipeline runner.

Orchestrates: Ingest → Features → Train → Predict → Monitor

Usage:
    python run_pipeline.py                  # Full pipeline
    python run_pipeline.py --step ingest    # Only data ingestion
    python run_pipeline.py --step train     # Only training (skip ingestion)
    python run_pipeline.py --step predict   # Only prediction
    python run_pipeline.py --step monitor   # Only drift detection
    python run_pipeline.py --step all       # Everything
"""

import argparse
import sys
import time
from datetime import datetime

from configs.settings import HISTORICAL_DAYS


def step_ingest(days_back):
    print("\n" + "=" * 60)
    print("📥 STEP 1: DATA INGESTION")
    print("=" * 60)
    from src.data_ingestion import run_ingestion
    run_ingestion(days_back=days_back)


def step_train(seq_length):
    print("\n" + "=" * 60)
    print("🧠 STEP 2: MODEL TRAINING")
    print("=" * 60)
    from src.train import run_training_pipeline
    run_training_pipeline(skip_ingestion=True, seq_length=seq_length)


def step_predict():
    print("\n" + "=" * 60)
    print("🔮 STEP 3: PREDICTION")
    print("=" * 60)
    from src.predict import predict_next_hour, predict_xgboost

    print("\n--- GNN+Transformer ---")
    gnn_preds = predict_next_hour(model_name="gnn_transformer")

    print("\n--- XGBoost Baseline ---")
    xgb_preds = predict_xgboost()


def step_monitor():
    print("\n" + "=" * 60)
    print("🔍 STEP 4: DRIFT MONITORING")
    print("=" * 60)
    from src.monitor import detect_drift, get_model_health

    detect_drift()
    health = get_model_health()
    print(f"\n🏥 Health Summary:")
    for k, v in health.items():
        print(f"  {k}: {v}")


def main():
    parser = argparse.ArgumentParser(description="Nordic Energy Forecast V2 Pipeline")
    parser.add_argument("--step", default="all",
                        choices=["all", "ingest", "train", "predict", "monitor"],
                        help="Which pipeline step to run")
    parser.add_argument("--days", type=int, default=HISTORICAL_DAYS,
                        help="Days of historical data to fetch")
    parser.add_argument("--seq-length", type=int, default=168,
                        help="Sequence length for temporal model (hours)")
    args = parser.parse_args()

    print("=" * 60)
    print("⚡ NORDIC ENERGY PRICE FORECAST V2")
    print(f"   GNN + Transformer Multi-Zone Pipeline")
    print(f"   Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 60)

    t0 = time.time()

    if args.step in ("all", "ingest"):
        step_ingest(args.days)

    if args.step in ("all", "train"):
        step_train(args.seq_length)

    if args.step in ("all", "predict"):
        step_predict()

    if args.step in ("all", "monitor"):
        step_monitor()

    elapsed = time.time() - t0
    print(f"\n✅ Pipeline complete in {elapsed:.1f}s")


if __name__ == "__main__":
    main()
