"""
api.py — FastAPI REST API for Nordic Energy Price Forecasts.

Endpoints:
  GET  /health              — Model health check
  GET  /predictions         — Latest predictions for all zones
  GET  /predictions/{zone}  — Latest prediction for a specific zone
  POST /predict             — Trigger fresh prediction
  GET  /metrics             — Model performance metrics
  GET  /drift               — Latest drift detection results
  GET  /zones               — List all zones with metadata

Run: uvicorn src.api:app --host 0.0.0.0 --port 8000 --reload
"""

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional, List
import pandas as pd

from configs.settings import ZONE_LIST, ZONES
from src.database import init_database, run_query
from src.predict import predict_next_hour, predict_xgboost, get_latest_predictions
from src.monitor import detect_drift, get_model_health

app = FastAPI(
    title="Nordic Energy Price Forecast API (V2)",
    description="GNN + Transformer forecasting across 12 Nordic bidding zones",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Startup ───────────────────────────────────────────────────────

@app.on_event("startup")
async def startup():
    init_database()


# ── Models ────────────────────────────────────────────────────────

class PredictionResponse(BaseModel):
    hour_utc: str
    price_zone: str
    predicted_price_eur: float
    model_type: Optional[str] = None


class HealthResponse(BaseModel):
    status: str
    drift_detected: int
    total_predictions: int
    last_prediction: Optional[str] = None


class ZoneInfo(BaseModel):
    zone_id: str
    name: str
    country: str
    city: str
    lat: float
    lon: float


# ── Endpoints ─────────────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Model health status and drift summary."""
    health = get_model_health()
    return HealthResponse(
        status="healthy" if health["drift_detected"] == 0 else "drift_warning",
        drift_detected=health["drift_detected"],
        total_predictions=health["total_predictions"],
        last_prediction=health["last_prediction"],
    )


@app.get("/zones", response_model=List[ZoneInfo])
async def list_zones():
    """List all 12 Nordic bidding zones with metadata."""
    return [
        ZoneInfo(zone_id=z, name=info["name"], country=info["country"],
                 city=info["city"], lat=info["lat"], lon=info["lon"])
        for z, info in ZONES.items()
    ]


@app.get("/predictions", response_model=List[PredictionResponse])
async def get_predictions(
    model_type: Optional[str] = Query(None, description="Filter by model type"),
    limit: int = Query(13, ge=1, le=100),
):
    """Get latest predictions from the database."""
    df = get_latest_predictions(model_type=model_type, limit=limit)
    if df.empty:
        raise HTTPException(status_code=404, detail="No predictions found. Run /predict first.")
    return [
        PredictionResponse(
            hour_utc=row["hour_utc"],
            price_zone=row["price_zone"],
            predicted_price_eur=row["predicted_price_eur"],
            model_type=row.get("model_type"),
        )
        for _, row in df.iterrows()
    ]


@app.get("/predictions/{zone}", response_model=PredictionResponse)
async def get_zone_prediction(zone: str):
    """Get latest prediction for a specific zone."""
    zone = zone.upper()
    if zone not in ZONE_LIST:
        raise HTTPException(status_code=400, detail=f"Invalid zone. Valid: {ZONE_LIST}")
    df = get_latest_predictions(limit=100)
    zone_df = df[df["price_zone"] == zone]
    if zone_df.empty:
        raise HTTPException(status_code=404, detail=f"No predictions for {zone}")
    row = zone_df.iloc[0]
    return PredictionResponse(
        hour_utc=row["hour_utc"],
        price_zone=row["price_zone"],
        predicted_price_eur=row["predicted_price_eur"],
        model_type=row.get("model_type"),
    )


@app.post("/predict")
async def trigger_prediction(
    model_type: str = Query("gnn_transformer", description="gnn_transformer, gnn_lstm, or xgboost"),
):
    """Trigger fresh prediction run."""
    try:
        if model_type == "xgboost":
            df = predict_xgboost()
        else:
            df = predict_next_hour(model_name=model_type)

        if df.empty:
            raise HTTPException(status_code=500, detail="Prediction failed — is a model trained?")

        return {
            "status": "success",
            "predictions": len(df),
            "model_type": model_type,
            "zones": df["price_zone"].tolist(),
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/metrics")
async def get_metrics():
    """Get latest model performance metrics."""
    df = run_query("SELECT * FROM model_metrics ORDER BY trained_at DESC LIMIT 10")
    if df.empty:
        raise HTTPException(status_code=404, detail="No metrics found. Train a model first.")
    return df.to_dict("records")


@app.get("/drift")
async def get_drift():
    """Get latest drift detection results."""
    df = run_query(
        "SELECT * FROM drift_logs ORDER BY checked_at DESC LIMIT 100"
    )
    if df.empty:
        return {"status": "no_data", "message": "Run drift detection first"}

    drifted = df[df["drift_detected"] == 1]
    return {
        "total_checks": len(df),
        "drifted": len(drifted),
        "drifted_features": drifted[["price_zone", "feature_name", "ks_statistic", "p_value"]].to_dict("records"),
        "status": "warning" if len(drifted) > 0 else "ok",
    }


@app.get("/data/stats")
async def data_stats():
    """Database summary statistics."""
    prices = run_query("SELECT COUNT(*) as n, COUNT(DISTINCT price_zone) as zones, MIN(hour_utc) as start, MAX(hour_utc) as end FROM spot_prices")
    weather = run_query("SELECT COUNT(*) as n FROM weather_data")
    flows = run_query("SELECT COUNT(*) as n FROM cross_border_flows")
    preds = run_query("SELECT COUNT(*) as n FROM predictions")

    return {
        "prices": {"rows": int(prices["n"].iloc[0]), "zones": int(prices["zones"].iloc[0]),
                    "start": str(prices["start"].iloc[0]), "end": str(prices["end"].iloc[0])},
        "weather": {"rows": int(weather["n"].iloc[0])},
        "flows": {"rows": int(flows["n"].iloc[0])},
        "predictions": {"rows": int(preds["n"].iloc[0])},
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
