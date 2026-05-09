"""
settings.py — Central configuration for the Nordic multi-zone forecasting pipeline.

Defines:
- All 12 Nordic bidding zones and their properties
- Interconnector topology (which zones connect to which)
- Weather coordinates per zone
- API endpoints
- Model hyperparameters
- File paths
"""

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# ── Paths ──────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
DB_PATH = DATA_DIR / "nordic_energy.db"

DATA_DIR.mkdir(exist_ok=True)
ARTIFACTS_DIR.mkdir(exist_ok=True)

# ── API Keys ───────────────────────────────────────────────────────
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
ENTSOE_API_KEY = os.getenv("ENTSOE_API_KEY", "")  # Register at transparency.entsoe.eu

# ── All 12 Nordic Bidding Zones ────────────────────────────────────
# Each zone has: name, country, representative city, lat/lon for weather
ZONES = {
    "DK1": {"name": "West Denmark", "country": "DK", "city": "Aarhus",    "lat": 56.16, "lon": 10.20},
    "DK2": {"name": "East Denmark", "country": "DK", "city": "Copenhagen", "lat": 55.68, "lon": 12.57},
    "NO1": {"name": "Southeast Norway", "country": "NO", "city": "Oslo",      "lat": 59.91, "lon": 10.75},
    "NO2": {"name": "Southwest Norway", "country": "NO", "city": "Stavanger", "lat": 58.97, "lon": 5.73},
    "NO3": {"name": "Central Norway",   "country": "NO", "city": "Trondheim", "lat": 63.43, "lon": 10.40},
    "NO4": {"name": "North Norway",     "country": "NO", "city": "Tromsø",    "lat": 69.65, "lon": 18.96},
    "NO5": {"name": "West Norway",      "country": "NO", "city": "Bergen",    "lat": 60.39, "lon": 5.32},
    "SE1": {"name": "North Sweden",     "country": "SE", "city": "Luleå",     "lat": 65.58, "lon": 22.15},
    "SE2": {"name": "Central Sweden",   "country": "SE", "city": "Umeå",      "lat": 63.83, "lon": 20.26},
    "SE3": {"name": "South-Central Sweden", "country": "SE", "city": "Stockholm", "lat": 59.33, "lon": 18.07},
    "SE4": {"name": "South Sweden",     "country": "SE", "city": "Malmö",     "lat": 55.60, "lon": 13.00},
    "FI":  {"name": "Finland",          "country": "FI", "city": "Helsinki",   "lat": 60.17, "lon": 24.94},
}

ZONE_LIST = list(ZONES.keys())

# ── Nordic Interconnector Topology ─────────────────────────────────
# Each tuple = (zone_a, zone_b) representing a physical interconnector.
# This defines the EDGES in our knowledge graph.
# Source: ENTSO-E grid map / Nord Pool documentation
INTERCONNECTORS = [
    # Denmark internal
    ("DK1", "DK2"),
    # Denmark — Norway
    ("DK1", "NO2"),
    ("DK2", "NO1"),  # Skagerrak not direct but market-coupled
    # Denmark — Sweden
    ("DK1", "SE3"),
    ("DK2", "SE4"),
    # Norway internal
    ("NO1", "NO2"),
    ("NO1", "NO3"),
    ("NO1", "NO5"),
    ("NO2", "NO5"),
    ("NO3", "NO4"),
    ("NO3", "NO5"),
    # Norway — Sweden
    ("NO1", "SE3"),
    ("NO3", "SE2"),
    ("NO4", "SE1"),
    ("NO4", "SE2"),
    # Sweden internal
    ("SE1", "SE2"),
    ("SE2", "SE3"),
    ("SE3", "SE4"),
    # Sweden — Finland
    ("SE1", "FI"),
    ("SE3", "FI"),
    # Norway — Finland (via northern route)
    ("NO4", "FI"),
]

# ── Data Source APIs ───────────────────────────────────────────────
ENERGY_CHARTS_API = "https://api.energy-charts.info/price"
OPENMETEO_ARCHIVE_API = "https://archive-api.open-meteo.com/v1/archive"
OPENMETEO_FORECAST_API = "https://api.open-meteo.com/v1/forecast"

# ── Currency ───────────────────────────────────────────────────────
EUR_TO_DKK = 7.46
EUR_TO_NOK = 11.50   # approximate
EUR_TO_SEK = 11.20   # approximate

# ── Data Ingestion ─────────────────────────────────────────────────
HISTORICAL_DAYS = 90
WEATHER_VARIABLES = "temperature_2m,wind_speed_10m,wind_direction_10m,cloud_cover,relative_humidity_2m"

# ── Feature Engineering ────────────────────────────────────────────
LAG_HOURS = [1, 2, 24, 48, 168]       # 1h, 2h, 1d, 2d, 1w
ROLLING_WINDOWS = [6, 24, 168]         # 6h, 1d, 1w
FORECAST_HORIZON = 24                  # predict next 24 hours

# ── GNN Model Hyperparameters ──────────────────────────────────────
GNN_CONFIG = {
    "node_feature_dim": 22,    # per-zone features (will be calculated)
    "edge_feature_dim": 1,     # interconnector flow (or just binary)
    "gnn_hidden_dim": 64,      # GNN internal dimension
    "gnn_output_dim": 32,      # output per node after GNN
    "gnn_layers": 2,           # number of graph conv layers
    "dropout": 0.1,
}

# ── Temporal Model Hyperparameters ─────────────────────────────────
TEMPORAL_CONFIG = {
    "input_dim": 32,           # = gnn_output_dim (fed from GNN)
    "hidden_dim": 64,
    "num_heads": 4,            # for transformer attention
    "num_layers": 2,
    "dropout": 0.1,
    "seq_length": 168,         # 1 week of hourly history
}

# ── Training ───────────────────────────────────────────────────────
TRAINING_CONFIG = {
    "batch_size": 32,
    "learning_rate": 1e-3,
    "weight_decay": 1e-5,
    "epochs": 50,
    "patience": 10,            # early stopping
    "test_size": 0.2,
    "val_size": 0.1,
}

# ── XGBoost Baseline (for comparison) ─────────────────────────────
XGBOOST_PARAMS = {
    "n_estimators": 200,
    "max_depth": 6,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "random_state": 42,
}

# ── MLflow ─────────────────────────────────────────────────────────
MLFLOW_TRACKING_URI = f"sqlite:///{ARTIFACTS_DIR.resolve() / 'mlflow.db'}"
MLFLOW_EXPERIMENT_NAME = "nordic-energy-forecast-v2"

# ── Monitoring ─────────────────────────────────────────────────────
DRIFT_THRESHOLD = 0.05
