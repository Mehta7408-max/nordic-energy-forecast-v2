# ⚡ Nordic Energy Price Forecast V2

**GNN + Transformer Multi-Zone Pipeline** — forecasts hourly electricity prices for all 12 Nordic bidding zones (DK1, DK2, NO1-NO5, SE1-SE4, FI) using a Knowledge Graph → GNN → Transformer architecture.

## Architecture

```
Knowledge Graph  →  GNN (spatial)  →  Transformer (temporal)  →  Forecast
   12 zones          GATv2Conv          self-attention             MLP
   44 edges          message passing    causal mask                13 outputs
```

**Why this architecture?** A regular LSTM treats each zone independently. The GNN explicitly models cross-border interconnector effects (Norwegian hydro shortage → Danish price spike), directly answering the research question.

## Project Structure

```
nordic-energy-forecast-v2/
├── configs/settings.py          # Zones, hyperparameters, API endpoints
├── src/
│   ├── database.py              # SQLite — 7 tables
│   ├── data_ingestion.py        # Fetch prices, weather, flows, hydro
│   ├── feature_engineering.py   # Build node/edge features
│   ├── knowledge_graph.py       # Nordic grid ontology
│   ├── dataset.py               # PyTorch Dataset
│   ├── model.py                 # GNN + Transformer + Forecast Head
│   ├── train.py                 # Training + MLflow + XGBoost baseline
│   ├── predict.py               # Inference
│   ├── monitor.py               # KS-test drift detection
│   ├── api.py                   # FastAPI REST API
│   └── dashboard.py             # Streamlit dashboard
├── tests/                       # pytest suite
├── run_pipeline.py              # Master runner
├── requirements.txt
├── Dockerfile
└── docker-compose.yml
```

## Setup

### 1. Clone and install

```bash
cd nordic-energy-forecast-v2
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

# Install PyTorch (CPU-only — faster install, fine for this size)
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

### 2. Optional — install PyTorch Geometric

For better GNN performance (uses GATv2Conv attention). Falls back to a simple GNN if not installed.

```bash
pip install torch_geometric
```

### 3. Set up environment

```bash
cp .env.example .env
# Edit .env to add your ENTSO-E API key (optional — register at https://transparency.entsoe.eu)
# Without it, synthetic flow data is generated for development.
```

### 4. Verify installation

```bash
# Test knowledge graph (should print 12 zones, ~80+ edges)
python -m src.knowledge_graph

# Test model instantiation
python -m src.model

# Run unit tests
pip install pytest
pytest tests/ -v
```

## Running the Pipeline

### Option A — Full pipeline (one command)

```bash
python run_pipeline.py --step all
```

This runs: ingest → train → predict → monitor (takes ~10-30 minutes depending on hardware).

### Option B — Step by step (recommended first time)

#### Step 1: Fetch data (~2-5 min)

```bash
python -m src.data_ingestion
```

Downloads from Energy-Charts (prices), Open-Meteo (weather), generates synthetic flows + hydro. Stores in `data/nordic_energy.db`.

#### Step 2: Train models (~5-30 min)

```bash
python -m src.train --skip-ingestion
```

Trains three models:
- **GNN + Transformer** (main — saved as `artifacts/best_gnn_transformer.pt`)
- **GNN + LSTM** (comparison)
- **XGBoost per-zone** (baseline from V1)

All tracked with MLflow. Per-zone metrics printed at the end.

For faster testing with shorter sequences:
```bash
python -m src.train --skip-ingestion --seq-length 24
```

#### Step 3: Generate predictions

```bash
python -m src.predict
```

Predicts the next hour's prices for all 12 zones, stores in DB.

#### Step 4: Run drift detection

```bash
python -m src.monitor
```

KS-test on each feature per zone vs reference window.

### Option C — Run services

#### REST API (FastAPI)

```bash
uvicorn src.api:app --reload --host 0.0.0.0 --port 8000
```

Visit `http://localhost:8000/docs` for interactive Swagger UI. Endpoints:
- `GET /health` — health check
- `GET /zones` — list 12 zones
- `GET /predictions` — latest predictions
- `GET /predictions/{zone}` — specific zone
- `POST /predict?model_type=gnn_transformer` — trigger fresh prediction
- `GET /metrics` — model performance
- `GET /drift` — drift status

#### Streamlit Dashboard

```bash
streamlit run src/dashboard.py
```

Visit `http://localhost:8501`. Pages: Dashboard, Zone Map, Price History, Model Comparison, Drift Monitor, Data Explorer.

#### MLflow UI

```bash
mlflow ui --backend-store-uri sqlite:///artifacts/mlflow.db
```

Visit `http://localhost:5000` to see all training runs.

## Docker Deployment

```bash
# Build and run all services
docker-compose up --build

# Services:
# - pipeline (one-shot)        : ingest + train + predict
# - api      → http://localhost:8000
# - dashboard→ http://localhost:8501
# - mlflow   → http://localhost:5000
```

## Implementation Steps (for first run)

1. **Set up environment** (`venv`, install deps) — 5 min
2. **Run `python -m src.data_ingestion`** — verify 12 zones × ~2160 hours of price data ingested
3. **Run `python -m src.train --skip-ingestion --seq-length 24`** to verify training works on a small sequence
4. **Inspect MLflow** to compare GNN+Transformer vs LSTM vs XGBoost
5. **Re-train with full sequence**: `python -m src.train --skip-ingestion` (uses `seq_length=168` = 1 week)
6. **Run predictions**: `python -m src.predict`
7. **Launch dashboard**: `streamlit run src/dashboard.py`
8. **Schedule hourly**: cron job calling `python -m src.predict` every hour
9. **Schedule daily**: cron job calling `python -m src.monitor` for drift detection
10. **Deploy**: `docker-compose up -d`

## Expected Performance

With 90 days of data (synthetic flows/hydro):
- **GNN + Transformer**: MAE ~0.01-0.02 EUR/kWh, R² ~0.85-0.95
- **GNN + LSTM**: similar, slightly worse temporal patterns
- **XGBoost baseline**: per-zone R² ~0.92-0.96 (similar to V1)

The DL models should match or beat XGBoost on cross-border-coupled zones (DK1, DK2, SE3, SE4) due to the GNN capturing spatial dependencies.

## Troubleshooting

**"No price data for zone X"** — Energy-Charts may rate-limit. Wait 1 minute, retry.

**"Not enough snapshots"** — Need at least `seq_length + 50` hours of data. Run `data_ingestion` with more days, or reduce `--seq-length`.

**`torch_geometric` not installed** — Pipeline auto-falls back to a simple GNN. For best results, install: `pip install torch_geometric`.

**Out of memory during training** — Reduce `batch_size` in `configs/settings.py` (default 32 → try 8 or 16).

**ENTSO-E real flows** — Without an API key, synthetic flows are used. Register free at transparency.entsoe.eu and add `ENTSOE_API_KEY` to `.env`. Then implement real fetching in `data_ingestion.py:fetch_cross_border_flows`.

## Research Notes

This V2 extends V1 (single-zone Danish XGBoost forecasting, R²=0.96) with:
- 12 zones instead of 1
- Knowledge graph + GNN for spatial dependencies
- Transformer for temporal patterns
- Cross-border flow features as edge attributes
- Per-zone + overall performance metrics

The architecture choice is justified by the research question: **how do cross-border interconnector flows affect price forecasting accuracy?** Only a GNN-based approach can explicitly model these spatial relationships.
