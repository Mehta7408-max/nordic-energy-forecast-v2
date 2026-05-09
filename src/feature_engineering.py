"""
feature_engineering.py — Build features for all 12 zones + graph structure.

Creates:
1. Per-zone node features: time, lags, rolling stats, weather, hydro
2. Edge features: cross-border flow values
3. Graph snapshots: one graph per hour with all nodes and edges

Output format compatible with PyTorch Geometric Data objects.
"""

import pandas as pd
import numpy as np
from typing import Tuple, Optional, Dict, List

from configs.settings import (
    ZONES, ZONE_LIST, INTERCONNECTORS,
    LAG_HOURS, ROLLING_WINDOWS,
)
from src.database import run_query


# ── Zone index mapping (for graph node ordering) ──────────────────
ZONE_TO_IDX = {z: i for i, z in enumerate(ZONE_LIST)}
IDX_TO_ZONE = {i: z for z, i in ZONE_TO_IDX.items()}
NUM_ZONES = len(ZONE_LIST)


def load_all_data() -> Dict[str, pd.DataFrame]:
    """Load all raw data from database, organized by table."""
    print("  📂 Loading data from database...")

    prices = run_query(
        "SELECT hour_utc, price_zone, price_eur FROM spot_prices ORDER BY hour_utc"
    )
    weather = run_query(
        "SELECT hour_utc, price_zone, temperature_c, wind_speed_ms, "
        "cloud_cover_pct, humidity_pct FROM weather_data ORDER BY hour_utc"
    )
    flows = run_query(
        "SELECT hour_utc, zone_from, zone_to, flow_mw FROM cross_border_flows ORDER BY hour_utc"
    )
    hydro = run_query(
        "SELECT week_start, zone, level_pct FROM hydro_reservoir ORDER BY week_start"
    )

    for name, df in [("prices", prices), ("weather", weather), ("flows", flows), ("hydro", hydro)]:
        print(f"    {name}: {len(df)} rows")

    return {"prices": prices, "weather": weather, "flows": flows, "hydro": hydro}


def build_zone_features(data: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """
    Build per-zone feature matrix.

    For each (hour_utc, zone), creates:
    - Time features: hour, day_of_week, month, is_weekend
    - Price lags: t-1, t-2, t-24, t-48, t-168
    - Rolling stats: mean/std over 6h, 24h, 168h windows
    - Weather: temperature, wind, cloud, humidity
    - Hydro: reservoir level (Norwegian zones, forward-filled to hourly)

    Returns:
        DataFrame indexed by (hour_utc, price_zone) with all features.
    """
    print("\n🔧 Building per-zone features...")
    prices = data["prices"].copy()
    weather = data["weather"].copy()
    hydro = data["hydro"].copy()

    if prices.empty:
        print("  ❌ No price data available!")
        return pd.DataFrame()

    prices["hour_utc"] = pd.to_datetime(prices["hour_utc"])
    all_zone_dfs = []

    for zone in ZONE_LIST:
        zone_prices = prices[prices["price_zone"] == zone].copy()
        if zone_prices.empty:
            print(f"  ⚠️  No price data for {zone}, skipping")
            continue

        zone_prices = zone_prices.sort_values("hour_utc").set_index("hour_utc")
        zone_prices = zone_prices[~zone_prices.index.duplicated(keep="first")]

        df = pd.DataFrame(index=zone_prices.index)
        df["price_zone"] = zone
        df["price_eur"] = zone_prices["price_eur"]

        # ── Time features ──
        df["hour"] = df.index.hour
        df["day_of_week"] = df.index.dayofweek
        df["month"] = df.index.month
        df["is_weekend"] = (df.index.dayofweek >= 5).astype(int)

        # ── Lag features ──
        for lag in LAG_HOURS:
            df[f"price_lag_{lag}h"] = df["price_eur"].shift(lag)

        # ── Rolling features ──
        for w in ROLLING_WINDOWS:
            df[f"price_roll_{w}h_mean"] = df["price_eur"].rolling(w).mean()
            df[f"price_roll_{w}h_std"] = df["price_eur"].rolling(w).std()

        # ── Weather features ──
        if not weather.empty:
            weather_copy = weather.copy()
            weather_copy["hour_utc"] = pd.to_datetime(weather_copy["hour_utc"])
            zone_weather = weather_copy[weather_copy["price_zone"] == zone].copy()
            if not zone_weather.empty:
                zone_weather = zone_weather.set_index("hour_utc")
                zone_weather = zone_weather[~zone_weather.index.duplicated(keep="first")]
                for col in ["temperature_c", "wind_speed_ms", "cloud_cover_pct", "humidity_pct"]:
                    if col in zone_weather.columns:
                        df[col] = zone_weather[col].reindex(df.index).ffill().bfill()

        # Fill missing weather with defaults
        weather_defaults = {
            "temperature_c": 10.0, "wind_speed_ms": 5.0,
            "cloud_cover_pct": 50.0, "humidity_pct": 70.0,
        }
        for col, default in weather_defaults.items():
            if col not in df.columns:
                df[col] = default
            else:
                df[col] = df[col].fillna(default)

        # ── Hydro features (Norwegian zones only) ──
        df["hydro_level_pct"] = 50.0  # default
        if zone.startswith("NO") and not hydro.empty:
            zone_hydro = hydro[hydro["zone"] == zone].copy()
            if not zone_hydro.empty:
                zone_hydro["week_start"] = pd.to_datetime(zone_hydro["week_start"])
                zone_hydro = zone_hydro.set_index("week_start").sort_index()
                # Forward-fill weekly to hourly
                hydro_hourly = zone_hydro["level_pct"].resample("h").ffill()
                df["hydro_level_pct"] = hydro_hourly.reindex(df.index).ffill().bfill().fillna(50.0)

        df = df.reset_index()
        all_zone_dfs.append(df)

    if not all_zone_dfs:
        return pd.DataFrame()

    result = pd.concat(all_zone_dfs, ignore_index=True)

    # Drop rows with NaN from lag features
    lag_cols = [f"price_lag_{lag}h" for lag in LAG_HOURS]
    roll_cols = [f"price_roll_{w}h_{stat}" for w in ROLLING_WINDOWS for stat in ["mean", "std"]]
    result = result.dropna(subset=lag_cols + roll_cols).reset_index(drop=True)

    print(f"  ✅ Built features: {len(result)} rows, {len(get_node_feature_columns())} node features")
    return result


def get_node_feature_columns() -> List[str]:
    """Return the list of node feature columns (excluding target and identifiers)."""
    cols = ["hour", "day_of_week", "month", "is_weekend"]
    cols += [f"price_lag_{lag}h" for lag in LAG_HOURS]
    cols += [f"price_roll_{w}h_{stat}" for w in ROLLING_WINDOWS for stat in ["mean", "std"]]
    cols += ["temperature_c", "wind_speed_ms", "cloud_cover_pct", "humidity_pct"]
    cols += ["hydro_level_pct"]
    return cols


def build_edge_index() -> np.ndarray:
    """
    Build the graph edge index from the interconnector topology.

    Returns:
        numpy array of shape (2, num_edges) — each column is (source, target).
        Edges are BIDIRECTIONAL (both directions included).
    """
    edges = []
    for zone_a, zone_b in INTERCONNECTORS:
        if zone_a in ZONE_TO_IDX and zone_b in ZONE_TO_IDX:
            i, j = ZONE_TO_IDX[zone_a], ZONE_TO_IDX[zone_b]
            edges.append([i, j])
            edges.append([j, i])  # bidirectional

    edge_index = np.array(edges, dtype=np.int64).T  # shape: (2, num_edges*2)
    print(f"  🔗 Edge index: {edge_index.shape[1]} directed edges ({len(INTERCONNECTORS)} interconnectors)")
    return edge_index


def build_edge_features(data: Dict[str, pd.DataFrame], hour_utc: str) -> np.ndarray:
    """
    Build edge features for a specific hour.

    For each edge (interconnector), the feature is the flow in MW.
    Returns array of shape (num_edges*2, 1).
    """
    flows = data.get("flows", pd.DataFrame())
    num_edges = len(INTERCONNECTORS) * 2  # bidirectional

    if flows.empty:
        return np.zeros((num_edges, 1), dtype=np.float32)

    hour_flows = flows[flows["hour_utc"] == hour_utc]

    # Build lookup
    flow_lookup = {}
    for _, row in hour_flows.iterrows():
        key = (row["zone_from"], row["zone_to"])
        flow_lookup[key] = row["flow_mw"]

    features = []
    for zone_a, zone_b in INTERCONNECTORS:
        fwd = flow_lookup.get((zone_a, zone_b), 0.0)
        rev = flow_lookup.get((zone_b, zone_a), -fwd)  # reverse = negative
        features.append([fwd])
        features.append([rev])

    return np.array(features, dtype=np.float32)


def build_graph_snapshot(
    zone_features: pd.DataFrame,
    hour_utc: str,
    data: Dict[str, pd.DataFrame],
) -> Optional[dict]:
    """
    Build a single graph snapshot for one hour.

    Returns dict with:
    - node_features: (num_zones, num_node_features) array
    - edge_index: (2, num_edges) array
    - edge_features: (num_edges, 1) array
    - targets: (num_zones,) array of prices
    - hour_utc: timestamp string
    - zone_mask: which zones have data
    """
    hour_data = zone_features[zone_features["hour_utc"] == hour_utc]

    if len(hour_data) < 2:  # need at least 2 zones
        return None

    feature_cols = get_node_feature_columns()
    node_features = np.zeros((NUM_ZONES, len(feature_cols)), dtype=np.float32)
    targets = np.full(NUM_ZONES, np.nan, dtype=np.float32)
    zone_mask = np.zeros(NUM_ZONES, dtype=bool)

    for _, row in hour_data.iterrows():
        zone = row["price_zone"]
        if zone in ZONE_TO_IDX:
            idx = ZONE_TO_IDX[zone]
            node_features[idx] = row[feature_cols].values.astype(np.float32)
            targets[idx] = row["price_eur"]
            zone_mask[idx] = True

    # Fill missing zones with mean of available zones
    if zone_mask.any():
        mean_features = node_features[zone_mask].mean(axis=0)
        mean_target = np.nanmean(targets[zone_mask])
        for i in range(NUM_ZONES):
            if not zone_mask[i]:
                node_features[i] = mean_features
                targets[i] = mean_target
                zone_mask[i] = True  # now filled

    edge_index = build_edge_index()
    edge_features = build_edge_features(data, hour_utc)

    return {
        "node_features": node_features,
        "edge_index": edge_index,
        "edge_features": edge_features,
        "targets": targets,
        "hour_utc": hour_utc,
        "zone_mask": zone_mask,
    }


def build_all_graph_snapshots(
    zone_features: pd.DataFrame,
    data: Dict[str, pd.DataFrame],
    max_snapshots: Optional[int] = None,
) -> List[dict]:
    """Build graph snapshots for all available hours."""
    print("\n📸 Building graph snapshots...")

    unique_hours = sorted(zone_features["hour_utc"].unique())
    if max_snapshots:
        unique_hours = unique_hours[-max_snapshots:]

    snapshots = []
    for h in unique_hours:
        h_str = str(h)
        snap = build_graph_snapshot(zone_features, h_str, data)
        if snap is not None:
            snapshots.append(snap)

    print(f"  ✅ Built {len(snapshots)} graph snapshots")
    return snapshots


if __name__ == "__main__":
    data = load_all_data()
    zone_features = build_zone_features(data)
    if not zone_features.empty:
        print(f"\nFeature columns ({len(get_node_feature_columns())}):")
        for c in get_node_feature_columns():
            print(f"  - {c}")

        # Build a few snapshots as test
        snapshots = build_all_graph_snapshots(zone_features, data, max_snapshots=10)
        if snapshots:
            s = snapshots[0]
            print(f"\nSample snapshot:")
            print(f"  Node features shape: {s['node_features'].shape}")
            print(f"  Edge index shape: {s['edge_index'].shape}")
            print(f"  Edge features shape: {s['edge_features'].shape}")
            print(f"  Targets shape: {s['targets'].shape}")
