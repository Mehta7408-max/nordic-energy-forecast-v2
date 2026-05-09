"""
data_ingestion.py — Fetch data for all 12 Nordic zones.

Sources:
1. Energy-Charts API  → spot prices (all zones, free, no auth)
2. Open-Meteo API     → weather per zone (free, no auth)
3. ENTSO-E API        → cross-border flows (free, needs registration)
4. NVE API            → Norwegian hydro reservoir (free, public)

Run: python -m src.data_ingestion
"""

import requests
import pandas as pd
import numpy as np
from datetime import datetime, timedelta, timezone
from typing import Optional

from configs.settings import (
    ZONES, ZONE_LIST, INTERCONNECTORS,
    ENERGY_CHARTS_API, OPENMETEO_ARCHIVE_API, OPENMETEO_FORECAST_API,
    WEATHER_VARIABLES, HISTORICAL_DAYS, ENTSOE_API_KEY,
)
from src.database import init_database, bulk_insert, get_connection


# ── 1. Spot Prices (Energy-Charts API) ─────────────────────────────

def fetch_all_prices(days_back: int = HISTORICAL_DAYS) -> pd.DataFrame:
    """Fetch spot prices for all 12 Nordic zones from Energy-Charts."""
    now = datetime.now(timezone.utc)
    start = (now - timedelta(days=days_back)).strftime("%Y-%m-%dT00:00Z")
    end = now.strftime("%Y-%m-%dT23:59Z")

    all_records = []

    for zone in ZONE_LIST:
        print(f"  📡 Fetching prices for {zone}...")
        try:
            resp = requests.get(
                ENERGY_CHARTS_API,
                params={"bzn": zone, "start": start, "end": end},
                timeout=60,
            )
            resp.raise_for_status()
            data = resp.json()

            timestamps = data.get("unix_seconds", [])
            prices = data.get("price", [])

            if not timestamps:
                print(f"    ⚠️  No data for {zone}")
                continue

            for ts, price_eur_mwh in zip(timestamps, prices):
                if price_eur_mwh is None:
                    continue
                dt_utc = datetime.fromtimestamp(ts, tz=timezone.utc)
                # Simple local time offset
                country = ZONES[zone]["country"]
                offset = _get_utc_offset(dt_utc, country)
                dt_local = dt_utc + timedelta(hours=offset)

                all_records.append({
                    "hour_utc": dt_utc.strftime("%Y-%m-%d %H:%M:%S"),
                    "hour_local": dt_local.strftime("%Y-%m-%d %H:%M:%S"),
                    "price_zone": zone,
                    "price_eur": round(price_eur_mwh / 1000.0, 6),  # EUR/MWh → EUR/kWh
                })

            print(f"    ✅ {len(timestamps)} records for {zone}")

        except Exception as e:
            print(f"    ❌ Failed for {zone}: {e}")

    df = pd.DataFrame(all_records)
    if not df.empty:
        df = df.sort_values(["price_zone", "hour_utc"]).reset_index(drop=True)
    print(f"  📊 Total price records: {len(df)}")
    return df


def _get_utc_offset(dt: datetime, country: str) -> int:
    """Simple UTC offset (CET/CEST for DK/NO/SE, EET/EEST for FI)."""
    summer = 3 <= dt.month <= 10
    if country == "FI":
        return 3 if summer else 2
    else:  # DK, NO, SE
        return 2 if summer else 1


# ── 2. Weather Data (Open-Meteo) ──────────────────────────────────

def fetch_all_weather(days_back: int = HISTORICAL_DAYS) -> pd.DataFrame:
    """Fetch weather data for each zone's representative city."""
    now = datetime.now(timezone.utc)
    start_date = (now - timedelta(days=days_back)).strftime("%Y-%m-%d")
    end_date = now.strftime("%Y-%m-%d")
    archive_cutoff = (now - timedelta(days=5)).strftime("%Y-%m-%d")

    all_records = []

    for zone, info in ZONES.items():
        print(f"  🌤️  Fetching weather for {zone} ({info['city']})...")
        try:
            dfs = []

            # Archive API for older data
            if start_date < archive_cutoff:
                archive_end = min(end_date, archive_cutoff)
                resp = requests.get(OPENMETEO_ARCHIVE_API, params={
                    "latitude": info["lat"], "longitude": info["lon"],
                    "hourly": WEATHER_VARIABLES,
                    "start_date": start_date, "end_date": archive_end,
                    "timezone": "UTC",
                }, timeout=60)
                resp.raise_for_status()
                h = resp.json()["hourly"]
                dfs.append(_parse_weather_response(h, zone))

            # Forecast API for recent + future
            if end_date >= archive_cutoff:
                resp = requests.get(OPENMETEO_FORECAST_API, params={
                    "latitude": info["lat"], "longitude": info["lon"],
                    "hourly": WEATHER_VARIABLES,
                    "past_days": 5, "forecast_days": 2,
                    "timezone": "UTC",
                }, timeout=60)
                resp.raise_for_status()
                h = resp.json()["hourly"]
                dfs.append(_parse_weather_response(h, zone))

            if dfs:
                zone_df = pd.concat(dfs, ignore_index=True)
                zone_df = zone_df.drop_duplicates(subset=["hour_utc", "price_zone"])
                all_records.append(zone_df)
                print(f"    ✅ {len(zone_df)} weather records for {zone}")

        except Exception as e:
            print(f"    ❌ Weather failed for {zone}: {e}")

    if all_records:
        df = pd.concat(all_records, ignore_index=True)
        df = df.sort_values(["price_zone", "hour_utc"]).reset_index(drop=True)
    else:
        df = pd.DataFrame()

    print(f"  📊 Total weather records: {len(df)}")
    return df


def _parse_weather_response(hourly: dict, zone: str) -> pd.DataFrame:
    return pd.DataFrame({
        "hour_utc": hourly["time"],
        "price_zone": zone,
        "temperature_c": hourly.get("temperature_2m"),
        "wind_speed_ms": hourly.get("wind_speed_10m"),
        "wind_direction_deg": hourly.get("wind_direction_10m"),
        "cloud_cover_pct": hourly.get("cloud_cover"),
        "humidity_pct": hourly.get("relative_humidity_2m"),
    })


# ── 3. Cross-Border Flows (ENTSO-E — placeholder) ─────────────────

def fetch_cross_border_flows(days_back: int = 30) -> pd.DataFrame:
    """
    Fetch cross-border flows from ENTSO-E Transparency Platform.

    IMPORTANT: Requires ENTSOE_API_KEY. Register free at:
    https://transparency.entsoe.eu/

    For now, this generates synthetic flow data for development/testing.
    Replace with real ENTSO-E API calls when you have the key.
    """
    if ENTSOE_API_KEY:
        print("  📡 ENTSO-E API key found — implement real fetching here")
        # TODO: Use entsoe-py library or direct REST calls
        # from entsoe import EntsoePandasClient
        # client = EntsoePandasClient(api_key=ENTSOE_API_KEY)
        # ...
        return _generate_synthetic_flows(days_back)
    else:
        print("  ⚠️  No ENTSO-E API key — using synthetic flow data for development")
        return _generate_synthetic_flows(days_back)


def _generate_synthetic_flows(days_back: int) -> pd.DataFrame:
    """Generate realistic synthetic cross-border flows for development."""
    np.random.seed(42)
    hours = pd.date_range(
        end=datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0),
        periods=days_back * 24, freq="h",
    )

    records = []
    for zone_a, zone_b in INTERCONNECTORS:
        for h in hours:
            # Synthetic flow: random with daily pattern
            base_flow = np.random.normal(0, 500)  # MW, can be negative (reverse flow)
            daily_pattern = 200 * np.sin(2 * np.pi * h.hour / 24)
            flow = base_flow + daily_pattern
            records.append({
                "hour_utc": h.strftime("%Y-%m-%d %H:%M:%S"),
                "zone_from": zone_a,
                "zone_to": zone_b,
                "flow_mw": round(flow, 1),
            })

    df = pd.DataFrame(records)
    print(f"  📊 Generated {len(df)} synthetic flow records for {len(INTERCONNECTORS)} interconnectors")
    return df


# ── 4. Norwegian Hydro Reservoir (NVE — placeholder) ──────────────

def fetch_hydro_data() -> pd.DataFrame:
    """
    Fetch Norwegian hydro reservoir levels from NVE.

    NVE Magasinstatistikk: https://www.nve.no/energi/analyser-og-statistikk/magasinstatistikk/
    Data is weekly. For now, generates synthetic data.
    """
    print("  💧 Generating synthetic hydro reservoir data...")
    np.random.seed(42)

    weeks = pd.date_range(end=datetime.now(), periods=52, freq="W-MON")
    norway_zones = ["NO1", "NO2", "NO3", "NO4", "NO5"]
    records = []

    for zone in norway_zones:
        for i, w in enumerate(weeks):
            # Seasonal pattern: full in autumn, low in spring
            seasonal = 50 + 30 * np.cos(2 * np.pi * (w.month - 10) / 12)
            noise = np.random.normal(0, 5)
            level = np.clip(seasonal + noise, 5, 98)
            records.append({
                "week_start": w.strftime("%Y-%m-%d"),
                "zone": zone,
                "level_pct": round(level, 1),
            })

    df = pd.DataFrame(records)
    print(f"  📊 Generated {len(df)} hydro records for {len(norway_zones)} zones")
    return df


# ── Main Ingestion Pipeline ───────────────────────────────────────

def run_ingestion(days_back: int = HISTORICAL_DAYS):
    """Run full data ingestion for all sources."""
    print("\n" + "=" * 60)
    print("🔄 NORDIC DATA INGESTION PIPELINE")
    print("=" * 60)

    init_database()

    # 1. Prices
    print("\n📋 Step 1/4: Fetching spot prices (all 12 zones)...")
    prices_df = fetch_all_prices(days_back)
    if not prices_df.empty:
        n = bulk_insert("spot_prices", prices_df)
        print(f"  💾 Stored {n} price records")

    # 2. Weather
    print("\n📋 Step 2/4: Fetching weather data (13 locations)...")
    weather_df = fetch_all_weather(days_back)
    if not weather_df.empty:
        n = bulk_insert("weather_data", weather_df)
        print(f"  💾 Stored {n} weather records")

    # 3. Cross-border flows
    print("\n📋 Step 3/4: Fetching cross-border flows...")
    flows_df = fetch_cross_border_flows(min(days_back, 30))
    if not flows_df.empty:
        n = bulk_insert("cross_border_flows", flows_df)
        print(f"  💾 Stored {n} flow records")

    # 4. Hydro
    print("\n📋 Step 4/4: Fetching hydro reservoir data...")
    hydro_df = fetch_hydro_data()
    if not hydro_df.empty:
        n = bulk_insert("hydro_reservoir", hydro_df)
        print(f"  💾 Stored {n} hydro records")

    print("\n✅ Ingestion complete!")
    return prices_df


if __name__ == "__main__":
    run_ingestion()
