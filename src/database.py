"""
database.py — SQLite database setup for multi-zone Nordic pipeline.

Tables:
- spot_prices        : hourly prices for all 12 zones
- weather_data       : hourly weather per zone
- cross_border_flows : hourly MW flows between connected zones
- hydro_reservoir    : weekly Norwegian reservoir levels
- predictions        : model outputs
- model_metrics      : training run history
- drift_logs         : monitoring
"""

import sqlite3
import pandas as pd
from configs.settings import DB_PATH


def get_connection() -> sqlite3.Connection:
    conn = sqlite3.connect(str(DB_PATH))
    conn.execute("PRAGMA journal_mode=WAL")
    return conn


def init_database():
    conn = get_connection()
    c = conn.cursor()

    c.execute("""
        CREATE TABLE IF NOT EXISTS spot_prices (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            hour_utc TEXT NOT NULL,
            hour_local TEXT NOT NULL,
            price_zone TEXT NOT NULL,
            price_eur REAL NOT NULL,
            ingested_at TEXT DEFAULT CURRENT_TIMESTAMP,
            UNIQUE(hour_utc, price_zone)
        )
    """)

    c.execute("""
        CREATE TABLE IF NOT EXISTS weather_data (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            hour_utc TEXT NOT NULL,
            price_zone TEXT NOT NULL,
            temperature_c REAL,
            wind_speed_ms REAL,
            wind_direction_deg REAL,
            cloud_cover_pct REAL,
            humidity_pct REAL,
            ingested_at TEXT DEFAULT CURRENT_TIMESTAMP,
            UNIQUE(hour_utc, price_zone)
        )
    """)

    c.execute("""
        CREATE TABLE IF NOT EXISTS cross_border_flows (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            hour_utc TEXT NOT NULL,
            zone_from TEXT NOT NULL,
            zone_to TEXT NOT NULL,
            flow_mw REAL,
            ingested_at TEXT DEFAULT CURRENT_TIMESTAMP,
            UNIQUE(hour_utc, zone_from, zone_to)
        )
    """)

    c.execute("""
        CREATE TABLE IF NOT EXISTS hydro_reservoir (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            week_start TEXT NOT NULL,
            zone TEXT NOT NULL,
            level_pct REAL,
            ingested_at TEXT DEFAULT CURRENT_TIMESTAMP,
            UNIQUE(week_start, zone)
        )
    """)

    c.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            hour_utc TEXT NOT NULL,
            price_zone TEXT NOT NULL,
            predicted_price_eur REAL NOT NULL,
            model_type TEXT,
            model_version TEXT,
            predicted_at TEXT DEFAULT CURRENT_TIMESTAMP,
            UNIQUE(hour_utc, price_zone, model_type, predicted_at)
        )
    """)

    c.execute("""
        CREATE TABLE IF NOT EXISTS model_metrics (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            model_type TEXT NOT NULL,
            model_version TEXT NOT NULL,
            price_zone TEXT,
            mae REAL, rmse REAL, r2_score REAL, mape REAL,
            training_rows INTEGER,
            trained_at TEXT DEFAULT CURRENT_TIMESTAMP
        )
    """)

    c.execute("""
        CREATE TABLE IF NOT EXISTS drift_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            price_zone TEXT NOT NULL,
            feature_name TEXT NOT NULL,
            ks_statistic REAL,
            p_value REAL,
            drift_detected INTEGER,
            checked_at TEXT DEFAULT CURRENT_TIMESTAMP
        )
    """)

    conn.commit()
    conn.close()
    print("✅ Database initialized (7 tables).")


def run_query(query: str, params=None) -> pd.DataFrame:
    conn = get_connection()
    df = pd.read_sql(query, conn, params=params)
    conn.close()
    return df


def execute(query: str, params=None):
    conn = get_connection()
    conn.execute(query, params or [])
    conn.commit()
    conn.close()


def bulk_insert(table: str, df: pd.DataFrame, conflict: str = "IGNORE"):
    """Insert a DataFrame into a table, ignoring duplicates."""
    if df.empty:
        return 0
    conn = get_connection()
    cols = ", ".join(df.columns)
    placeholders = ", ".join(["?"] * len(df.columns))
    sql = f"INSERT OR {conflict} INTO {table} ({cols}) VALUES ({placeholders})"
    rows = [tuple(row) for row in df.values]
    conn.executemany(sql, rows)
    conn.commit()
    conn.close()
    return len(rows)


if __name__ == "__main__":
    init_database()
