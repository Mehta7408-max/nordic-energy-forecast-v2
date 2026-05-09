"""
dashboard.py — Streamlit Dashboard for Nordic Energy Price Forecasting V2.

Displays:
- Live predictions across all 12 zones
- Historical price charts
- Model comparison (GNN+Transformer vs XGBoost)
- Knowledge graph visualization
- Drift monitoring status
- Zone map

Run: streamlit run src/dashboard.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta

# Must be first Streamlit call
st.set_page_config(
    page_title="Nordic Energy Forecast V2",
    page_icon="⚡",
    layout="wide",
)

from configs.settings import ZONES, ZONE_LIST, INTERCONNECTORS, EUR_TO_DKK
from src.database import init_database, run_query


init_database()


# ── Sidebar ───────────────────────────────────────────────────────

st.sidebar.title("⚡ Nordic Energy V2")
st.sidebar.markdown("**GNN + Transformer Pipeline**")

page = st.sidebar.radio("Navigation", [
    "📊 Dashboard",
    "🗺️ Zone Map",
    "📈 Price History",
    "🧠 Model Comparison",
    "🔍 Drift Monitor",
    "📋 Data Explorer",
])

selected_zones = st.sidebar.multiselect(
    "Select Zones", ZONE_LIST, default=["DK1", "DK2", "NO1", "SE3", "FI"],
)

days_back = st.sidebar.slider("Days of history", 7, 90, 30)

currency = st.sidebar.selectbox("Currency", ["EUR/MWh", "EUR/kWh", "DKK/kWh"])


def convert_price(price_eur_kwh, currency):
    if currency == "EUR/MWh":
        return price_eur_kwh * 1000
    elif currency == "DKK/kWh":
        return price_eur_kwh * EUR_TO_DKK
    return price_eur_kwh


# ── Dashboard Page ────────────────────────────────────────────────

if page == "📊 Dashboard":
    st.title("⚡ Nordic Energy Price Forecast Dashboard")
    st.markdown("Multi-zone forecasting with Knowledge Graph → GNN → Transformer pipeline")

    # Latest predictions
    preds = run_query(
        "SELECT * FROM predictions WHERE model_type='gnn_transformer' "
        "ORDER BY predicted_at DESC LIMIT 13"
    )

    if preds.empty:
        st.warning("No predictions yet. Run: `python -m src.train` then `python -m src.predict`")
    else:
        st.subheader("Latest Predictions")
        cols = st.columns(4)
        for i, (_, row) in enumerate(preds.iterrows()):
            if row["price_zone"] in selected_zones:
                price = convert_price(row["predicted_price_eur"], currency)
                with cols[i % 4]:
                    st.metric(
                        label=f"{row['price_zone']} ({ZONES[row['price_zone']]['name']})",
                        value=f"{price:.2f} {currency}",
                    )

    # Recent prices chart
    st.subheader("Recent Prices")
    zone_filter = ",".join([f"'{z}'" for z in selected_zones])
    prices = run_query(
        f"SELECT hour_utc, price_zone, price_eur FROM spot_prices "
        f"WHERE price_zone IN ({zone_filter}) "
        f"AND hour_utc > datetime('now', '-{days_back} days') "
        f"ORDER BY hour_utc"
    )

    if not prices.empty:
        prices["price_display"] = prices["price_eur"].apply(lambda x: convert_price(x, currency))
        fig = px.line(
            prices, x="hour_utc", y="price_display", color="price_zone",
            labels={"price_display": currency, "hour_utc": "Time (UTC)"},
            title=f"Spot Prices — Last {days_back} Days",
        )
        fig.update_layout(height=400, hovermode="x unified")
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No price data. Run: `python -m src.data_ingestion`")

    # Model metrics
    st.subheader("Model Performance")
    metrics = run_query("SELECT * FROM model_metrics ORDER BY trained_at DESC LIMIT 5")
    if not metrics.empty:
        st.dataframe(metrics[["model_type", "mae", "rmse", "r2_score", "training_rows", "trained_at"]])
    else:
        st.info("No metrics yet. Train a model first.")


# ── Zone Map Page ─────────────────────────────────────────────────

elif page == "🗺️ Zone Map":
    st.title("🗺️ Nordic Bidding Zones")

    # Build zone data for map
    zone_data = []
    for z, info in ZONES.items():
        zone_data.append({
            "zone": z, "name": info["name"], "country": info["country"],
            "city": info["city"], "lat": info["lat"], "lon": info["lon"],
        })
    zone_df = pd.DataFrame(zone_data)

    # Add latest prices if available
    latest_prices = run_query(
        "SELECT price_zone, price_eur FROM spot_prices "
        "WHERE hour_utc = (SELECT MAX(hour_utc) FROM spot_prices)"
    )
    if not latest_prices.empty:
        price_map = dict(zip(latest_prices["price_zone"], latest_prices["price_eur"]))
        zone_df["price"] = zone_df["zone"].map(price_map).fillna(0)
        zone_df["price_display"] = zone_df["price"].apply(lambda x: convert_price(x, currency))
    else:
        zone_df["price_display"] = 0

    fig = px.scatter_mapbox(
        zone_df, lat="lat", lon="lon", size="price_display",
        color="country", hover_name="zone",
        hover_data={"name": True, "city": True, "price_display": ":.2f"},
        zoom=3, center={"lat": 62, "lon": 15},
        mapbox_style="carto-positron",
        title="Nordic Bidding Zones",
        size_max=30,
    )

    # Add interconnector lines
    for za, zb in INTERCONNECTORS:
        if za in ZONES and zb in ZONES:
            fig.add_trace(go.Scattermapbox(
                lat=[ZONES[za]["lat"], ZONES[zb]["lat"]],
                lon=[ZONES[za]["lon"], ZONES[zb]["lon"]],
                mode="lines",
                line=dict(width=1, color="rgba(100,100,100,0.3)"),
                showlegend=False,
                hoverinfo="skip",
            ))

    fig.update_layout(height=600)
    st.plotly_chart(fig, use_container_width=True)

    # Zone table
    st.subheader("Zone Details")
    st.dataframe(zone_df[["zone", "name", "country", "city", "lat", "lon"]])


# ── Price History Page ────────────────────────────────────────────

elif page == "📈 Price History":
    st.title("📈 Price History")

    zone_filter = ",".join([f"'{z}'" for z in selected_zones])
    prices = run_query(
        f"SELECT hour_utc, price_zone, price_eur FROM spot_prices "
        f"WHERE price_zone IN ({zone_filter}) "
        f"AND hour_utc > datetime('now', '-{days_back} days') "
        f"ORDER BY hour_utc"
    )

    if prices.empty:
        st.warning("No data. Run ingestion first.")
    else:
        prices["hour_utc"] = pd.to_datetime(prices["hour_utc"])
        prices["price_display"] = prices["price_eur"].apply(lambda x: convert_price(x, currency))

        # Time series
        fig = px.line(prices, x="hour_utc", y="price_display", color="price_zone",
                      labels={"price_display": currency})
        fig.update_layout(height=500, hovermode="x unified")
        st.plotly_chart(fig, use_container_width=True)

        # Price distribution
        st.subheader("Price Distribution by Zone")
        fig2 = px.box(prices, x="price_zone", y="price_display", color="price_zone",
                       labels={"price_display": currency})
        st.plotly_chart(fig2, use_container_width=True)

        # Correlation matrix
        st.subheader("Price Correlation Between Zones")
        pivot = prices.pivot_table(index="hour_utc", columns="price_zone", values="price_eur")
        corr = pivot.corr()
        fig3 = px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r",
                          title="Zone Price Correlations")
        st.plotly_chart(fig3, use_container_width=True)


# ── Model Comparison Page ─────────────────────────────────────────

elif page == "🧠 Model Comparison":
    st.title("🧠 Model Comparison")

    metrics = run_query("SELECT * FROM model_metrics ORDER BY trained_at DESC")

    if metrics.empty:
        st.warning("No model metrics. Train models first.")
    else:
        # Summary table
        latest = metrics.groupby("model_type").first().reset_index()
        st.dataframe(latest[["model_type", "mae", "rmse", "r2_score", "training_rows", "trained_at"]])

        # Bar chart comparison
        if len(latest) > 1:
            fig = go.Figure()
            for metric_name in ["mae", "rmse"]:
                fig.add_trace(go.Bar(
                    name=metric_name.upper(),
                    x=latest["model_type"],
                    y=latest[metric_name],
                ))
            fig.update_layout(barmode="group", title="Model Error Comparison")
            st.plotly_chart(fig, use_container_width=True)

        # R² comparison
        if "r2_score" in latest.columns:
            fig2 = px.bar(latest, x="model_type", y="r2_score", color="model_type",
                          title="R² Score by Model")
            fig2.update_layout(yaxis_range=[0, 1])
            st.plotly_chart(fig2, use_container_width=True)


# ── Drift Monitor Page ───────────────────────────────────────────

elif page == "🔍 Drift Monitor":
    st.title("🔍 Drift Detection")

    drift = run_query(
        "SELECT * FROM drift_logs ORDER BY checked_at DESC LIMIT 500"
    )

    if drift.empty:
        st.info("No drift data. Run: `python -m src.monitor`")
    else:
        # Summary
        drifted = drift[drift["drift_detected"] == 1]
        col1, col2, col3 = st.columns(3)
        col1.metric("Total Checks", len(drift))
        col2.metric("Drifted", len(drifted))
        col3.metric("Drift Rate", f"{100*len(drifted)/max(len(drift),1):.1f}%")

        if not drifted.empty:
            st.subheader("⚠️ Drifted Features")
            st.dataframe(drifted[["price_zone", "feature_name", "ks_statistic", "p_value"]])

        # Heatmap of drift by zone × feature
        pivot = drift.pivot_table(index="price_zone", columns="feature_name",
                                   values="drift_detected", aggfunc="max")
        if not pivot.empty:
            fig = px.imshow(pivot, color_continuous_scale="RdYlGn_r",
                            title="Drift Heatmap (Zone × Feature)")
            st.plotly_chart(fig, use_container_width=True)


# ── Data Explorer Page ────────────────────────────────────────────

elif page == "📋 Data Explorer":
    st.title("📋 Data Explorer")

    table = st.selectbox("Table", [
        "spot_prices", "weather_data", "cross_border_flows",
        "hydro_reservoir", "predictions", "model_metrics", "drift_logs",
    ])

    limit = st.number_input("Rows", 10, 1000, 100)
    df = run_query(f"SELECT * FROM {table} ORDER BY rowid DESC LIMIT {limit}")

    st.write(f"**{table}** — {len(df)} rows shown")
    st.dataframe(df)

    # Row counts
    st.subheader("Database Summary")
    tables = ["spot_prices", "weather_data", "cross_border_flows",
              "hydro_reservoir", "predictions", "model_metrics", "drift_logs"]
    counts = []
    for t in tables:
        c = run_query(f"SELECT COUNT(*) as n FROM {t}")
        counts.append({"table": t, "rows": int(c["n"].iloc[0])})
    st.dataframe(pd.DataFrame(counts))
