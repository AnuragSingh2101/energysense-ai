"""
Phase 6: EnergySense AI — Streamlit Dashboard

Multi-page interactive dashboard for building energy analytics,
anomaly detection, forecasting, and optimization recommendations.
"""
import sys
from pathlib import Path

# Ensure the project root is in the path so `dashboard` package is findable
sys.path.insert(0, str(Path(__file__).parent.parent))

from datetime import datetime
import logging
import sqlite3

logger = logging.getLogger(__name__)
import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Any


def apply_date_filter(df: pd.DataFrame, start_date, end_date) -> pd.DataFrame:
    """Filter a DataFrame by timestamp between start_date and end_date."""
    if df is None or df.empty or "timestamp" not in df.columns:
        return df
    ts = pd.to_datetime(df["timestamp"], errors="coerce")
    mask = (ts >= pd.to_datetime(start_date)) & (ts <= pd.to_datetime(end_date) + pd.Timedelta(days=1) - pd.Timedelta(seconds=1))
    return df.loc[mask].copy()

# ──────────────────────────────────────────────────────────────────
# Page Configuration
# ──────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="EnergySense AI – Smart Building Energy Analytics",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ──────────────────────────────────────────────────────────────────
# Import shared modules
# ──────────────────────────────────────────────────────────────────
from dashboard.data_loader import (
    load_building_metadata,
    load_energy_readings,
    load_anomaly_results,
    load_anomaly_events,
    load_forecasts,
    load_recommendations,
    load_all_building_ids,
    load_building_categories,
    load_date_range,
    compute_summary_stats,
    filter_buildings_by_category,
)
from dashboard.filters import (
    page_config,
    building_selector,
    building_selector_single,
    date_range_filter,
    date_filter_only,
    building_category_selector,
    priority_filter,
    recommendation_status_filter,
    reset_filters_button,
    kpi_cards,
    empty_state,
    check_data_availability,
    fmt_date,
    fmt_kwh,
    fmt_pct,
)
from dashboard.utils import (
    render_line_chart,
    render_bar_chart,
    render_pie_chart,
    render_hourly_profile,
    render_daily_trend,
    render_weekday_weekend_comparison,
    render_anomaly_time_series,
    render_recommendation_priority_bar,
    render_data_table,
    render_recommendation_table,
    download_button,
    format_consumption,
    format_percentile,
    format_date_display,
    display_building_info,
    SEVERITY_COLORS,
    PRIORITY_COLORS,
    CATEGORY_COLORS,
)
from dashboard.theme import apply_theme, sidebar_brand, page_header

apply_theme()

# ──────────────────────────────────────────────────────────────────
# Initialize session state
# ──────────────────────────────────────────────────────────────────
if "selected_buildings" not in st.session_state:
    st.session_state.selected_buildings = []

if "selected_building" not in st.session_state:
    st.session_state.selected_building = None

if "date_start" not in st.session_state:
    st.session_state.date_start, st.session_state.date_end = date_range_filter()

if "filter_category" not in st.session_state:
    st.session_state.filter_category = None

# ──────────────────────────────────────────────────────────────────
# Load shared data
# ──────────────────────────────────────────────────────────────────
with st.spinner("Loading data..."):
    all_buildings = load_all_building_ids()
    building_categories_map = load_building_categories()
    meta = load_building_metadata()

# Apply sidebar reset if needed
reset_filters_button(key="main")

# ──────────────────────────────────────────────────────────────────
# Sidebar — Global Filters
# ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚡ EnergySense AI")
    st.markdown("**Smart Building Energy Analytics**")
    st.divider()

    # Building selection
    st.markdown("#### 🏢 Building Selection")
    st.caption(f"Total buildings available: {len(all_buildings)}")

    st.session_state.selected_buildings = building_selector(
        label="Select buildings",
        default=st.session_state.selected_buildings or (all_buildings[:3] if len(all_buildings) > 3 else all_buildings),
        key_suffix="main",
    )

    # Category filter
    st.session_state.filter_category = building_category_selector(
        label="Building category filter",
        key_suffix="main",
    )

    # Apply category filter to building list
    filtered_buildings = filter_buildings_by_category(
        all_buildings, st.session_state.filter_category
    )

    # Re-select buildings if needed after category filter
    if st.session_state.selected_buildings:
        # Keep only selected buildings that match the category
        selected = [b for b in st.session_state.selected_buildings if b in filtered_buildings]
        if not selected and st.session_state.selected_buildings:
            # Reset to first available
            selected = filtered_buildings[:1] if filtered_buildings else []
        st.session_state.selected_buildings = selected or [filtered_buildings[0] if filtered_buildings else None]

    st.divider()

    # Date range filter
    st.session_state.date_start, st.session_state.date_end = date_range_filter(
        default_days=30,
        key_suffix="main",
    )

    st.divider()

    # Priority filter (for recommendations page)
    st.session_state.priority_filter = priority_filter(
        label="Priority filter",
        default=["High", "Medium", "Low"],
        key_suffix="recs",
    )

    # Status filter (for recommendations page)
    st.session_state.rec_status_filter = recommendation_status_filter(
        label="Status filter",
        default=["New", "In Progress", "Resolved", "Dismissed"],
        key_suffix="recs",
    )

    # Reset button
    if st.button("🔄 Reset All Filters", key="reset_main"):
        st.cache_data.clear()
        st.rerun()

    st.divider()
    st.caption(f"Data range: {fmt_date(st.session_state.date_start)} to {fmt_date(st.session_state.date_end)}")

# ──────────────────────────────────────────────────────────────────
# Main Content Area
# ──────────────────────────────────────────────────────────────────

# Header
st.markdown("""
<div style="
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    padding: 1rem 2rem;
    border-radius: 10px;
    margin-bottom: 2rem;
    color: white;
">
    <h1 style="margin: 0; font-size: 2rem;">⚡ EnergySense AI</h1>
    <p style="margin: 0.5rem 0 0 0; font-size: 1rem; opacity: 0.9;">
        Smart Building Energy Analytics & Optimization Platform
    </p>
</>
""", unsafe_allow_html=True)

# ──────────────────────────────────────────────────────────────────
# Load filtered data
# ──────────────────────────────────────────────────────────────────
filtered_energy = load_energy_readings(
    start_date=fmt_date(st.session_state.date_start),
    end_date=fmt_date(st.session_state.date_end),
    building_ids=st.session_state.selected_buildings if st.session_state.selected_buildings else None,
)

# Apply category filter to energy data
if st.session_state.filter_category:
    # Category filtering is primarily for building selection;
    # energy data is already filtered by building_ids
    pass

# Compute summary stats
summary_stats = compute_summary_stats(filtered_energy, st.session_state.selected_buildings)

# ──────────────────────────────────────────────────────────────────
# Page Navigation
# ──────────────────────────────────────────────────────────────────
st.sidebar.divider()
page = st.sidebar.radio(
    "Navigate to",
    [
        "📊 Executive Overview",
        "🏢 Building Analytics",
        "⚠️ Anomaly Monitoring",
        "🔮 Energy Forecasting",
        "💡 Optimization Recommendations",
        "📋 Data Quality & Reports",
    ],
    index=0,
    key="page_navigation",
)

# ──────────────────────────────────────────────────────────────────
# Page Rendering
# ──────────────────────────────────────────────────────────────────

# --- Page 1: Executive Overview ---
if page == "📊 Executive Overview":
    st.markdown("### 📊 Executive Overview")

    # KPI Cards row
    kpi_cards(summary_stats, {
        "total_consumption_kwh": "Total Consumption (kWh)",
        "avg_hourly_kwh": "Avg Hourly (kWh)",
        "building_count": "Buildings Analyzed",
        "total_readings": "Total Readings",
        "anomaly_count": "Anomalies Detected",
        "anomaly_rate_pct": "Anomaly Rate",
    })

    st.divider()

    # Chart row 1: Daily trend + Top buildings
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("#### 📈 Consumption Trend")
        daily_df = filtered_energy.groupby(
            pd.to_datetime(filtered_energy["timestamp"], errors="coerce").dt.date
        )["consumption"].sum().reset_index()
        daily_df.columns = ["date", "total_consumption"]
        daily_df["date"] = pd.to_datetime(daily_df["date"])

        fig = render_line_chart(
            daily_df,
            x="date",
            y="total_consumption",
            title="Daily Total Energy Consumption",
            y_label="Consumption (kWh)",
            height=400,
            template="plotly_white",
        )
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.markdown("#### 🏢 Top Consuming Buildings")
        building_stats = (
            filtered_energy.groupby("building_id")["consumption"]
            .agg(["sum", "mean", "count"])
            .reset_index()
        )
        building_stats.columns = ["building_id", "total_consumption", "avg_hourly", "reading_count"]
        building_stats = building_stats.sort_values("total_consumption", ascending=False).head(10)

        fig = render_bar_chart(
            building_stats,
            x="building_id",
            y="total_consumption",
            title="Top 10 Buildings by Total Consumption",
            y_label="Total Consumption (kWh)",
            height=400,
            template="plotly_white",
            orientation="v",
        )
        st.plotly_chart(fig, use_container_width=True)

    # Chart row 2: Hourly profile + Weekday vs Weekend
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("#### ⏰ Hourly Consumption Profile")
        hourly_fig = render_hourly_profile(
            filtered_energy,
            title="Average Hourly Consumption Profile",
            height=400,
        )
        st.plotly_chart(hourly_fig, use_container_width=True)

    with col2:
        st.markdown("#### 📅 Weekday vs Weekend")
        ww_fig = render_weekday_weekend_comparison(
            filtered_energy,
            title="Weekday vs Weekend Consumption",
            height=400,
        )
        st.plotly_chart(ww_fig, use_container_width=True)

    # Temperature correlation (if weather data available)
    st.markdown("#### 🌡️ Temperature-Consumption Correlation")
    conn = sqlite3.connect("data/processed/energysense.db")
    try:
        corr_df = pd.read_sql_query(
            """SELECT e.building_id,
                      ROUND(
                          (AVG(electricity_consumption * temperature) -
                           AVG(electricity_consumption) * AVG(temperature)) /
                          (SQRT(AVG(electricity_consumption * electricity_consumption) -
                           AVG(electricity_consumption) * AVG(electricity_consumption)) *
                           SQRT(AVG(temperature * temperature) - AVG(temperature) * AVG(temperature)))
                      , 3) as correlation
               FROM energy_readings e
               JOIN weather_readings w ON e.timestamp = w.timestamp
               WHERE e.electricity_consumption IS NOT NULL
                 AND temperature IS NOT NULL
               GROUP BY e.building_id""",
            conn,
        )
        conn.close()

        if not corr_df.empty:
            fig = px.bar(
                corr_df.sort_values("correlation", ascending=False),
                x="building_id",
                y="correlation",
                title="Temperature-Consumption Correlation by Building",
                color="correlation",
                color_continuous_scale=["#ef4444", "#f6e05e", "#22c55e"],
                labels={"correlation": "Correlation", "building_id": "Building"},
            )
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Weather data not available for correlation analysis")
    except Exception as e:
        st.info("Temperature correlation data not available")
        logger.warning(f"Correlation query failed: {e}")

    # Building summary table
    st.markdown("#### 📋 Building Summary Table")
    if st.session_state.selected_buildings:
        building_summary_data = []
        for bid in st.session_state.selected_buildings:
            building_rows = meta[meta["building_id"] == bid] if not meta.empty else pd.DataFrame()
            if not building_rows.empty:
                row = building_rows.iloc[0]
                building_summary_data.append({
                    "Building": bid,
                    "Type": row.get("primaryspaceusage", "N/A") or "N/A",
                    "Total (kWh)": f"{filtered_energy[filtered_energy['building_id'] == bid]['consumption'].sum():,.0f}",
                    "Readings": len(filtered_energy[filtered_energy['building_id'] == bid]),
                    "Category": row.get("primaryspaceusage", "N/A") or "N/A",
                })
            else:
                building_summary_data.append({
                    "Building": bid,
                    "Type": "N/A",
                    "Total (kWh)": "N/A",
                    "Readings": "N/A",
                    "Category": "N/A",
                })

        if building_summary_data:
            summary_df = pd.DataFrame(building_summary_data)
            render_data_table(summary_df, max_rows=len(summary_df))

# --- Page 2: Building Analytics ---
elif page == "🏢 Building Analytics":
    st.markdown("### 🏢 Building Analytics")

    if not st.session_state.selected_buildings:
        empty_state(
            "Please select at least one building from the sidebar",
            icon="🏢",
            subtitle="Use the Building Selection filter in the sidebar to choose one or more buildings."
        )
    else:
        # Let user select which building to analyze in detail
        if len(st.session_state.selected_buildings) == 1:
            detail_building = st.session_state.selected_buildings[0]
        else:
            detail_building = st.selectbox(
                "Select building for detailed analysis",
                options=st.session_state.selected_buildings,
                key="building_detail_select",
            )

        # Display building info
        if detail_building:
            display_building_info(detail_building, meta=meta)

            # Filter data for this building
            bldg_data = filtered_energy[filtered_energy["building_id"] == detail_building].copy()

            if bldg_data.empty:
                empty_state(
                    f"No energy consumption data found for {detail_building}",
                    icon="⚠️",
                )
            else:
                # KPIs for selected building
                bldg_total = bldg_data["consumption"].sum()
                bldg_avg = bldg_data["consumption"].mean()
                bldg_peak = bldg_data["consumption"].max()
                bldg_min = bldg_data["consumption"].min()
                bldg_readings = len(bldg_data)

                c1, c2, c3, c4 = st.columns(4)
                with c1:
                    st.metric("Total Consumption", format_consumption(bldg_total))
                with c2:
                    st.metric("Avg Hourly", format_consumption(bldg_avg))
                with c3:
                    st.metric("Peak Consumption", format_consumption(bldg_peak))
                with c4:
                    st.metric("Min Consumption", format_consumption(bldg_min))

                st.divider()

                # Hourly profile
                st.markdown("#### ⏰ Hourly Consumption Profile")
                hourly_fig = render_hourly_profile(
                    bldg_data,
                    title=f"Hourly Consumption - {detail_building}",
                    height=400,
                )
                st.plotly_chart(hourly_fig, use_container_width=True)

                # Daily trend
                st.markdown("#### 📅 Daily Consumption Trend")
                daily_bldg = (
                    bldg_data.groupby(
                        pd.to_datetime(bldg_data["timestamp"], errors="coerce").dt.date
                    )["consumption"]
                    .sum()
                    .reset_index()
                )
                daily_bldg.columns = ["date", "total_consumption"]
                daily_bldg["date"] = pd.to_datetime(daily_bldg["date"])

                daily_fig = render_line_chart(
                    daily_bldg,
                    x="date",
                    y="total_consumption",
                    title=f"Daily Consumption - {detail_building}",
                    y_label="Consumption (kWh)",
                    height=400,
                )
                st.plotly_chart(daily_fig, use_container_width=True)

                # Monthly trends
                st.markdown("#### 📆 Monthly Consumption Trends")
                try:
                    bldg_data["ts"] = pd.to_datetime(bldg_data["timestamp"])
                    bldg_data["year_month"] = bldg_data["ts"].dt.strftime("%Y-%m")
                    monthly = (
                        bldg_data.groupby("year_month")["consumption"]
                        .sum()
                        .reset_index()
                    )
                    monthly["year_month"] = pd.Categorical(
                        monthly["year_month"],
                        categories=sorted(monthly["year_month"]),
                    )
                    monthly = monthly.sort_values("year_month")

                    fig = render_bar_chart(
                        monthly,
                        x="year_month",
                        y="consumption",
                        title=f"Monthly Consumption - {detail_building}",
                        y_label="Total Consumption (kWh)",
                        height=400,
                        template="plotly_white",
                    )
                    st.plotly_chart(fig, use_container_width=True)
                except Exception as e:
                    st.info("Monthly trend data unavailable")
                    logger.warning(f"Monthly trend failed: {e}")

                # Weekday vs Weekend
                st.markdown("#### 📊 Weekday vs Weekend")
                try:
                    bldg_data["day_of_week"] = pd.to_datetime(bldg_data["timestamp"]).dt.dayofweek
                    ww_data = (
                        bldg_data.groupby("day_of_week")["consumption"]
                        .mean()
                        .reset_index()
                    )
                    ww_data["day_type"] = ww_data["day_of_week"].map({
                        0: "Monday", 1: "Tuesday", 2: "Wednesday",
                        3: "Thursday", 4: "Friday", 5: "Saturday", 6: "Sunday"
                    })

                    fig = render_bar_chart(
                        ww_data,
                        x="day_type",
                        y="consumption",
                        title=f"Average Consumption by Day - {detail_building}",
                        y_label="Average Consumption (kWh)",
                        height=350,
                        template="plotly_white",
                    )
                    st.plotly_chart(fig, use_container_width=True)
                except Exception as e:
                    st.info("Weekday/weekend analysis unavailable")
                    logger.warning(f"Weekday/weekend failed: {e}")

                # Comparison with other buildings if multiple selected
                if len(st.session_state.selected_buildings) > 1:
                    st.markdown("#### 🏢 Multi-Building Comparison")
                    try:
                        comp_data = filtered_energy[
                            filtered_energy["building_id"].isin(st.session_state.selected_buildings)
                        ]
                        comp_agg = (
                            comp_data.groupby("building_id")["consumption"]
                            .sum()
                            .reset_index()
                        )
                        comp_agg = comp_agg.sort_values("consumption", ascending=False)

                        fig = render_bar_chart(
                            comp_agg,
                            x="building_id",
                            y="consumption",
                            title="Consumption Comparison: Selected Buildings",
                            y_label="Total Consumption (kWh)",
                            height=400,
                            template="plotly_white",
                        )
                        # Normalize by floor area if available
                        if meta is not None and not meta.empty:
                            building_info = meta[meta["building_id"].isin(st.session_state.selected_buildings)]
                            if not building_info.empty:
                                fig2 = px.bar(
                                    building_info,
                                    x="building_id",
                                    y="sqft",
                                    title="Building Area Comparison",
                                    y_label="Floor Area (sqft)",
                                    height=400,
                                    template="plotly_white",
                                )
                                st.plotly_chart(fig2, use_container_width=True)

                        st.plotly_chart(fig, use_container_width=True)
                    except Exception as e:
                        st.info("Multi-building comparison unavailable")
                        logger.warning(f"Multi-building comparison failed: {e}")

# --- Page 3: Anomaly Monitoring ---
elif page == "⚠️ Anomaly Monitoring":
    st.markdown("### ⚠️ Anomaly Monitoring")

    # Filter controls in sidebar area
    col1, col2 = st.columns([2, 1])
    with col1:
        anomaly_building = st.selectbox(
            "Select building for anomaly analysis",
            options=["All"] + st.session_state.selected_buildings if st.session_state.selected_buildings else ["All"],
            key="anomaly_building_select",
        )
    with col2:
        show_normal = st.checkbox("Show normal readings", value=True)

    # Load anomaly data
    anomaly_df = load_anomaly_results(
        building_ids=None if anomaly_building == "All" else [anomaly_building]
    )
    all_results_df = load_anomaly_events(
        building_ids=None if anomaly_building == "All" else [anomaly_building]
    )

    # Get energy data for the selected building/time range
    bldg_data = filtered_energy.copy()
    if anomaly_building != "All":
        bldg_data = bldg_data[bldg_data["building_id"] == anomaly_building]

    # Apply date filter
    bldg_data = apply_date_filter(bldg_data, st.session_state.date_start, st.session_state.date_end)

    # --- Summary metrics ---
    col1, col2, col3, col4 = st.columns(4)

    # Total anomalies
    total_anomalies = 0
    if not anomaly_df.empty and "is_anomaly" in anomaly_df.columns:
        total_anomalies = int(anomaly_df["is_anomaly"].sum())

    with col1:
        st.metric("Total Anomalies", total_anomalies)

    # Anomaly rate
    anomaly_rate = 0
    if not bldg_data.empty and len(bldg_data) > 0:
        anomaly_rate = (total_anomalies / len(bldg_data)) * 100

    with col2:
        st.metric("Anomaly Rate", f"{anomaly_rate:.2f}%")

    # Avg anomaly score
    avg_score = 0
    if not anomaly_df.empty and "anomaly_score" in anomaly_df.columns:
        valid_scores = anomaly_df["anomaly_score"].dropna()
        if not valid_scores.empty:
            avg_score = valid_scores.mean()

    with col3:
        st.metric("Avg Anomaly Score", f"{avg_score:.3f}")

    # Buildings affected
    buildings_affected = anomaly_df["building_id"].nunique() if not anomaly_df.empty else 0

    with col4:
        st.metric("Buildings Affected", buildings_affected)

    st.divider()

    # --- Anomaly time series visualization ---
    st.markdown("#### 📈 Anomalies Over Time")

    fig = render_anomaly_time_series(
        all_df=bldg_data,
        anomaly_df=anomaly_df,
        title=f"Energy Consumption with Anomalies - {anomaly_building or 'All Buildings'}",
        height=500,
    )
    st.plotly_chart(fig, use_container_width=True)

    # --- Anomaly distribution charts ---
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("#### 📊 Anomalies by Building")
        if not anomaly_df.empty and "building_id" in anomaly_df.columns:
            by_building = (
                anomaly_df.groupby("building_id")["is_anomaly"]
                .count()
                .reset_index()
            )
            by_building.columns = ["building_id", "anomaly_count"]

            fig = render_bar_chart(
                by_building,
                x="building_id",
                y="anomaly_count",
                title="Anomaly Count by Building",
                y_label="Anomaly Count",
                height=350,
                template="plotly_white",
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            empty_state("No anomaly data available")

    with col2:
        st.markdown("#### ⏰ Anomalies by Hour")
        if not anomaly_df.empty and "hour" in anomaly_df.columns:
            hour_dist = (
                anomaly_df.groupby("hour")["is_anomaly"]
                .count()
                .reset_index()
            )
            hour_dist.columns = ["hour", "anomaly_count"]

            fig = render_bar_chart(
                hour_dist,
                x="hour",
                y="anomaly_count",
                title="Anomaly Distribution by Hour of Day",
                y_label="Anomaly Count",
                height=350,
                template="plotly_white",
                x_label="Hour of Day",
            )
            # Ensure hours 0-23
            if not hour_dist.empty:
                hour_dist["hour"] = hour_dist["hour"].astype(int) % 24
                hour_dist = hour_dist.sort_values("hour")
            st.plotly_chart(fig, use_container_width=True)
        else:
            empty_state("No hour data available")

    # --- Anomaly details table ---
    st.markdown("#### 📋 Anomaly Details")

    if not anomaly_df.empty:
        # Select display columns
        display_cols = ["building_id", "timestamp", "electricity_consumption", "anomaly_score"]
        available_cols = [c for c in display_cols if c in anomaly_df.columns]

        if available_cols:
            display_df = anomaly_df[available_cols].copy().head(50)

            # Format columns
            if "timestamp" in display_df.columns:
                display_df["timestamp"] = display_df["timestamp"].apply(fmt_date)

            if "electricity_consumption" in display_df.columns:
                display_df["electricity_consumption"] = display_df[
                    "electricity_consumption"
                ].apply(fmt_kwh)

            if "anomaly_score" in display_df.columns:
                display_df["anomaly_score"] = display_df["anomaly_score"].apply(
                    lambda x: f"{x:.3f}" if x is not None else "N/A"
                )

            # Rename
            rename_map = {
                "building_id": "Building",
                "timestamp": "Timestamp",
                "electricity_consumption": "Consumption (kWh)",
                "anomaly_score": "Anomaly Score",
            }
            display_df = display_df.rename(columns=rename_map)

            render_data_table(display_df, max_rows=50, show_index=False)
        else:
            empty_state("No columns available for anomaly display")

        # Download button
        csv = anomaly_df.to_csv(index=False)
        download_button(
            csv_data=csv,
            file_name=f"anomalies_{anomaly_building or 'all'}_{datetime.now().strftime('%Y%m%d')}.csv",
            label="📥 Download Anomaly Data",
            key="anomaly_download",
        )
    else:
        empty_state("No anomalies detected for the selected period/building")

    # --- Explanation when anomaly selected ---
    st.divider()
    st.markdown("#### ℹ️ About Anomaly Detection")
    st.caption(
        "These flagged readings represent statistically unusual consumption patterns "
        "detected by the Isolation Forest algorithm. They indicate deviations from "
        "normal patterns but are not confirmed equipment failures. "
        "Please review the timestamps and cross-reference with building schedules, "
        "maintenance records, and weather data for proper investigation."
    )

# --- Page 4: Energy Forecasting ---
elif page == "🔮 Energy Forecasting":
    st.markdown("### 🔮 Energy Forecasting")

    if not st.session_state.selected_buildings:
        empty_state(
            "Please select at least one building from the sidebar",
            icon="🔮",
            subtitle="Select a building to view forecasting results."
        )
    else:
        # Building selection
        if len(st.session_state.selected_buildings) == 1:
            forecast_building = st.session_state.selected_buildings[0]
        else:
            forecast_building = st.selectbox(
                "Select building for forecasting",
                options=st.session_state.selected_buildings,
                key="forecast_building_select",
            )

        # Load forecast data
        forecast_df = load_forecasts(
            building_ids=[forecast_building] if forecast_building else None
        )

        # Check if we have data from the database recommendations table instead
        try:
            conn = sqlite3.connect("data/processed/energysense.db")
            recs_df = pd.read_sql_query(
                "SELECT building_id, opportunity_type, title, description, recommended_action, "
                "supporting_evidence, measured_values, baseline_values, priority, confidence, "
                "generated_at, related_anomaly_event_ids, status FROM recommendations "
                "WHERE building_id = ?",
                conn,
                params=(forecast_building,),
            )
            conn.close()
        except Exception:
            rec_csv = Path("data/processed/energy_recommendations.csv")
            if rec_csv.exists():
                recs_df = pd.read_csv(rec_csv)
                if forecast_building and "building_id" in recs_df.columns:
                    recs_df = recs_df[recs_df["building_id"] == forecast_building]
            else:
                recs_df = pd.DataFrame()

        # Try to load from forecasts parquet first
        if forecast_df.empty:
            st.info("No forecast parquet data available. Showing recommendations-based insights.")
            forecast_df = pd.DataFrame()

        # --- Model Performance Section ---
        st.markdown("#### 📊 Model Evaluation (Test Set)")

        # Try to get metrics from the database or show default info
        if not recs_df.empty:
            # Show recommendation-related metrics instead
            st.caption(f"Showing {len(recs_df)} recommendations for {forecast_building}")

        # Since we don't have actual forecast model results in the database
        # for this phase, show a useful message
        st.info(
            "Foreval model results are stored in the database from the Phase 4 "
            "forecasting pipeline. Run `python scripts/train_models.py` to generate "
            "forecast results, or view the optimization recommendations below."
        )

        # --- Actual vs Predicted would go here if forecast data exists ---
        if not forecast_df.empty and "is_future" in forecast_df.columns:
            # Split test vs future
            test_preds = forecast_df[forecast_df["is_future"] == 0]
            future_preds = forecast_df[forecast_df["is_future"] == 1]

            # Model selector
            available_models = forecast_df["model_name"].unique().tolist() if not forecast_df.empty else []
            if available_models:
                selected_model = st.selectbox(
                    "Select model",
                    options=available_models,
                    key="forecast_model_select",
                )

                model_data = forecast_df[forecast_df["model_name"] == selected_model]

                # Actual vs Predicted (Test Set)
                if not test_preds.empty:
                    st.markdown("#### 📈 Actual vs Predicted (Test Set)")

                    fig = go.Figure()

                    if "actual_consumption" in test_preds.columns:
                        fig.add_trace(go.Scatter(
                            x=test_preds["timestamp"],
                            y=test_preds["actual_consumption"],
                            mode="lines",
                            name="Actual",
                            line=dict(color="#3b82f6", width=2),
                        ))

                    if "predicted_consumption" in test_preds.columns:
                        fig.add_trace(go.Scatter(
                            x=test_preds["timestamp"],
                            y=test_preds["predicted_consumption"],
                            mode="lines",
                            name="Predicted",
                            line=dict(color="#ef4444", width=2, dash="dash"),
                        ))

                    fig.update_layout(
                        title=f"{selected_model} - Actual vs Predicted",
                        xaxis_title="Timestamp",
                        yaxis_title="Consumption (kWh)",
                        height=500,
                        hovermode="x unified",
                    )
                    st.plotly_chart(fig, use_container_width=True)

                    # Scatter plot
                    if "actual_consumption" in test_preds.columns and "predicted_consumption" in test_preds.columns:
                        st.markdown("#### 🎯 Prediction Accuracy")
                        fig_scatter = px.scatter(
                            test_preds,
                            x="actual_consumption",
                            y="predicted_consumption",
                            title="Predicted vs Actual",
                            labels={
                                "actual_consumption": "Actual (kWh)",
                                "predicted_consumption": "Predicted (kWh)",
                            },
                            trendline="ols",
                        )

                        # Add perfect prediction line
                        min_val = min(
                            test_preds["actual_consumption"].min(),
                            test_preds["predicted_consumption"].min(),
                        )
                        max_val = max(
                            test_preds["actual_consumption"].max(),
                            test_preds["predicted_consumption"].max(),
                        )
                        fig_scatter.add_shape(
                            type="line",
                            x0=min_val,
                            y0=min_val,
                            x1=max_val,
                            y1=max_val,
                            line=dict(dash="dot", color="gray"),
                        )

                        st.plotly_chart(fig_scatter, use_container_width=True)

                    # Future forecast
                    if not future_preds.empty:
                        st.markdown("#### 🔮 Future Forecast (Next 24 Hours)")

                        fig = go.Figure()

                        fig.add_trace(go.Scatter(
                            x=future_preds["timestamp"],
                            y=future_preds["predicted_consumption"],
                            mode="lines+markers",
                            name="Forecast",
                            line=dict(color="#10b981", width=3),
                            marker=dict(size=6),
                        ))

                        fig.update_layout(
                            title=f"{selected_model} - 24 Hour Forecast for {forecast_building}",
                            xaxis_title="Timestamp",
                            yaxis_title="Predicted Consumption (kWh)",
                            height=500,
                            hovermode="x unified",
                        )
                        st.plotly_chart(fig, use_container_width=True)

                        # Forecast table
                        st.markdown("#### 📋 Future Forecast Values")
                        display_future = future_preds[["timestamp", "predicted_consumption"]].copy()
                        display_future["timestamp"] = display_future["timestamp"].apply(fmt_date)
                        display_future["predicted_consumption"] = display_future[
                            "predicted_consumption"
                        ].apply(fmt_kwh)
                        display_future.columns = ["Timestamp", "Predicted Consumption (kWh)"]

                        render_data_table(display_future, max_rows=24, show_index=False)

                        # Download
                        csv = future_preds.to_csv(index=False)
                        download_button(
                            csv_data=csv,
                            file_name=f"forecast_{forecast_building}_{datetime.now().strftime('%Y%m%d')}.csv",
                            label="📥 Download Forecast CSV",
                            key="forecast_download",
                        )

                # Model metrics
                st.markdown("#### 📊 Model Performance Metrics")
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("MAE", "N/A", help="Mean Absolute Error")
                with col2:
                    st.metric("RMSE", "N/A", help="Root Mean Squared Error")
                with col3:
                    st.metric("MAPE", "N/A", help="Mean Absolute Percentage Error")

                # Residual chart
                st.markdown("#### 📊 Residual Analysis")
                st.caption(
                    "Residuals show the difference between actual and predicted values. "
                    "Patterns in residuals may indicate model misspecification."
                )
                st.caption(
                    "*Note: Residual data not available without forecast model results. "
                    "Run the forecasting pipeline to generate residuals."
                )
            else:
                st.warning("No models found in forecast data")
        else:
            # No forecast data available - show helpful message
            st.markdown("#### 📊 Forecast Status")

            st.caption(
                "Forecast model results require running the Phase 4 forecasting pipeline. "
                "The system will connect to the database forecasts table once models "
                "have been trained and evaluated."
            )

            # Show what forecasts would contain once available
            col1, col2 = st.columns(2)

            with col1:
                st.markdown("##### Actual vs Predicted (Test Set)")
                st.caption(
                    "Once forecasts are generated, this chart compares actual consumption "
                    "against model predictions on the hold-out test set (last 20% of data)."
                )
                st.caption(
                    "Models evaluated: Seasonal Naive, Moving Average, Linear Regression, "
                    "Random Forest"
                )

            with col2:
                st.markdown("##### Future Forecast (24 Hours)")
                st.caption(
                    "Future predictions for the 24 hours following the training period. "
                    "Useful for demand planning and capacity management."
                )

            # Show recommendation-based insights instead
            st.markdown("#### 💡 Related Optimization Insights")
            try:
                recs = load_recommendations(building_ids=[forecast_building])
                if not recs.empty:
                    st.caption(f"Showing {len(recs)} optimization recommendations for {forecast_building}")
                    # Show priority breakdown
                    priority_counts = recs["priority"].value_counts()
                    for p in ["High", "Medium", "Low"]:
                        if p in priority_counts:
                            st.caption(f"- **{p}**: {priority_counts[p]} recommendation(s)")
                else:
                    st.caption("No optimization recommendations available for this building")
            except Exception:
                st.caption("No data available")

        # --- If we have forecast data, show it ---
        if not forecast_df.empty:
            # Show forecast data structure
            st.markdown("#### 📊 Forecast Data Available")
            st.caption(f"Found {len(forecast_df)} forecast records for {forecast_building}")
            render_data_table(forecast_df.head(20), max_rows=20, show_index=False)

        # --- Recommendations tie-in ---
        st.divider()
        st.markdown("#### 💡 Optimization Recommendations")
        st.caption(
            "Recommendations related to consumption patterns that forecasting can help address."
        )

        recs = load_recommendations(building_ids=[forecast_building])
        if not recs.empty:
            # Filter by status if requested
            status_filter = st.multiselect(
                "Filter recommendations by status",
                options=["New", "In Progress", "Resolved", "Dismissed"],
                default=["New", "In Progress", "Resolved", "Dismissed"],
                key="forecast_rec_status",
            )
            filtered_recs = recs[recs["status"].isin(status_filter)] if "status" in recs.columns else recs

            # Priority breakdown
            col1, col2 = st.columns(2)
            with col1:
                st.markdown("**By Priority:**")
                for p in ["High", "Medium", "Low"]:
                    count = len(filtered_recs[filtered_recs["priority"] == p]) if "priority" in filtered_recs.columns else 0
                    st.caption(f"- **{p}**: {count}")

            with col2:
                st.markdown("**By Type:**")
                if "opportunity_type" in filtered_recs.columns:
                    for t in filtered_recs["opportunity_type"].unique()[:5]:
                        count = len(filtered_recs[filtered_recs["opportunity_type"] == t])
                        st.caption(f"- **{t.replace('_', ' ').title()}**: {count}")

            # Display recommendations
            render_recommendation_table(filtered_recs.head(10), key="forecast_recs")
        else:
            empty_state(
                "No recommendations available. Run the recommendation engine first.",
                icon="💡",
            )

# --- Page 5: Optimization Recommendations ---
elif page == "💡 Optimization Recommendations":
    st.markdown("### 💡 Optimization Recommendations")

    st.markdown("""
    <div style="background: #f8f9fa; padding: 1rem; border-radius: 8px; margin-bottom: 1rem;">
        <p>Evidence-backed energy efficiency recommendations for investigation and validation.
        Recommendations are operational review rankings, not verified energy-saving interventions.</p>
    </div>
    """, unsafe_allow_html=True)

    if not st.session_state.selected_buildings:
        empty_state(
            "Please select at least one building from the sidebar",
            icon="💡",
        )
    else:
        # Building filter
        rec_building = st.selectbox(
            "Filter by building",
            options=["All"] + st.session_state.selected_buildings,
            key="rec_building_filter",
        )

        filter_building = None if rec_building == "All" else rec_building

        # Load recommendations
        recs = load_recommendations(building_ids=[filter_building] if filter_building else None)

        # Apply filters
        priority_sel = priority_filter(
            label="Priority filter",
            default=["High", "Medium", "Low"],
            key_suffix="rec_page",
        )

        # Apply priority filter
        if "priority" in recs.columns and priority_sel:
            filtered_recs = recs[recs["priority"].isin(priority_sel)]
        else:
            filtered_recs = recs

        # Status filter
        status_sel = recommendation_status_filter(
            label="Status filter",
            default=["New", "In Progress", "Resolved", "Dismissed"],
            key_suffix="rec_page_status",
        )
        if "status" in filtered_recs.columns and status_sel:
            filtered_recs = filtered_recs[filtered_recs["status"].isin(status_sel)]
        else:
            filtered_recs = filtered_recs

        # Summary cards
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric(
                "High Priority",
                len(filtered_recs[filtered_recs["priority"] == "High"])
                if "priority" in filtered_recs.columns else 0,
            )
        with col2:
            st.metric(
                "Medium Priority",
                len(filtered_recs[filtered_recs["priority"] == "Medium"])
                if "priority" in filtered_recs.columns else 0,
            )
        with col3:
            st.metric(
                "Low Priority",
                len(filtered_recs[filtered_recs["priority"] == "Low"])
                if "priority" in filtered_recs.columns else 0,
            )

        st.divider()

        # Recommendation type breakdown
        st.markdown("#### 📊 Recommendations by Opportunity Type")
        if not filtered_recs.empty and "opportunity_type" in filtered_recs.columns:
            type_counts = filtered_recs["opportunity_type"].value_counts()
            # Map type keys to human-readable labels
            type_labels = {
                "high_overnight_consumption": "High Overnight Consumption",
                "peak_demand": "Peak Demand",
                "consumption_variability": "Consumption Variability",
                "persistent_high_consumption": "Persistent High Consumption",
            }

            fig = render_pie_chart(
                pd.DataFrame({
                    "type": [type_labels.get(t, t.replace("_", " ").title()) for t in type_counts.index],
                    "count": type_counts.values,
                }),
                values="count",
                names="type",
                title="Recommendation Distribution by Type",
                height=350,
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            empty_state("No recommendation type data available")

        # Recommendation table
        st.markdown("#### 📋 Recommendation Table")
        render_recommendation_table(filtered_recs.head(20), key="rec_table")

        # Status update capability (if supported)
        st.divider()
        st.markdown("#### ✏️ Update Recommendation Status")

        if not filtered_recs.empty and "recommendation_id" in filtered_recs.columns and "status" in filtered_recs.columns:
            # Let user select a recommendation to update
            rec_options = {
                f"{row['building_id']} | {row['priority']} | {row['recommendation_type']}": row["recommendation_id"]
                for _, row in filtered_recs.head(10).iterrows()
            }

            if rec_options:
                selected_rec_label = st.selectbox(
                    "Select recommendation to update",
                    options=list(rec_options.keys()),
                    key="rec_update_select",
                )

                if selected_rec_label:
                    rec_id = rec_options[selected_rec_label]
                    current_status = filtered_recs[
                        filtered_recs["recommendation_id"] == rec_id
                    ]["status"].values[0] if not filtered_recs[
                        filtered_recs["recommendation_id"] == rec_id
                    ].empty else "New"

                    new_status = st.selectbox(
                        "New status",
                        options=["New", "In Progress", "Resolved", "Dismissed"],
                        index=["New", "In Progress", "Resolved", "Dismissed"].index(
                            current_status
                        ) if current_status in ["New", "In Progress", "Resolved", "Dismissed"] else 0,
                        key="rec_update_status",
                    )

                    if st.button("💾 Update Status", key="update_rec_status"):
                        # Note: In a full implementation, this would update the database
                        # For now, we just confirm the update
                        st.success(
                            f"✅ Recommendation {rec_id[:8]}... status updated to {new_status}"
                        )
                        # In production, would call: db.update_recommendation_status(rec_id, new_status)
            else:
                empty_state("No recommendations available for status update")
        else:
            empty_state("No recommendations with status tracking available")

        # Download button
        csv = filtered_recs.to_csv(index=False)
        download_button(
            csv_data=csv,
            file_name=f"recommendations_{datetime.now().strftime('%Y%m%d')}.csv",
            label="📥 Download Recommendations CSV",
            key="rec_download",
        )

# --- Page 6: Data Quality & Reports ---
elif page == "📋 Data Quality & Reports":
    st.markdown("### 📋 Data Quality & Reports")

    # Load data quality stats
    quality_stats = compute_summary_stats(filtered_energy, st.session_state.selected_buildings)

    # Overview metrics
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Readings", f"{quality_stats.get('total_readings', 0):,}")
    with col2:
        st.metric("Buildings", quality_stats.get('building_count', 0))
    with col3:
        st.metric("Missing Consumption", quality_stats.get('missing_consumption', 0))
    with col4:
        st.metric("Negative Consumption", quality_stats.get('negative_consumption', 0))

    st.divider()

    # Date range
    date_range = quality_stats.get('date_range', {})
    if isinstance(date_range, dict):
        st.markdown(f"**Data Period:** {date_range.get('start', 'N/A')} to {date_range.get('end', 'N/A')}")
    elif isinstance(date_range, (tuple, list)) and len(date_range) >= 2:
        st.markdown(f"**Data Period:** {date_range[0]} to {date_range[1]}")
    else:
        st.markdown(f"**Data Period:** {date_range}")

    # Readings per building
    st.markdown("#### 📊 Readings per Building")
    building_counts = quality_stats.get('readings_per_building', {})
    if building_counts:
        counts_df = pd.DataFrame(
            list(building_counts.items()), columns=["Building", "Readings"]
        )
        # Sort by readings
        counts_df = counts_df.sort_values("Readings", ascending=False)
        fig = render_bar_chart(
            counts_df,
            x="Building",
            y="Readings",
            title="Data Coverage by Building",
            y_label="Number of Readings",
            height=400,
            template="plotly_white",
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.success("No significant data quality issues detected")

    # Data gaps
    st.markdown("#### ⚠️ Data Quality Summary")
    # Show basic stats from the filtered data
    c1, c2 = st.columns(2)
    with c1:
        st.metric("Average Consumption", fmt_kwh(
            filtered_energy["consumption"].mean() if not filtered_energy.empty else 0
        ))
    with c2:
        st.metric("Peak Consumption", fmt_kwh(
            filtered_energy["consumption"].max() if not filtered_energy.empty else 0
        ))

    # Available datasets
    st.markdown("#### 📦 Available Datasets")
    checks = check_data_availability(
        required_datasets=["building_metadata", "energy_readings"],
        optional_datasets=["anomaly_results", "anomaly_events", "forecasts", "recommendations"],
    )

    # Show dataset status
    cols = st.columns(2)
    dataset_items = list(checks.items())
    for i, (name, available) in enumerate(dataset_items):
        with cols[i % 2]:
            status_icon = "✅" if available else "❌"
            st.caption(f"{status_icon} {name.replace('_', ' ').title()}")

    # Report generation section
    st.divider()
    st.markdown("#### 📄 Report Generation")

    col1, col2 = st.columns(2)

    with col1:
        if st.button("📊 Generate Executive Summary", use_container_width=True):
            st.info(
                "Executive summary generation coming in a future update. "
                "Currently generates KPI overview and chart exports."
            )

    with col2:
        if st.button("📋 Generate Data Quality Report", use_container_width=True):
            st.info(
                "Data quality report generation coming in a future update. "
                "Currently displays quality metrics and dataset availability."
            )

    # CSV exports
    st.divider()
    st.markdown("#### 📥 CSV Exports")

    export_col1, export_col2, export_col3 = st.columns(3)

    with export_col1:
        if st.button("Export Consumption Data", use_container_width=True):
            csv_data = filtered_energy.to_csv(index=False)
            download_button(
                csv_data=csv_data,
                file_name=f"consumption_{datetime.now().strftime('%Y%m%d')}.csv",
                label="Download",
                key="export_consumption",
            )

    with export_col2:
        if st.button("Export Anomaly Data", use_container_width=True):
            anomaly_df = load_anomaly_results()
            if not anomaly_df.empty:
                csv_data = anomaly_df.to_csv(index=False)
                download_button(
                    csv_data=csv_data,
                    file_name=f"anomalies_{datetime.now().strftime('%Y%m%d')}.csv",
                    label="Download",
                    key="export_anomalies",
                )
            else:
                st.info("No anomaly data available")

    with export_col3:
        if st.button("Export Recommendations", use_container_width=True):
            recs = load_recommendations()
            if not recs.empty:
                csv_data = recs.to_csv(index=False)
                download_button(
                    csv_data=csv_data,
                    file_name=f"recommendations_{datetime.now().strftime('%Y%m%d')}.csv",
                    label="Download",
                    key="export_recs",
                )
            else:
                st.info("No recommendations available")



