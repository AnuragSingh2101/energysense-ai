"""
Phase 6: Shared Data Layer for EnergySense AI Dashboard

Reusable functions to load and validate data from SQLite database
and other sources. Caches expensive read-only operations.
"""

import pandas as pd
import numpy as np
import sqlite3
import logging
from pathlib import Path
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any, Tuple
import streamlit as st

logger = logging.getLogger(__name__)


# ── Paths ────────────────────────────────────────────────────────────────────

DB_PATH = Path("data/processed/energysense.db")
BUILDING_METADATA_PATH = Path("data/processed/building_metadata.csv")
ENERGY_READINGS_PATH = Path("data/processed/energy_readings.csv")
ANOMALY_RESULTS_PATH = Path("data/processed/anomaly_results.parquet")
ANOMALY_EVENTS_PATH = Path("data/processed/anomaly_events.parquet")
FORECASTS_PATH = Path("data/processed/forecasts.parquet")
RECOMMENDATIONS_PATH = Path("data/processed/energy_recommendations.csv")


# ── Caching ────────────────────────────────────────────────────────────────────

@st.cache_data(ttl=300, show_spinner=False)
def load_building_metadata() -> pd.DataFrame:
    """Load building metadata from SQLite or CSV."""
    if DB_PATH.exists():
        try:
            conn = sqlite3.connect(str(DB_PATH))
            df = pd.read_sql_query("SELECT * FROM building_metadata", conn)
            conn.close()
            if not df.empty and "building_id" in df.columns:
                return df
        except Exception as e:
            logger.warning(f"SQL load failed: {e}")

    # Fallback to CSV
    if BUILDING_METADATA_PATH.exists():
        df = pd.read_csv(str(BUILDING_METADATA_PATH))
        if "building_id" in df.columns:
            return df

    st.error("❌ No building metadata found. Please run Phase 1 preprocessing.")
    return pd.DataFrame()


@st.cache_data(ttl=300, show_spinner=False)
def load_energy_readings(
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    building_ids: Optional[List[str]] = None,
) -> pd.DataFrame:
    """Load energy readings with optional filtering."""
    if not DB_PATH.exists():
        st.error("❌ Database not found at data/processed/energysense.db")
        return pd.DataFrame()

    conn = sqlite3.connect(str(DB_PATH))
    query = """
        SELECT building_id, timestamp, electricity_consumption
        FROM energy_readings
        WHERE 1=1
    """
    params = []

    if building_ids and len(building_ids) > 0:
        placeholders = ",".join(["?"] * len(building_ids))
        query += f" AND building_id IN ({placeholders})"
        params.extend(building_ids)

    if start_date:
        query += " AND timestamp >= ?"
        params.append(start_date)

    if end_date:
        query += " AND timestamp <= ?"
        params.append(end_date)

    query += " ORDER BY timestamp"

    df = pd.read_sql_query(query, conn, params=params)
    conn.close()

    if not df.empty:
        df["ts"] = pd.to_datetime(df["timestamp"])
        df = df.sort_values(["building_id", "ts"]).reset_index(drop=True)
        df = df.rename(columns={"electricity_consumption": "consumption"})
        df["consumption"] = df["consumption"].astype(float)

    return df


@st.cache_data(ttl=300, show_spinner=False)
def load_anomaly_results(building_ids: Optional[List[str]] = None) -> pd.DataFrame:
    """Load anomaly results, gracefully handling missing parquet files."""
    if ANOMALY_RESULTS_PATH.exists():
        try:
            df = pd.read_parquet(str(ANOMALY_RESULTS_PATH))
            if building_ids and "building_id" in df.columns:
                df = df[df["building_id"].isin(building_ids)]
            return df
        except Exception as e:
            logger.warning(f"Failed to load anomaly results: {e}")

    # Return empty DataFrame with expected columns
    return pd.DataFrame(columns=["building_id", "anomaly_score", "severity",
                                  "method", "timestamp"])


@st.cache_data(ttl=300, show_spinner=False)
def load_anomaly_events(building_ids: Optional[List[str]] = None) -> pd.DataFrame:
    """Load anomaly events, gracefully handling missing parquet files."""
    if ANOMALY_EVENTS_PATH.exists():
        try:
            df = pd.read_parquet(str(ANOMALY_EVENTS_PATH))
            if building_ids and "building_id" in df.columns:
                df = df[df["building_id"].isin(building_ids)]
            return df
        except Exception as e:
            logger.warning(f"Failed to load anomaly events: {e}")

    # Return empty DataFrame with expected columns
    return pd.DataFrame(columns=["building_id", "event_id", "start_timestamp",
                                  "end_timestamp", "duration_hours", "max_severity",
                                  "num_readings"])


@st.cache_data(ttl=300, show_spinner=False)
def load_forecasts(building_ids: Optional[List[str]] = None) -> pd.DataFrame:
    """Load forecast results, gracefully handling missing parquet files."""
    if FORECASTS_PATH.exists():
        try:
            df = pd.read_parquet(str(FORECASTS_PATH))
            if building_ids and "building_id" in df.columns:
                df = df[df["building_id"].isin(building_ids)]
            return df
        except Exception as e:
            logger.warning(f"Failed to load forecasts: {e}")

    # Return empty DataFrame with expected columns
    return pd.DataFrame(columns=["building_id", "forecast_timestamp",
                                  "predicted_consumption", "model_name",
                                  "forecast_horizon"])


@st.cache_data(ttl=300, show_spinner=False)
def load_recommendations(building_ids: Optional[List[str]] = None) -> pd.DataFrame:
    """Load optimization recommendations from database."""
    if not DB_PATH.exists():
        st.error("❌ Database not found")
        return pd.DataFrame()

    conn = sqlite3.connect(str(DB_PATH))
    query = """
        SELECT building_id, opportunity_type, title, description,
               recommended_action, supporting_evidence, measured_values,
               baseline_values, priority, confidence, generated_at,
               related_anomaly_event_ids, status
        FROM recommendations
    """
    params = []

    if building_ids and len(building_ids) > 0:
        placeholders = ",".join(["?"] * len(building_ids))
        query += f" WHERE building_id IN ({placeholders})"
        params.extend(building_ids)

    try:
        recs = pd.read_sql_query(query, conn, params=params)
        conn.close()
        return recs
    except Exception:
        conn.close()
        rec_csv = Path("data/processed/energy_recommendations.csv")
        if rec_csv.exists():
            recs = pd.read_csv(rec_csv)
            if building_ids and len(building_ids) > 0 and "building_id" in recs.columns:
                recs = recs[recs["building_id"].isin(building_ids)]
            return recs
        return pd.DataFrame()


@st.cache_data(ttl=300, show_spinner=False)
def load_all_building_ids() -> List[str]:
    """Load all building IDs from the database."""
    if not DB_PATH.exists():
        return []

    conn = sqlite3.connect(str(DB_PATH))
    cursor = conn.cursor()
    cursor.execute("SELECT DISTINCT building_id FROM energy_readings ORDER BY building_id")
    ids = [row[0] for row in cursor.fetchall()]
    conn.close()
    return ids


@st.cache_data(ttl=300, show_spinner=False)
def load_building_categories() -> Dict[str, str]:
    """Map building_id -> category from metadata."""
    meta = load_building_metadata()
    if not meta.empty and "building_id" in meta.columns and "primaryspaceusage" in meta.columns:
        return dict(zip(meta["building_id"], meta["primaryspaceusage"]))
    return {}


@st.cache_data(ttl=300, show_spinner=False)
def load_date_range() -> Tuple[datetime, datetime]:
    """Get the overall date range from the energy readings."""
    df = load_energy_readings()
    if df.empty:
        return datetime(2016, 1, 1), datetime(2017, 12, 31)

    min_ts = df["ts"].min()
    max_ts = df["ts"].max()
    return min_ts, max_ts


# ── Helper: filter buildings by category ─────────────────────────────────────

def filter_buildings_by_category(
    all_buildings: List[str],
    category: Optional[str] = None,
) -> List[str]:
    """Filter building list by primaryspaceusage category."""
    if not category:
        return all_buildings

    meta = load_building_metadata()
    if meta.empty:
        return all_buildings

    # Build category map
    category_map = {}
    for _, row in meta.iterrows():
        bid = row.get("building_id", "")
        cat = row.get("primaryspaceusage", "")
        if bid and cat:
            category_map[bid] = cat

    # Filter
    filtered = [b for b in all_buildings if category_map.get(b) == category]
    return filtered if filtered else all_buildings


# ── Helper: safe numeric formatting ──────────────────────────────────────────

def fmt_kwh(val: Any) -> str:
    """Format consumption value in kWh."""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "N/A"
    return f"{float(val):,.1f}"


def fmt_pct(val: Any) -> str:
    """Format percentage value."""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "N/A"
    return f"{float(val):.1f}%"


def fmt_date(val: Any) -> str:
    """Format datetime value."""
    if val is None:
        return "N/A"
    if isinstance(val, str):
        try:
            val = pd.to_datetime(val)
        except Exception:
            return val
    return val.strftime("%Y-%m-%d %H:%M")


def fmt_percentile(val: Any) -> str:
    """Format percentile/ratio value."""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "N/A"
    return f"{float(val):.1f}"


# ── Helper: safe DataFrame subsetting ───────────────────────────────────────

def apply_date_filter(
    df: pd.DataFrame,
    start_date: Optional[datetime],
    end_date: Optional[datetime],
) -> pd.DataFrame:
    """Apply date range filter to a DataFrame with timestamp column."""
    if df.empty:
        return df

    if "ts" in df.columns:
        mask = (df["ts"] >= pd.Timestamp(start_date)) & (df["ts"] <= pd.Timestamp(end_date))
        return df[mask].copy()
    elif "timestamp" in df.columns:
        mask = (df["timestamp"] >= str(start_date)) & (df["timestamp"] <= str(end_date))
        return df[mask].copy()

    return df


def apply_building_filter(
    df: pd.DataFrame,
    building_ids: List[str],
) -> pd.DataFrame:
    """Apply building ID filter to a DataFrame."""
    if df.empty or not building_ids:
        return df

    if "building_id" in df.columns:
        return df[df["building_id"].isin(building_ids)].copy()

    return df


# ── Helper: anomaly severity mapping ─────────────────────────────────────────

ANOMALY_SEVERITY_MAP = {
    "low": "Low",
    "medium": "Medium",
    "high": "High",
    "critical": "Critical",
    "unknown": "Unknown",
}


def map_anomaly_severity(severity: Any) -> str:
    """Map anomaly severity to display label."""
    if severity is None:
        return "Unknown"
    return ANOMALY_SEVERITY_MAP.get(str(severity).lower(), str(severity).title())


# ── Helper: recommendation status ────────────────────────────────────────────

def map_priority_color(priority: str) -> str:
    """Get color class for priority level."""
    colors = {
        "critical": "critical",
        "high": "high",
        "medium": "medium",
        "low": "low",
    }
    return colors.get(priority.lower(), "medium")


def map_status_label(status: str) -> str:
    """Map recommendation status to display label."""
    return status.title() if status else "New"


# ── Helper: build summary stats ─────────────────────────────────────────────

@st.cache_data(ttl=300, show_spinner=False)
def compute_summary_stats(
    df: pd.DataFrame,
    building_ids: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Compute summary statistics for a filtered dataset."""
    if df.empty:
        return {
            "total_consumption_kwh": 0,
            "avg_hourly_kwh": 0,
            "building_count": 0,
            "total_readings": 0,
            "anomaly_count": 0,
            "anomaly_rate_pct": 0,
            "date_range": "N/A",
        }

    # Apply building filter
    if building_ids:
        df = df[df["building_id"].isin(building_ids)]

    total_kwh = df["consumption"].sum()
    avg_hourly = df["consumption"].mean()
    n_buildings = df["building_id"].nunique()
    total_readings = len(df)

    # Anomaly count
    anomaly_df = load_anomaly_results(building_ids)
    anomaly_count = 0
    if not anomaly_df.empty and "is_anomaly" in anomaly_df.columns:
        anomaly_count = int(anomaly_df["is_anomaly"].sum())

    anomaly_rate = (anomaly_count / total_readings * 100) if total_readings > 0 else 0

    # Date range
    if "ts" in df.columns:
        min_date = df["ts"].min()
        max_date = df["ts"].max()
        date_range = f"{min_date.strftime('%Y-%m-%d')} to {max_date.strftime('%Y-%m-%d')}"
    else:
        date_range = "N/A"

    return {
        "total_consumption_kwh": total_kwh,
        "avg_hourly_kwh": avg_hourly,
        "building_count": n_buildings,
        "total_readings": total_readings,
        "anomaly_count": anomaly_count,
        "anomaly_rate_pct": anomaly_rate,
        "date_range": date_range,
    }