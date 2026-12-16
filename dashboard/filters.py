"""
Phase 6: Shared Sidebar Filters for EnergySense AI Dashboard

Provides consistent filtering controls across all dashboard pages.
"""

import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path
from typing import List, Optional, Dict, Any, Tuple
from datetime import datetime, timedelta

from dashboard.data_loader import (
    load_building_metadata,
    load_energy_readings,
    load_all_building_ids,
    load_building_categories,
    load_date_range,
    filter_buildings_by_category,
    apply_date_filter,
    apply_building_filter,
    fmt_date,
)


# ── Page config ──────────────────────────────────────────────────────────────

def page_config():
    """Set Streamlit page config."""
    st.set_page_config(
        page_title="EnergySense AI – Smart Building Energy Analytics",
        page_icon="⚡",
        layout="wide",
        initial_sidebar_state="expanded",
    )


# ── Building selector ───────────────────────────────────────────────────────

def building_selector(
    label: str = "🏢 Building Selection",
    format_func: str = "building_id",
    default: Optional[List[str]] = None,
    filter_category: Optional[str] = None,
    key_suffix: str = "",
) -> List[str]:
    """
    Render a multi-select dropdown for building selection in the sidebar.

    Parameters
    ----------
    label : str
        Sidebar section label.
    format_func : str
        How to display each building (currently only 'building_id' supported).
    default : Optional[List[str]]
        Default selected buildings. If None, selects first 3-5 buildings.
    filter_category : Optional[str]
        If set, only show buildings of this category.
    key_suffix : str
        Streamlit widget key suffix.

    Returns
    -------
    List[str]
        Selected building IDs.
    """
    all_buildings = load_all_building_ids()

    # Apply category filter if requested
    if filter_category:
        all_buildings = filter_buildings_by_category(all_buildings, filter_category)

    # Set defaults
    if default is None:
        default = all_buildings[:5] if len(all_buildings) > 5 else all_buildings

    # Ensure defaults are valid
    default = [b for b in default if b in all_buildings]
    if not default:
        default = all_buildings[:1] if all_buildings else []

    # Selector
    selected = st.sidebar.multiselect(
        label,
        options=all_buildings,
        default=default,
        key=f"buildings_{key_suffix}",
    )

    return selected


def building_selector_single(
    label: str = "🏢 Building",
    default: Optional[str] = None,
    key_suffix: str = "",
) -> Optional[str]:
    """
    Render a single-building selector (selectbox) in the sidebar.

    Returns
    -------
    Optional[str]
        Selected building ID, or None if no selection.
    """
    all_buildings = load_all_building_ids()

    if default is None:
        default = all_buildings[0] if all_buildings else None

    if default and default not in all_buildings:
        default = None

    selected = st.sidebar.selectbox(
        label,
        options=all_buildings if all_buildings else ["No buildings available"],
        index=all_buildings.index(default) if default and default in all_buildings else 0,
        key=f"building_single_{key_suffix}",
    )

    return selected if selected != "No buildings available" else None


# ── Date range filter ───────────────────────────────────────────────────────

def date_range_filter(
    label: str = "📅 Date Range",
    default_days: int = 30,
    key_suffix: str = "",
) -> Tuple[Optional[datetime], Optional[datetime]]:
    """
    Render a date range filter in the sidebar.

    Returns
    -------
    Tuple[Optional[datetime], Optional[datetime]]
        (start_date, end_date) or (None, None) if no data.
    """
    min_ts, max_ts = load_date_range()

    if min_ts is None or max_ts is None:
        st.sidebar.warning("No date data available")
        return None, None

    # Default: last N days from max
    default_start = max_ts - timedelta(days=default_days)
    default_start = max(default_start, min_ts)

    selected = st.sidebar.date_input(
        label,
        value=(default_start, max_ts),
        min_value=min_ts,
        max_value=max_ts,
        key=f"date_{key_suffix}",
    )

    if len(selected) == 2:
        start_date = pd.Timestamp(selected[0])
        end_date = pd.Timestamp(selected[1])
        return start_date, end_date

    return None, None


def date_filter_only(
    df: pd.DataFrame,
    start_date: Optional[datetime],
    end_date: Optional[datetime],
) -> pd.DataFrame:
    """Apply date filter to a DataFrame."""
    return apply_date_filter(df, start_date, end_date)


# ── Building category filter ────────────────────────────────────────────────

def building_category_selector(
    label: str = "🏷️ Building Category",
    key_suffix: str = "",
) -> Optional[str]:
    """
    Render a building category selector in the sidebar.

    Returns
    -------
    Optional[str]
        Selected category name, or None.
    """
    meta = load_building_metadata()
    if meta.empty:
        return None

    categories = sorted(meta["primaryspaceusage"].dropna().unique().tolist())
    if not categories:
        return None

    selected = st.sidebar.selectbox(
        label,
        options=["All"] + categories,
        key=f"category_{key_suffix}",
    )

    return None if selected == "All" else selected


# ── Priority filter ─────────────────────────────────────────────────────────

def priority_filter(
    label: str = "🎯 Priority Filter",
    options: List[str] = ["High", "Medium", "Low"],
    default: Optional[List[str]] = None,
    key_suffix: str = "",
) -> List[str]:
    """
    Render a priority multi-select filter.

    Returns
    -------
    List[str]
        Selected priority levels.
    """
    if default is None:
        default = options

    selected = st.sidebar.multiselect(
        label,
        options=options,
        default=default,
        key=f"priority_{key_suffix}",
    )

    return selected if selected else options


# ── Status filter (for recommendations) ─────────────────────────────────────

def recommendation_status_filter(
    label: str = "✅ Status Filter",
    options: List[str] = ["New", "In Progress", "Resolved", "Dismissed"],
    default: Optional[List[str]] = None,
    key_suffix: str = "",
) -> List[str]:
    """
    Render a recommendation status multi-select filter.

    Returns
    -------
    List[str]
        Selected status levels.
    """
    if default is None:
        default = options

    selected = st.sidebar.multiselect(
        label,
        options=options,
        default=default,
        key=f"status_{key_suffix}",
    )

    return selected if selected else options


# ── Reset filters button ────────────────────────────────────────────────────

def reset_filters_button(key: str = "reset") -> None:
    """
    Render a button to reset all filters.

    When clicked, clears all session state filter variables.
    """
    if st.sidebar.button("🔄 Reset All Filters", key=key):
        # Clear known filter keys
        for key_name in [
            "buildings",
            "building_single",
            "category",
            "priority",
            "status",
            "date",
        ]:
            if f"{key_name}_{key}" in st.session_state:
                del st.session_state[f"{key_name}_{key}"]
        st.rerun()


# ── KPI summary cards ──────────────────────────────────────────────────────

def kpi_cards(
    stats: Dict[str, Any],
    label_mapping: Optional[Dict[str, str]] = None,
) -> None:
    """
    Render KPI cards from a summary stats dictionary.

    Parameters
    ----------
    stats : Dict[str, Any]
        Dictionary of KPI values.
    label_mapping : Optional[Dict[str, str]]
        Optional mapping of stat keys to display labels.
    """
    if label_mapping is None:
        label_mapping = {
            "total_consumption_kwh": "Total Consumption (kWh)",
            "avg_hourly_kwh": "Avg Hourly (kWh)",
            "building_count": "Buildings Analyzed",
            "total_readings": "Total Readings",
            "anomaly_count": "Anomalies Detected",
            "anomaly_rate_pct": "Anomaly Rate",
            "date_range": "Data Period",
        }

    # Use columns based on number of items
    items = list(stats.items())
    n = min(len(items), 6)
    cols = st.columns(n)

    for i, (key, val) in enumerate(items[:n]):
        with cols[i]:
            label = label_mapping.get(key, key.replace("_", " ").title())
            # Format value
            if key == "anomaly_rate_pct":
                formatted = f"{val:.1f}%" if val != 0 else "N/A"
            elif key == "total_consumption_kwh":
                formatted = f"{val:,.0f}" if val != 0 else "N/A"
            elif key in ("total_readings", "building_count"):
                formatted = f"{val:,}" if val != 0 else "N/A"
            else:
                formatted = fmt_kwh(val) if not isinstance(val, str) else val

            # Determine if delta is appropriate
            if key == "anomaly_rate_pct" and val > 0:
                delta_label = f"+{val:.1f}% above normal"
            elif key == "total_consumption_kwh" and val > 0:
                delta_label = f"Consumption detected"
            else:
                delta_label = None

            st.metric(label=label, value=formatted, delta=delta_label)


# ── Empty state helper ─────────────────────────────────────────────────────

def empty_state(
    message: str,
    icon: str = "ℹ️",
    subtitle: str = "",
) -> None:
    """
    Render a consistent empty state message.

    Parameters
    ----------
    message : str
        Main message to display.
    icon : str
        Icon to show.
    subtitle : str
        Optional subtitle.
    """
    st.info(f"{icon} **{message}**")
    if subtitle:
        st.caption(subtitle)


# ── Data validity checker ───────────────────────────────────────────────────

def check_data_availability(
    required_datasets: List[str],
    optional_datasets: Optional[List[str]] = None,
) -> Dict[str, bool]:
    """
    Check which datasets are available in the dashboard.

    Parameters
    ----------
    required_datasets : List[str]
        Dataset names that must be present.
    optional_datasets : Optional[List[str]]
        Dataset names that are nice-to-have.

    Returns
    -------
    Dict[str, bool]
        Mapping of dataset name to availability status.
    """
    from dashboard.data_loader import (
        load_building_metadata,
        load_energy_readings,
        load_anomaly_results,
        load_anomaly_events,
        load_forecasts,
        load_recommendations,
    )

    checks = {}

    # Building metadata
    checks["building_metadata"] = not load_building_metadata().empty

    # Energy readings
    checks["energy_readings"] = not load_energy_readings().empty

    # Anomaly results
    checks["anomaly_results"] = not load_anomaly_results().empty

    # Anomaly events
    if optional_datasets and "anomaly_events" in optional_datasets:
        checks["anomaly_events"] = not load_anomaly_events().empty
    else:
        checks["anomaly_events"] = ANOMALY_EVENTS_PATH.exists()

    # Forecasts
    checks["forecasts"] = not load_forecasts().empty

    # Recommendations
    if optional_datasets and "recommendations" in optional_datasets:
        checks["recommendations"] = not load_recommendations().empty
    else:
        checks["recommendations"] = RECOMMENDATIONS_PATH.exists()

    return checks


def fmt_date(value) -> str:
    """Format a date/timestamp value for display."""
    if value is None:
        return "N/A"
    try:
        import pandas as pd
        return pd.to_datetime(value).strftime("%Y-%m-%d")
    except Exception:
        return str(value)


def fmt_kwh(value) -> str:
    """Format an energy value in kWh for display."""
    if value is None:
        return "N/A"
    try:
        v = float(value)
        if abs(v) >= 1_000_000:
            return f"{v / 1_000_000:,.2f} MWh"
        return f"{v:,.1f} kWh"
    except Exception:
        return str(value)


def fmt_pct(value) -> str:
    """Format a percentage value for display."""
    if value is None:
        return "N/A"
    try:
        return f"{float(value):.1f}%"
    except Exception:
        return str(value)
