"""
Phase 6: Shared UI Components for EnergySense AI Dashboard

Reusable components for KPI cards, Plotly charts, data tables,
and other visual elements used across dashboard pages.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from typing import Dict, List, Optional, Any, Tuple
from pathlib import Path


# ── Color palettes ───────────────────────────────────────────────────────────

PRIORITY_COLORS = {
    "critical": "#ef4444",  # red-500
    "high": "#f87171",      # red-400
    "medium": "#f6e05e",    # yellow-400
    "low": "#84cc16",       # lime-400
}

CATEGORY_COLORS = {
    "Office": "#3b82f6",    # blue-500
    "Education": "#10b981", # emerald-500
    "Public services": "#8b5cf6", # violet-500
    "Lodging/residential": "#ec4899", # pink-500
    "Parking": "#6b7280",   # gray-500
}

SEVERITY_COLORS = {
    "low": "#22c55e",       # green-400
    "medium": "#eab308",    # yellow-400
    "high": "#f87171",      # red-400
    "critical": "#78350f",  # orange-900
    "unknown": "#6b7280",   # gray-500
}


# ── Chart rendering ──────────────────────────────────────────────────────────


def render_line_chart(
    df: pd.DataFrame,
    x: str,
    y: str | List[str],
    title: str,
    x_label: str = "",
    y_label: str = "",
    height: int = 400,
    template: str = "plotly_white",
    **kwargs,
) -> go.Figure:
    """
    Render a line chart with Plotly.

    Parameters
    ----------
    df : pd.DataFrame
        Data to plot.
    x : str
        Column name for x-axis.
    y : str | List[str]
        Column name or list of column names for y-axis.
    title : str
        Chart title.
    x_label : str
        X-axis label (defaults to column name).
    y_label : str
        Y-axis label (defaults to column name).
    height : int
        Chart height in pixels.
    template : str
        Plotly template name.

    Returns
    -------
    go.Figure
        Plotly figure object.
    """
    if df.empty:
        fig = go.Figure()
        fig.add_annotation(
            text="No data available",
            xref="paper", yref="paper",
            x=0.5, y=0.5,
            showarrow=False,
        )
        return fig

    # Normalize y to list
    y_cols = [y] if isinstance(y, str) else y

    # Filter out columns not in df
    y_cols = [c for c in y_cols if c in df.columns]

    if not y_cols:
        fig = go.Figure()
        fig.add_annotation(
            text="No matching columns found",
            xref="paper", yref="paper",
            x=0.5, y=0.5,
            showarrow=False,
        )
        return fig

    fig = go.Figure()

    # Determine color cycle
    colors = kwargs.pop("colors", None)

    for i, col in enumerate(y_cols):
        color = colors[i] if colors and i < len(colors) else None
        fig.add_trace(go.Scatter(
            x=df[x],
            y=df[col],
            mode="lines+markers" if kwargs.get("markers", True) else "lines",
            name=col if not kwargs.get("simple_name", False) else None,
            line=dict(
                color=color or px.colors.qualitative.Set1[i % len(px.colors.qualitative.Set1)],
                width=kwargs.get("line_width", 2),
                dash=kwargs.get("dash", None),
            ),
            marker=dict(
                size=kwargs.get("marker_size", 4),
                color=color or px.colors.qualitative.Set1[i % len(px.colors.qualitative.Set1)],
                opacity=kwargs.get("marker_opacity", 0.6),
            ),
            hovertemplate=f"{x}: %{{x}}<br>{col}: %{{y:.2f}}<extra></extra>",
        ))

    fig.update_layout(
        title=dict(text=title, x=0.5, xanchor="center"),
        xaxis_title=x_label or x,
        yaxis_title=y_label or (y_cols[0] if y_cols else ""),
        template=template,
        height=height,
        hovermode=kwargs.get("hovermode", "x unified"),
        showlegend=kwargs.get("show_legend", True),
    )

    return fig


def render_bar_chart(
    df: pd.DataFrame,
    x: str,
    y: str,
    title: str,
    x_label: str = "",
    y_label: str = "",
    height: int = 400,
    template: str = "plotly_white",
    orientation: str = "v",
    **kwargs,
) -> go.Figure:
    """
    Render a bar chart with Plotly.

    Parameters
    ----------
    df : pd.DataFrame
        Data to plot.
    x : str
        Column name for x-axis.
    y : str
        Column name for y-axis.
    title : str
        Chart title.
    x_label : str
        X-axis label.
    y_label : str
        Y-axis label.
    height : int
        Chart height in pixels.
    template : str
        Plotly template name.
    orientation : str
        "v" for vertical, "h" for horizontal.

    Returns
    -------
    go.Figure
        Plotly figure object.
    """
    if df.empty:
        fig = go.Figure()
        fig.add_annotation(
            text="No data available",
            xref="paper", yref="paper",
            x=0.5, y=0.5,
            showarrow=False,
        )
        return fig

    fig = go.Figure(data=go.Bar(
        x=df[x] if orientation == "v" else df[y],
        y=df[y] if orientation == "v" else df[x],
        marker_color=kwargs.get(
            "colors",
            px.colors.qualitative.Set1[:len(df)],
        ),
        orientation=orientation,
        showlegend=kwargs.get("show_legend", False),
    ))

    fig.update_layout(
        title=dict(text=title, x=0.5, xanchor="center"),
        xaxis_title=x_label or x,
        yaxis_title=y_label or y,
        template=template,
        height=height,
        showlegend=kwargs.get("show_legend", False),
    )

    return fig


def render_pie_chart(
    df: pd.DataFrame,
    values: str,
    names: str,
    title: str,
    height: int = 350,
    template: str = "plotly_white",
    **kwargs,
) -> go.Figure:
    """
    Render a pie chart with Plotly.

    Parameters
    ----------
    df : pd.DataFrame
        Data to plot.
    values : str
        Column name for pie values.
    names : str
        Column name for pie labels.
    title : str
        Chart title.
    height : int
        Chart height in pixels.

    Returns
    -------
    go.Figure
        Plotly figure object.
    """
    if df.empty or values not in df.columns or names not in df.columns:
        fig = go.Figure()
        fig.add_annotation(
            text="No data available",
            xref="paper", yref="paper",
            x=0.5, y=0.5,
            showarrow=False,
        )
        return fig

    fig = go.Figure(data=go.Pie(
        values=df[values],
        names=df[names],
        hole=kwargs.get("hole", 0),
        marker=dict(colors=kwargs.get("colors", px.colors.qualitative.Pastel)),
        showlegend=kwargs.get("show_legend", True),
    ))

    fig.update_layout(
        title=dict(text=title, x=0.5, xanchor="center"),
        template=template,
        height=height,
    )

    return fig


# ── Consumption profile charts ───────────────────────────────────────────────

def render_hourly_profile(
    df: pd.DataFrame,
    title: str = "Hourly Consumption Profile",
    height: int = 400,
) -> go.Figure:
    """
    Render hourly consumption profile (average by hour of day).

    Parameters
    ----------
    df : pd.DataFrame
        Data with 'hour' and 'consumption' or 'avg_consumption' columns.

    Returns
    -------
    go.Figure
        Plotly figure.
    """
    if df.empty:
        fig = go.Figure()
        fig.add_annotation(
            text="No data available",
            xref="paper", yref="paper",
            x=0.5, y=0.5,
            showarrow=False,
        )
        return fig

    # Average by hour
    val_col = next((c for c in ["consumption", "avg_consumption", "electricity_consumption"] if c in df.columns), None)
    if "hour" in df.columns and val_col:
        hourly = df.groupby("hour")[val_col].mean().reset_index()
        hourly.columns = ["hour", "avg_consumption"]
    elif "timestamp" in df.columns and val_col:
        tmp = df.copy()
        tmp["hour"] = pd.to_datetime(tmp["timestamp"]).dt.hour
        hourly = tmp.groupby("hour")[val_col].mean().reset_index()
        hourly.columns = ["hour", "avg_consumption"]
    elif hasattr(df.index, "hour") and val_col:
        hourly = df.groupby(df.index.hour)[val_col].mean().reset_index()
        hourly.columns = ["hour", "avg_consumption"]
    else:
        hourly = pd.DataFrame({"hour": list(range(24)), "avg_consumption": [0.0] * 24})

    # Ensure hour is 0-23
    if "hour" in hourly.columns:
        hourly["hour"] = hourly["hour"].astype(int) % 24
        hourly = hourly.sort_values("hour")

    fig = go.Figure(go.Scatter(
        x=hourly["hour"],
        y=hourly["avg_consumption"],
        mode="lines+markers",
        line=dict(color="#3b82f6", width=3),
        marker=dict(size=6, color="#3b82f6"),
    ))

    fig.update_layout(
        title=dict(text=title, x=0.5, xanchor="center"),
        xaxis_title="Hour of Day",
        yaxis_title="Average Consumption (kWh)",
        template="plotly_white",
        height=height,
        xaxis=dict(tickmode="linear", dtick=1, tick0=0),
        showlegend=False,
    )

    return fig


def render_daily_trend(
    df: pd.DataFrame,
    title: str = "Daily Consumption Trend",
    height: int = 400,
) -> go.Figure:
    """
    Render daily consumption trend.

    Parameters
    ----------
    df : pd.DataFrame
        Data with 'date' and 'total_consumption' or similar columns.

    Returns
    -------
    go.Figure
        Plotly figure.
    """
    if df.empty:
        fig = go.Figure()
        fig.add_annotation(
            text="No data available",
            xref="paper", yref="paper",
            x=0.5, y=0.5,
            showarrow=False,
        )
        return fig

    # Try common column names
    date_col = None
    for col in ["date", "timestamp", "ds", "dt"]:
        if col in df.columns:
            date_col = col
            break

    value_col = None
    for col in ["total_consumption", "consumption", "value", "y"]:
        if col in df.columns:
            value_col = col
            break

    if not date_col or not value_col:
        # Fallback: try first two numeric columns
        if len(df.columns) >= 2:
            date_col = df.columns[0]
            value_col = df.columns[1]
        else:
            fig = go.Figure()
            fig.add_annotation(
                text="No suitable columns found",
                xref="paper", yref="paper",
                x=0.5, y=0.5,
                showarrow=False,
            )
            return fig

    fig = go.Figure(go.Scatter(
        x=pd.to_datetime(df[date_col]) if date_col else df.index,
        y=df[value_col],
        mode="lines+markers",
        line=dict(color="#10b981", width=2),
        marker=dict(size=4, color="#10b981"),
    ))

    fig.update_layout(
        title=dict(text=title, x=0.5, xanchor="center"),
        xaxis_title="Date",
        yaxis_title="Consumption (kWh)",
        template="plotly_white",
        height=height,
        hovermode="x unified",
    )

    return fig


def render_weekday_weekend_comparison(
    df: pd.DataFrame,
    title: str = "Weekday vs Weekend Comparison",
    height: int = 400,
) -> go.Figure:
    """
    Render weekday vs weekend consumption comparison.

    Parameters
    ----------
    df : pd.DataFrame
        Data with 'is_weekend' or 'day_type' column.

    Returns
    -------
    go.Figure
        Plotly figure.
    """
    if df.empty:
        fig = go.Figure()
        fig.add_annotation(
            text="No data available",
            xref="paper", yref="paper",
            x=0.5, y=0.5,
            showarrow=False,
        )
        return fig

    # Ensure day_type column
    if "is_weekend" in df.columns:
        df = df.copy()
        df["day_type"] = df["is_weekend"].map({0: "Weekday", 1: "Weekend"})
    elif "day_type" not in df.columns:
        df = df.copy()
        df["day_type"] = "Weekday"  # fallback

    # Group and average
    if "avg_kwh" in df.columns:
        grouped = df.groupby("day_type")["avg_kwh"].mean().reset_index()
    elif "consumption" in df.columns:
        grouped = df.groupby("day_type")["consumption"].mean().reset_index()
        grouped.columns = ["day_type", "avg_kwh"]
    else:
        grouped = df.groupby("day_type").size().reset_index(name="count")

    fig = go.Figure(go.Bar(
        x=grouped["day_type"],
        y=grouped.get("avg_kwh", grouped.get("count", 0)),
        marker_color=[
            SEVERITY_COLORS.get("low", "#84cc16"),
            SEVERITY_COLORS.get("medium", "#eab308"),
        ][:len(grouped)],
    ))

    fig.update_layout(
        title=dict(text=title, x=0.5, xanchor="center"),
        xaxis_title="Day Type",
        yaxis_title="Average Consumption (kWh)" if "avg_kwh" in grouped.columns else "Reading Count",
        template="plotly_white",
        height=height,
    )

    return fig


# ── Anomaly visualization ───────────────────────────────────────────────────

def render_anomaly_time_series(
    all_df: pd.DataFrame,
    anomaly_df: pd.DataFrame,
    title: str = "Energy Consumption with Anomalies Highlighted",
    height: int = 500,
) -> go.Figure:
    """
    Render time series with normal readings and highlighted anomalies.

    Parameters
    ----------
    all_df : pd.DataFrame
        All energy readings DataFrame with 'timestamp' and 'electricity_consumption'.
    anomaly_df : pd.DataFrame
        Anomaly readings DataFrame with 'timestamp' and 'electricity_consumption'.

    Returns
    -------
    go.Figure
        Plotly figure.
    """
    fig = go.Figure()

    if not all_df.empty:
        val_col = next((c for c in ["electricity_consumption", "consumption", "avg_consumption"] if c in all_df.columns), None)
        if val_col:
            normal = all_df.copy()
            # Sample for performance if too many points
            if len(normal) > 5000:
                normal = normal.sample(5000, random_state=42)

            fig.add_trace(go.Scattergl(
                x=normal["timestamp"],
                y=normal[val_col],
                mode="markers",
                name="Normal",
                marker=dict(
                    color="#3b82f6",
                    size=3,
                    opacity=0.3,
                ),
            ))

    if not anomaly_df.empty:
        anom_col = next((c for c in ["electricity_consumption", "consumption", "avg_consumption"] if c in anomaly_df.columns), None)
        if anom_col:
            fig.add_trace(go.Scattergl(
                x=anomaly_df["timestamp"],
                y=anomaly_df[anom_col],
                mode="markers",
                name="Anomaly",
                marker=dict(
                    color="#ef4444",
                    size=6,
                    symbol="x",
                ),
            ))

    fig.update_layout(
        title=dict(text=title, x=0.5, xanchor="center"),
        xaxis_title="Timestamp",
        yaxis_title="Consumption (kWh)",
        template="plotly_white",
        height=height,
        hovermode="closest",
    )

    return fig


# ── Recommendation visualization ────────────────────────────────────────────

def render_recommendation_priority_bar(
    recs: pd.DataFrame,
    title: str = "Recommendations by Priority",
    height: int = 350,
) -> go.Figure:
    """
    Render a bar chart showing recommendation counts by priority.

    Parameters
    ----------
    recs : pd.DataFrame
        Recommendations DataFrame with 'priority' column.

    Returns
    -------
    go.Figure
        Plotly figure.
    """
    if recs.empty or "priority" not in recs.columns:
        fig = go.Figure()
        fig.add_annotation(
            text="No recommendation data available",
            xref="paper", yref="paper",
            x=0.5, y=0.5,
            showarrow=False,
        )
        return fig

    # Count by priority
    priority_counts = recs["priority"].value_counts()
    # Ensure all priority levels are present
    for p in ["High", "Medium", "Low", "Critical"]:
        if p not in priority_counts:
            priority_counts[p] = 0

    fig = go.Figure(go.Bar(
        x=priority_counts.index,
        y=priority_counts.values,
        marker_color=[
            PRIORITY_COLORS.get("high", "#f87171"),
            PRIORITY_COLORS.get("medium", "#f6e05e"),
            PRIORITY_COLORS.get("low", "#84cc16"),
            PRIORITY_COLORS.get("critical", "#ef4444"),
        ][:len(priority_counts)],
    ))

    fig.update_layout(
        title=dict(text=title, x=0.5, xanchor="center"),
        xaxis_title="Priority",
        yaxis_title="Count",
        template="plotly_white",
        height=height,
    )

    return fig


# ── Table rendering ─────────────────────────────────────────────────────────

def render_data_table(
    df: pd.DataFrame,
    height: int = 300,
    max_rows: int = 20,
    show_index: bool = False,
    column_config: Optional[Dict[str, Any]] = None,
) -> pd.DataFrame:
    """
    Render a Streamlit data table with sensible defaults.

    Parameters
    ----------
    df : pd.DataFrame
        Data to display.
    height : int
        Table height in pixels.
    max_rows : int
        Maximum number of rows to show.
    show_index : bool
        Whether to show the index column.
    column_config : Optional[Dict[str, Any]]
        Optional column configuration dict.

    Returns
    -------
    pd.DataFrame
        The (possibly filtered) DataFrame.
    """
    if df.empty:
        st.info("No data to display")
        return df

    # Limit rows
    display_df = df.head(max_rows).copy()

    # Default column config if not provided
    if column_config is None:
        column_config = {}

    # Format numeric columns
    for col in display_df.columns:
        if display_df[col].dtype in ["float64", "float32", "int64", "int32"]:
            # Try to auto-detect unit format
            sample = display_df[col].dropna().abs().iloc[0] if not display_df[col].dropna().empty else 0
            if sample > 1000:
                column_config[col] = st.column_config.NumberColumn(
                    col,
                    format="$,.0f",
                )
            elif sample < 1 and sample > 0:
                column_config[col] = st.column_config.NumberColumn(
                    col,
                    format="0.00",
                )
            else:
                column_config[col] = st.column_config.NumberColumn(
                    col,
                    format="0.0",
                )

    return st.dataframe(
        display_df,
        height=height,
        hide_index=not show_index,
        column_config=column_config,
        use_container_width=True,
    )


def render_recommendation_table(
    recs: pd.DataFrame,
    max_rows: int = 15,
    key_suffix: str = "",
    key: Optional[str] = None,
) -> None:
    """
    Render a recommendation table with priority highlighting.

    Parameters
    ----------
    recs : pd.DataFrame
        Recommendations DataFrame.
    max_rows : int
        Maximum rows to display.
    key_suffix : str
        Streamlit widget key suffix.
    """
    if recs.empty:
        st.info("No recommendations available")
        return

    # Select display columns
    display_cols = ["building_id", "opportunity_type", "title", "priority",
                       "confidence", "generated_at"]

    available_cols = [c for c in display_cols if c in recs.columns]
    display_df = recs[available_cols].copy() if available_cols else recs.head(max_rows)

    # Format priority column for display
    if "priority" in display_df.columns:
        priority_colors = {
            "High": ":red[High]",
            "Medium": "#f6e05e",
            "Low": "#84cc16",
            "Critical": ":critical[Critical]",
        }
        display_df["priority_display"] = display_df["priority"].map(
            lambda p: priority_colors.get(p, p)
        )

    # Format confidence
    if "confidence" in display_df.columns:
        def _fmt_conf(x):
            if x is None or (isinstance(x, float) and pd.isna(x)):
                return "N/A"
            try:
                return f"{float(x):.0%}"
            except (ValueError, TypeError):
                return str(x)
        display_df["confidence_pct"] = display_df["confidence"].apply(_fmt_conf)

    # Format date
    if "generated_at" in display_df.columns:
        display_df["generated_at"] = pd.to_datetime(
            display_df["generated_at"], errors="coerce"
        ).dt.strftime("%Y-%m-%d").fillna("N/A")

    # Rename columns for display
    rename_map = {
        "building_id": "Building",
        "opportunity_type": "Type",
        "title": "Title",
        "priority": "Priority",
        "confidence": "Confidence",
        "generated_at": "Generated",
    }
    display_df = display_df.rename(columns=rename_map)

    # Truncate long titles
    if "Title" in display_df.columns:
        display_df["Title"] = display_df["Title"].apply(
            lambda x: (x[:80] + "...") if len(x) > 80 else x if x else "—"
        )

    # Display
    column_config = {
        "Priority": st.column_config.Column(
            "Priority",
            help="Priority level for investigation",
        ),
        "Confidence": st.column_config.Column(
            "Confidence",
            help="Evidence completeness (0-100%)",
        ),
    }

    st.dataframe(
        display_df.head(max_rows),
        hide_index=True,
        use_container_width=True,
    )


# ── Download button ─────────────────────────────────────────────────────────

def download_button(
    csv_data: str,
    file_name: str,
    label: str = "📥 Download CSV",
    key: str = "",
) -> None:
    """
    Render a CSV download button.

    Parameters
    ----------
    csv_data : str
        CSV content string.
    file_name : str
        File name for download.
    label : str
        Button label.
    key : str
        Streamlit widget key.
    """
    if csv_data and len(csv_data.strip()) > 0:
        st.download_button(
            label=label,
            data=csv_data,
            file_name=file_name,
            mime="text/csv",
            key=key,
        )
    else:
        st.caption("No data available for download")


# ── Unit formatting ─────────────────────────────────────────────────────────

def format_consumption(val: Any, suffix: str = "kWh") -> str:
    """Format a consumption value with unit."""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "N/A"
    return f"{float(val):,.2f} {suffix}"


def format_percentile(val: Any, suffix: str = "%") -> str:
    """Format a percentile/ratio value."""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "N/A"
    return f"{float(val):.1f} {suffix}"


def format_date_display(val: Any) -> str:
    """Format a date/datetime for display."""
    if val is None:
        return "N/A"
    if isinstance(val, str):
        try:
            val = pd.to_datetime(val)
        except Exception:
            return val
    return val.strftime("%B %d, %Y %H:%M")


# ── Building metadata display ───────────────────────────────────────────────

def display_building_info(
    building_id: str,
    meta: Optional[pd.DataFrame] = None,
) -> None:
    """
    Display building metadata information.

    Parameters
    ----------
    building_id : str
        Building identifier.
    meta : Optional[pd.DataFrame]
        Building metadata DataFrame. If None, loads from database.
    """
    if meta is None:
        meta = load_building_metadata()

    if meta.empty:
        st.caption("No building metadata available")
        return

    # Find building row
    building_row = meta[meta["building_id"] == building_id]
    if building_row.empty:
        st.caption(f"No metadata found for {building_id}")
        return

    row = building_row.iloc[0]

    # Display key fields in columns
    info_cols = st.columns(4)

    with info_cols[0]:
        st.metric("Building Type", row.get("building_type", "N/A") or "N/A")

    with info_cols[1]:
        st.metric("Primary Use", row.get("primaryspaceusage", "N/A") or "N/A")

    with info_cols[2]:
        sqft = row.get("sqft", None)
        st.metric("Area", f"{sqft:,.0f} sqft" if sqft and not pd.isna(sqft) else "N/A")

    with info_cols[3]:
        st.metric("Year Built", int(row.get("yearbuilt", 0)) if row.get("yearbuilt") and not pd.isna(row.get("yearbuilt")) else "N/A")

    # Additional details in expander
    with st.expander("📋 Additional Building Details"):
        details = {
            "Building ID": building_id,
            "Site ID": row.get("site_id", "N/A") or "N/A",
            "Primary Space Usage": row.get("primaryspaceusage", "N/A") or "N/A",
            "Sub Primary Usage": row.get("sub_primaryspaceusage", "N/A") or "N/A",
            "SQM": row.get("sqm", "N/A") if row.get("sqm") is not None and not pd.isna(row.get("sqm")) else "N/A",
            "Square Feet": row.get("sqft", "N/A") if row.get("sqft") is not None and not pd.isna(row.get("sqft")) else "N/A",
            "Year Built": int(row.get("yearbuilt", 0)) if row.get("yearbuilt") and not pd.isna(row.get("yearbuilt")) else "N/A",
            "Occupants": row.get("occupants", "N/A") if row.get("occupants") is not None and not pd.isna(row.get("occupants")) else "N/A",
            "Energy Star Score": row.get("energystarscore", "N/A") if row.get("energystarscore") is not None and not pd.isna(row.get("energystarscore")) else "N/A",
            "EUI": row.get("eui", "N/A") if row.get("eui") is not None and not pd.isna(row.get("eui")) else "N/A",
        }
        for label, value in details.items():
            st.caption(f"**{label}:** {value}")