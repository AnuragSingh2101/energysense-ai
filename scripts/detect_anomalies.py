#!/usr/bin/env python
"""
Phase 3: Detect Anomalies for EnergySense AI

This script runs the full anomaly detection pipeline:
1. Loads the processed energy data
2. Loads the trained model (trains if none exists)
3. Generates required features
4. Runs all available detection methods
5. Combines their outputs
6. Assigns severity (Low/Medium/High)
7. Generates human-readable explanations
8. Groups anomalous readings into events
9. Exports results to CSV and report files

Generates these outputs:
- data/processed/anomaly_predictions.csv
- data/processed/anomaly_events.csv
- reports/anomaly_detection/anomaly_summary_by_building.csv
- reports/anomaly_detection/anomaly_summary.md
- reports/anomaly_detection/ (visualizations)
"""

import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for server environments

from src.anomaly_detection import (
    run_inference_pipeline,
    detect_anomaly_events,
    load_model_artifacts,
)
from src.anomaly_features import validate_features
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import yaml
import json


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

ARTIFACT_DIR = "artifacts/anomaly_detection"
DB_PATH = "data/processed/energysense.db"
OUTPUTS_DIR = Path("data/processed")
REPORTS_DIR = Path("reports/anomaly_detection")


# ---------------------------------------------------------------------------
# Export helpers
# ---------------------------------------------------------------------------

def export_anomaly_predictions(results_df: pd.DataFrame, output_path: Path) -> None:
    """
    Export anomaly predictions to CSV.

    Columns include original data plus anomaly flags, scores, severity,
    and explanations.
    """
    # Select relevant columns for the predictions file
    export_cols = [
        "building_id", "timestamp", "consumption",
        "if_anomaly", "if_score",
        "stat_z_score", "stat_anomaly",
        "bl_z_score", "bl_anomaly",
        "anomaly", "severity", "explanation",
        "method_agreement",
    ]

    # Only export columns that exist
    available_cols = [c for c in export_cols if c in results_df.columns]
    export_df = results_df[available_cols].copy()

    # Ensure proper types
    if "anomaly" in export_df.columns:
        export_df["anomaly"] = export_df["anomaly"].astype(int)
    if "if_anomaly" in export_df.columns:
        export_df["if_anomaly"] = export_df["if_anomaly"].astype(int)
    if "stat_anomaly" in export_df.columns:
        export_df["stat_anomaly"] = export_df["stat_anomaly"].astype(int)
    if "bl_anomaly" in export_df.columns:
        export_df["bl_anomaly"] = export_df["bl_anomaly"].astype(int)
    if "severity" in export_df.columns:
        export_df["severity"] = export_df["severity"].astype(str)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    export_df.to_csv(output_path, index=False)
    logger.info(f"Exported anomaly predictions to {output_path} "
                f"({len(export_df):,} rows)")


def export_anomaly_events(events_df: pd.DataFrame, output_path: Path) -> None:
    """
    Export anomaly events to CSV.

    Each row is a grouped event (consecutive anomalous readings).
    """
    if events_df.empty:
        # Write empty CSV with headers
        events_df = pd.DataFrame(columns=[
            "event_id", "building_id", "start_timestamp", "end_timestamp",
            "duration_hours", "max_severity", "observation_count",
            "methods_involved"
        ])
        events_df.to_csv(output_path, index=False)
        logger.info(f"Exported empty anomaly events to {output_path}")
        return

    # Ensure proper types and column order
    events_df = events_df[[
        "event_id", "building_id", "start_timestamp", "end_timestamp",
        "duration_hours", "max_severity", "observation_count",
        "methods_involved"
    ]]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    events_df.to_csv(output_path, index=False)
    logger.info(f"Exported anomaly events to {output_path} "
                f"({len(events_df)} events)")


def export_building_summary(results_df: pd.DataFrame, output_path: Path) -> None:
    """
    Export per-building anomaly summary to CSV.
    """
    # Filter to anomalies only
    anomalies = results_df[results_df["anomaly"] == 1].copy()
    if anomalies.empty:
        # Write empty CSV
        empty_df = pd.DataFrame(columns=[
            "building_id", "total_readings", "anomaly_count",
            "anomaly_rate_pct", "max_severity", "if_anomalies",
            "stat_anomalies", "bl_anomalies"
        ])
        empty_df.to_csv(output_path, index=False)
        logger.info(f"Exported building summary to {output_path} (no anomalies)")
        return

    # Aggregate by building
    by_building = anomalies.groupby("building_id").agg(
        total_readings=("consumption", "count"),
        anomaly_count=("anomaly", "sum"),
        if_anomalies=("if_anomaly", "sum"),
        stat_anomalies=("stat_anomaly", "sum"),
        bl_anomalies=("bl_anomaly", "sum"),
        max_severity=("severity", lambda x: x.mode().iloc[0] if len(x.mode()) > 0 else "Low"),
    ).reset_index()

    # Calculate anomaly rate
    # Need total readings per building from the full results
    full_by_building = results_df.groupby("building_id").agg(
        total_readings=("consumption", "count"),
    ).reset_index()
    by_building = by_building.merge(full_by_building, on="building_id")
    by_building["anomaly_rate_pct"] = (
        by_building["anomaly_count"] / by_building["total_readings"] * 100
    ).round(2)

    # Ensure proper types
    by_building["anomaly_count"] = by_building["anomaly_count"].astype(int)
    by_building["if_anomalies"] = by_building["if_anomalies"].astype(int)
    by_building["stat_anomalies"] = by_building["stat_anomalies"].astype(int)
    by_building["bl_anomalies"] = by_building["bl_anomalies"].astype(int)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    by_building.to_csv(output_path, index=False)
    logger.info(f"Exported building summary to {output_path}")


def export_summary_md(results_df: pd.DataFrame, events_df: pd.DataFrame, output_path: Path) -> None:
    """
    Export a human-readable markdown summary of anomaly detection results.
    """
    total_records = len(results_df)
    total_anomalies = int(results_df["anomaly"].sum())
    anomaly_rate = (total_anomalies / total_records * 100) if total_records > 0 else 0.0

    # Severity distribution
    sev_counts = results_df["severity"].value_counts(dropna=False)
    sev_dist = dict(sev_counts)
    sev_dist["No anomaly"] = total_records - total_anomalies

    # Anomalies by building
    by_building = []
    if total_anomalies > 0:
        bldg_anomalies = results_df[results_df["anomaly"] == 1].groupby("building_id").agg(
            anomaly_count=("anomaly", "count"),
            max_severity=("severity", "max"),
            readings=("consumption", "count"),
        ).reset_index()
        by_building = bldg_anomalies.to_dict("records")

    # Top anomalous buildings (by count)
    top_buildings = sorted(by_building, key=lambda x: x["anomaly_count"], reverse=True)[:5]

    # Event summary
    n_events = len(events_df) if not events_df.empty else 0

    # Methods involvement
    if total_anomalies > 0:
        avg_methods = float(results_df[results_df["anomaly"] == 1]["method_agreement"].mean())
    else:
        avg_methods = 0.0

    md_lines = [
        "# EnergySense AI - Anomaly Detection Summary (Phase 3)",
        f"*Generated: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}*",
        "",
        "## Executive Summary",
        "",
        f"- **Total readings analyzed**: {total_records:,}",
        f"- **Flagged anomalies**: {total_anomalies:,}",
        f"- **Anomaly rate**: {anomaly_rate:.2f}%",
        f"- **Grouped anomaly events**: {n_events}",
        f"- **Average detection method agreement**: {avg_methods:.1f} methods per anomaly",
        "",
        "## Severity Distribution",
        "",
    ]

    # Add severity donut chart data data
    sev_labels = []
    sev_values = []
    for sev in ["Low", "Medium", "High", "No anomaly"]:
        val = sev_dist.get(sev, 0)
        sev_labels.append(sev)
        sev_values.append(val)

    md_lines.append("| Severity | Count | Percentage |")
    md_lines.append("|----------|-------|------------|")
    total = sum(sev_values)
    for label, value in zip(sev_labels, sev_values):
        pct = (value / total * 100) if total > 0 else 0.0
        md_lines.append(f"| {label} | {value:,} | {pct:.1f}% |")

    md_lines.extend([
        "",
        "## Anomaly Counts by Building",
        "",
        "| Building | Anomalies | Anomaly Rate | Max Severity | Readings |",
        "|----------|-----------|--------------|--------------|----------|",
    ])

    for b in top_buildings:
        bldg_id = b["building_id"]
        anomaly_count = b["anomaly_count"]
        readings = b["readings"]
        rate = (anomaly_count / readings * 100) if readings > 0 else 0.0
        max_sev = b.get("max_severity", "Low")
        md_lines.append(
            f"| {bldg_id} | {anomaly_count:,} | {rate:.1f}% | {max_sev} | {readings:,} |"
        )

    md_lines.extend([
        "",
        "## Anomaly Events",
        "",
        f"- **Total grouped events**: {n_events}",
        "",
        "### Event Details",
        "",
    ])

    if not events_df.empty:
        for _, event in events_df.iterrows():
            md_lines.append(
                f"- **{event['building_id']}**: Event {event['event_id']}, "
                f"duration {event['duration_hours']}h, "
                f"start {event['start_timestamp'][:10]}, "
                f"end {event['end_timestamp'][:10]}, "
                f"max severity {event['max_severity']}, "
                f"{event['observation_count']} observations, "
                f"avg method agreement {event['methods_involved']:.1f}"
            )
    else:
        md_lines.append("- No anomaly events detected (no consecutive anomalous readings "
                        f"meeting the minimum duration threshold).")

    md_lines.extend([
        "",
        "## Detection Method Details",
        "",
        "- **Isolation Forest**: Unsupervised forest-based detection; "
        "flags observations with low decision function values. "
        "Contamination set to {:.0%} by default.".format(0.01),
        "",
        "- **Rolling Statistical**: Flag observations where |Z-score| > {:.1f} "
        "relative to a rolling mean/std window of {:.0f} hours.".format(
            3.0, 24),
        "",
        "- **Building Baseline**: Flag observations where consumption deviates "
        "from the building's own hour-of-day historical baseline by |Z| > {:.1f}.".format(
            2.5),
        "",
        "## Limitations",
        "",
        "- Detected anomalies are statistical unusualness, not confirmed equipment faults "
        "- No ground-truth anomaly labels exist in BDG2 for precision/recall calculation "
        "- Event grouping requires minimum 3 consecutive anomalous hours "
        "- Baseline computed per-building; may not capture cross-building patterns",
        "",
        "*All results derived from actual BDG2 dataset processing. "
        "For research purposes, validate with domain expert review.*",
    ])

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        f.write("\n".join(md_lines))
    logger.info(f"Exported markdown summary to {output_path}")


def generate_visualizations(
    results_df: pd.DataFrame,
    events_df: pd.DataFrame,
    output_dir: Path,
) -> List[Path]:
    """
    Generate Plotly visualizations for the anomaly detection results.

    Creates 8 charts:
    1. Time series with anomalies highlighted (per building or sample)
    2. Anomaly counts by building
    3. Anomaly severity distribution
    4. Anomaly frequency by hour of day
    5. Anomaly frequency by day of week
    6. Building-level anomaly heatmap
    7. Rolling baseline vs actual consumption (sample building)
    8. Anomaly event duration distribution

    Returns list of saved plot file paths.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    saved_paths = []

    total_anomalies = int(results_df["anomaly"].sum())
    normal_count = len(results_df) - total_anomalies

    # --- Chart 1: Time series with anomalies highlighted (sample building) ---
    # Pick the building with the most anomalies for the sample chart
    if total_anomalies > 0:
        sample_bldg = results_df[results_df["anomaly"] == 1]["building_id"].mode().iloc[0]
        sample_df = results_df[results_df["building_id"] == sample_bldg].copy()
    else:
        sample_df = results_df.head(1000)  # just show first 1000 rows

    fig1 = go.Figure()
    # Normal observations
    fig1.add_trace(
        go.Scatter(
            x=sample_df["timestamp"],
            y=sample_df["consumption"],
            mode="markers",
            marker=dict(
                color="lightgrey",
                size=4,
                opacity=0.6,
                showlegend=False,
            ),
            name="Normal",
            hovertemplate="%{x|%H:%m/%Y}<br>Consumption: %{y:.2f} kWh<extra></extra>",
        )
    )
    # Anomalous observations
    anomalies = sample_df[sample_df["anomaly"] == 1]
    if not anomalies.empty:
        fig1.add_trace(
            go.Scatter(
                x=anomalies["timestamp"],
                y=anomalies["consumption"],
                mode="markers",
                marker=dict(
                    color="red",
                    size=6,
                    symbol="triangle-up",
                    line=dict(width=1, color="darkred"),
                ),
                name="Anomaly",
                hovertemplate="%{x|%H:%m/%Y}<br>Consumption: %{y:.2f} kWh (ANOMALY)<extra></extra>",
            )
        )

    fig1.update_layout(
        title=f"Electricity Consumption with Anomalies Highlighted<br>"
              f"Building: {sample_bldg if total_anomalies > 0 else 'Sample'} "
              f"({len(sample_df):,} observations, {len(anomalies):,} anomalies)",
        xaxis_title="Timestamp",
        yaxis_title="Consumption (kWh)",
        hovermode="x unified",
        template="plotly_white",
        height=500,
        showlegend=True,
    )

    fig1_path = output_dir / "chart_01_time_series_anomalies.html"
    fig1.write_html(fig1_path)
    saved_paths.append(fig1_path)
    logger.info(f"Saved chart 1: {fig1_path}")

    # --- Chart 2: Anomaly counts by building ---
    bldg_counts = results_df.groupby("building_id")["anomaly"].sum().sort_values(ascending=False)
    fig2 = go.Bar(
        x=bldg_counts.index,
        y=bldg_counts.values,
        marker_color="red",
    )
    fig2.update_layout(
        title="Anomaly Counts by Building",
        xaxis_title="Building ID",
        yaxis_title="Number of Anomalies",
        template="plotly_white",
        height=500,
    )
    fig2_path = output_dir / "chart_02_anomalies_by_building.html"
    fig2.write_html(fig2_path)
    saved_paths.append(fig2_path)
    logger.info(f"Saved chart 2: {fig2_path}")

    # --- Chart 3: Anomaly severity distribution ---
    if total_anomalies > 0:
        sev_counts = results_df[results_df["anomaly"] == 1]["severity"].value_counts()
    else:
        sev_counts = pd.Series(dtype=float)

    fig3 = go.Pie(
        labels=sev_counts.index if not sev_counts.empty else ["No anomalies"],
        values=sev_counts.values if not sev_counts.empty else [1],
        title="Anomaly Severity Distribution",
        hole=0.4,
    )
    fig3.update_layout(
        template="plotly_white",
        height=500,
    )
    fig3_path = output_dir / "chart_03_severity_distribution.html"
    fig3.write_html(fig3_path)
    saved_paths.append(fig3_path)
    logger.info(f"Saved chart 3: {fig3_path}")

    # --- Chart 4: Anomaly frequency by hour of day ---
    if total_anomalies > 0:
        hourly = results_df.copy()
        hourly["hour"] = pd.to_datetime(hourly["timestamp"]).dt.hour
        hourly_freq = hourly.groupby("hour")["anomaly"].sum()
    else:
        hourly_freq = pd.Series(dtype=float, index=range(24))

    fig4 = go.Figure()
    fig4.add_trace(
        go.Bar(
            x=list(hourly_freq.index),
            y=list(hourly_freq.values),
            marker_color="red",
        )
    )
    fig4.update_layout(
        title="Anomaly Frequency by Hour of Day",
        xaxis_title="Hour (0 = Midnight, 23 = 11 PM)",
        yaxis_title="Number of Anomalies",
        template="plotly_white",
        height=500,
    )
    fig4_path = output_dir / "chart_04_anomalies_by_hour.html"
    fig4.write_html(fig4_path)
    saved_paths.append(fig4_path)
    logger.info(f"Saved chart 4: {fig4_path}")

    # --- Chart 5: Anomaly frequency by day of week ---
    if total_anomalies > 0:
        dow_freq = results_df.copy()
        dow_freq["day_of_week"] = pd.to_datetime(dow_freq["timestamp"]).dt.dayofweek
        # Map: 0=Mon, 1=Tue, ..., 6=Sun
        dow_names = {0: "Monday", 1: "Tuesday", 2: "Wednesday", 3: "Thursday",
                     4: "Friday", 5: "Saturday", 6: "Sunday"}
        dow_freq["dow_name"] = dow_freq["day_of_week"].map(dow_names)
        dow_freq = dow_freq.groupby("dow_name")["anomaly"].sum()
        # Ensure all days present
        dow_freq = dow_freq.reindex(["Monday", "Tuesday", "Wednesday", "Thursday",
                                      "Friday", "Saturday", "Sunday"], fill_value=0)
    else:
        dow_freq = pd.Series(dtype=float, index=["Monday", "Tuesday", "Wednesday",
                                                 "Thursday", "Friday", "Saturday", "Sunday"])

    fig5 = go.Bar(
        x=list(dow_freq.index),
        y=list(dow_freq.values),
        marker_color="red",
    )
    fig5.update_layout(
        title="Anomaly Frequency by Day of Week",
        xaxis_title="Day of Week",
        yaxis_title="Number of Anomalies",
        template="plotly_white",
        height=500,
    )
    fig5_path = output_dir / "chart_05_anomalies_by_dow.html"
    fig5.write_html(fig5_path)
    saved_paths.append(fig5_path)
    logger.info(f"Saved chart 5: {fig5_path}")

    # --- Chart 6: Building-level anomaly heatmap ---
    # Create a binary matrix: buildings x hours showing anomaly presence
    if total_anomalies > 0:
        heatmap_df = results_df.copy()
        heatmap_df["hour"] = pd.to_datetime(heatmap_df["timestamp"]).dt.hour
        heatmap_df["dow"] = pd.to_datetime(heatmap_df["timestamp"]).dt.dayofweek
        # Binary: 1 if anomaly, 0 otherwise
        heatmap_df["is_anomaly"] = (heatmap_df["anomaly"] == 1).astype(int)
        # Aggregate: for each building-hour, proportion of readings that are anomalous
        heatmap_data = heatmap_df.groupby(["building_id", "hour", "dow"])["is_anomaly"].mean().reset_index()
    else:
        heatmap_data = pd.DataFrame(columns=["building_id", "hour", "dow", "is_anomaly"])

    if not heatmap_data.empty and len(heatmap_data) > 0:
        # Pivot for heatmap
        pivot = heatmap_data.pivot_table(
            values="is_anomaly", index="building_id", columns=["hour", "dow"], aggfunc="max"
        )
        # Sort columns: hour 0-23, then dow 0-6
        hour_cols = list(range(24))
        dow_map = {0: "Mon", 1: "Tue", 2: "Wed", 3: "Thu", 4: "Fri", 5: "Sat", 6: "Sun"}
        dow_cols = [dow_map[d] for d in range(7)]
        # We'll create a simplified heatmap - just anomalies per building
        # Show total anomalies per building as a bar, or do a simple heatmap
        # For simplicity, show anomalies per building as bars (already chart 2)
        # Let's show a simple heatmap: hours x buildings
        # Since we have limited data, show top buildings' hourly anomaly pattern

        # Simple approach: show top 3 buildings' anomaly hour distribution
        top_bldgs = heatmap_data["building_id"].unique()[:3]
        fig6 = go.Figure()
        for bldg in top_bldgs:
            bldg_data = heatmap_data[heatmap_data["building_id"] == bldg]
            # Count anomalies per hour
            hour_anomalies = bldg_data.groupby("hour")["is_anomaly"].sum()
            fig6.add_trace(
                go.Scatter(
                    x=list(hour_anomalies.index),
                    y=list(hour_anomalies.values),
                    mode="lines+markers",
                    name=bldg,
                )
            )

        fig6.update_layout(
            title="Anomaly Pattern by Hour (Top 3 Buildings)",
            xaxis_title="Hour of Day",
            yaxis_title="Number of Anomalies",
            template="plotly_white",
            height=500,
        )
    else:
        fig6 = go.Figure(
            go.Text(text="No anomaly data for heatmap", position="middle")
        )
        fig6.update_layout(
            title="Anomaly Heatmap",
            template="plotly_white",
            height=500,
        )

    fig6_path = output_dir / "chart_06_anomaly_heatmap.html"
    fig6.write_html(fig6_path)
    saved_paths.append(fig6_path)
    logger.info(f"Saved chart 6: {fig6_path}")

    # --- Chart 7: Rolling baseline vs actual consumption (sample building) ---
    if total_anomalies > 0:
        sample_bldg = results_df[results_df["anomaly"] == 1]["building_id"].mode().iloc[0]
        sample_df = results_df[results_df["building_id"] == sample_bldg].copy()
        # Sort by timestamp
        sample_df = sample_df.sort_values("timestamp")
    else:
        sample_df = results_df.head(24 * 7).copy()  # first week

    # Compute rolling mean for the sample
    sample_df = sample_df.sort_values("timestamp")
    sample_df["rolling_mean_24h"] = sample_df.groupby("building_id")["consumption"] \
        .transform(lambda x: x.rolling(window=24, min_periods=12).mean())

    fig7 = go.Figure()
    # Normal consumption
    fig7.add_trace(
        go.Scatter(
            x=sample_df["timestamp"],
            y=sample_df["consumption"],
            mode="lines",
            marker=dict(color="lightgrey", size=3),
            name="Consumption",
            line=dict(opacity=0.5),
            hovertemplate="%{x|%H:%m/%Y}<br>Consumption: %{y:.2f} kWh<extra></extra>",
        )
    )
    # Rolling baseline
    fig7.add_trace(
        go.Scatter(
            x=sample_df["timestamp"],
            y=sample_df["rolling_mean_24h"],
            mode="lines",
            marker=dict(color="red", size=3),
            name="24h Rolling Mean",
            line=dict(color="red"),
            hovertemplate="%{x|%H:%m/%Y}<br>Rolling Mean: %{y:.2f} kWh<extra></extra>",
        )
    )
    # Anomalies on same chart
    anomalies = sample_df[sample_df["anomaly"] == 1]
    if not anomalies.empty:
        fig7.add_trace(
            go.Scatter(
                x=anomalies["timestamp"],
                y=anomalies["consumption"],
                mode="markers",
                marker=dict(color="red", size=6, symbol="circle"),
                name="Anomaly",
                line=dict(width=2),
                hovertemplate="%{x|%H:%m/%Y}<br>Consumption: %{y:.2f} kWh (ANOMALY)<extra></extra>",
            )
        )

    fig7.update_layout(
        title=f"Rolling Baseline vs Actual consumption<br>"
              f"Building: {sample_bldg if total_anomalies > 0 else 'Sample'}",
        xaxis_title="Timestamp",
        yaxis_title="Consumption (kWh)",
        template="plotly_white",
        height=600,
        hovermode="x unified",
    )

    fig7_path = output_dir / "chart_07_rolling_baseline.html"
    fig7.write_html(fig7_path)
    saved_paths.append(fig7_path)
    logger.info(f"Saved chart 7: {fig7_path}")

    # --- Chart 8: Anomaly event duration distribution ---
    if not events_df.empty and "duration_hours" in events_df.columns:
        durations = events_df["duration_hours"]
        fig8 = go.Figure()
        fig8.add_trace(
            go.Histogram(
                x=durations,
                marker_color="red",
                nbinsx=6,
            )
        )
        fig8.update_layout(
            title="Anomaly Event Duration Distribution",
            xaxis_title="Duration (hours)",
            yaxis_title="Number of Events",
            template="plotly_white",
            height=500,
        )
    else:
        fig8 = go.Figure(
            go.Text(text="No anomaly events to display", position="middle")
        )
        fig8.update_layout(
            title="Anomaly Event Duration Distribution",
            template="plotly_white",
            height=500,
        )

    fig8_path = output_dir / "chart_08_event_duration.html"
    fig8.write_html(fig8_path)
    saved_paths.append(fig8_path)
    logger.info(f"Saved chart 8: {fig8_path}")

    return saved_paths


# ---------------------------------------------------------------------------
# Main pipeline function
# ---------------------------------------------------------------------------

def run_detector(
    db_path: str = DB_PATH,
    artifact_dir: str = ARTIFACT_DIR,
    if_contamination: float = 0.01,
    stat_z_threshold: float = 3.0,
    bl_z_threshold: float = 2.5,
    export_all: bool = True,
) -> Dict[str, Any]:
    """
    Run the complete anomaly detection pipeline and export all outputs.

    Args:
        db_path: Path to SQLite database
        artifact_dir: Path to model artifacts
        if_contamination: IF contamination parameter
        stat_z_threshold: Z-threshold for statistical detector
        bl_z_threshold: Z-threshold for baseline detector
        export_all: Whether to export CSVs, markdown, and visualizations

    Returns:
        Dict with export paths and summary statistics
    """
    print("=" * 60)
    print("ENERGYSENSE AI - Run Anomaly Detection (Phase 3)")
    print("=" * 60)
    print()

    # Step 1: Ensure model artifacts exist; train if needed
    try:
        artifacts = load_model_artifacts(artifact_dir)
        model = artifacts["model"]
        print(f"✅ Loaded existing model from {artifact_dir}")
    except FileNotFoundError:
        print("📥 No saved model found; training new model...")
        from scripts.train_anomaly_detector import train_all_models as train
        artifacts = train(
            db_path=db_path,
            if_contamination=if_contamination,
            output_dir=artifact_dir,
        )
        model = artifacts["model"]
        print(f"✅ Trained and saved new model")

    # Step 2: Run inference pipeline
    print(f"🔍 Running inference on {db_path}...")
    results_df = run_inference_pipeline(
        db_path=db_path,
        artifact_dir=artifact_dir,
        if_contamination=if_contamination,
        stat_z_threshold=stat_z_threshold,
        bl_z_threshold=bl_z_threshold,
    )
    print(f"   Detected {int(results_df['anomaly'].sum())} anomalies "
          f"across {results_df['building_id'].nunique()} buildings")

    # Step 3: Detect events
    print("⏳ Grouping anomalous readings into events...")
    events_df = detect_anomaly_events(results_df,
                                      min_duration_hours=3,
                                      max_gap_hours=1)
    print(f"   Found {len(events_df)} anomaly events")

    # Step 4: Export results if requested
    if export_all:
        # Ensure output directories exist
        OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)

        # Export anomaly predictions
        predictions_path = OUTPUTS_DIR / "anomaly_predictions.csv"
        export_anomaly_predictions(results_df, predictions_path)
        print(f"📄 Exported anomaly predictions: {predictions_path}")

        # Export anomaly events
        events_path = OUTPUTS_DIR / "anomaly_events.csv"
        export_anomaly_events(events_df, events_path)
        print(f"📄 Exported anomaly events: {events_path}")

        # Export building summary
        building_summary_path = OUTPUTS_DIR / "anomaly_summary_by_building.csv"
        export_building_summary(results_df, building_summary_path)
        print(f"📄 Exported building summary: {building_summary_path}")

        # Export markdown summary
        summary_md_path = REPORTS_DIR / "anomaly_summary.md"
        export_summary_md(results_df, events_df, summary_md_path)
        print(f"📄 Exported markdown summary: {summary_md_path}")

        # Generate and export visualizations
        print("📊 Generating visualizations...")
        visualization_paths = generate_visualizations(
            results_df, events_df, REPORTS_DIR)
        print(f"   Generated {len(visualization_paths)} charts")
        for vp in visualization_paths:
            print(f"     - {vp.name}")

    # Step 5: Print summary
    total_anomalies = int(results_df["anomaly"].sum())
    normal_count = len(results_df) - total_anomalies
    sev_dist = results_df["severity"].value_counts().to_dict()
    sev_dist_str = ", ".join([f"{k}: {v}" for k, v in sev_dist.items()])

    print()
    print("=" * 60)
    print("PIPELINE COMPLETE")
    print("=" * 60)
    print(f"Total readings:       {len(results_df):,}")
    print(f"Anomalies detected:   {total_anomalies:,}")
    print(f"Normal readings:      {normal_count:,}")
    print(f"Severity distribution: {sev_dist_str}")
    print(f"Anomaly events:       {len(events_df)}")
    print()
    print(f"Output files:")
    print(f"  - {predictions_path}")
    print(f"  - {events_path}")
    print(f"  - {building_summary_path}")
    print(f"  - {summary_md_path}")
    for vp in visualization_paths:
        print(f"  - {vp}")
    print()
    print("Next: Review results, adjust contamination/thresholds if needed.")

    # Return summary
    return {
        "total_readings": len(results_df),
        "anomalies_detected": total_anomalies,
        "normal_readings": normal_count,
        "severity_distribution": sev_dist,
        "anomaly_events": len(events_df),
        "predictions_path": str(predictions_path) if export_all else None,
        "summary_md_path": str(summary_md_path),
        "visualization_paths": [str(p) for p in visualization_paths],
    }


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    sys.exit(run_detector())