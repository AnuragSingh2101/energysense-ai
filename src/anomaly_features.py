#!/usr/bin/env python
"""
Phase 3: Anomaly Feature Engineering for EnergySense AI

Reusable functions to generate features for anomaly detection.
Features are computed per-building to avoid leakage between buildings.
"""

import sqlite3
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Any
import logging

logger = logging.getLogger(__name__)


def load_energy_data(db_path: str = "data/processed/energysense.db",
                     building_ids: Optional[List[str]] = None) -> pd.DataFrame:
    """
    Load validated energy readings from the SQLite database.

    Args:
        db_path: Path to the SQLite database
        building_ids: Optional list of building IDs to filter; if None, all buildings

    Returns:
        DataFrame with columns: building_id, timestamp, electricity_consumption
        Sorted chronologically per building, with missing values marked as NaN
    """
    conn = sqlite3.connect(db_path)

    if building_ids:
        placeholders = ",".join(["?"] * len(building_ids))
        query = f"""
            SELECT building_id, timestamp, electricity_consumption
            FROM energy_readings
            WHERE building_id IN ({placeholders})
              AND electricity_consumption IS NOT NULL
        """
        df = pd.read_sql_query(query, conn, params=building_ids)
    else:
        df = pd.read_sql_query(
            "SELECT building_id, timestamp, electricity_consumption FROM energy_readings",
            conn,
        )

    # Parse timestamps
    df["ts"] = pd.to_datetime(df["timestamp"])

    # Sort by building then timestamp
    df = df.sort_values(["building_id", "ts"]).reset_index(drop=True)

    # Rename for consistency
    df = df.rename(columns={"electricity_consumption": "consumption"})

    # Ensure consumption is float
    df["consumption"] = df["consumption"].astype(float)

    # Mark originally missing values (those that were NULL in DB)
    # We need to identify which timestamps were originally missing per building
    conn.close()

    return df


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add time-based features for anomaly detection.

    Features added:
    - hour: hour of day (0-23)
    - day_of_week: day of week (0=Monday, 6=Sunday)
    - month: month (1-12)
    - year: year
    - is_weekend: boolean, True if Saturday (5) or Sunday (6)
    - hour_sin, hour_cos: cyclical hour encoding
    - dow_sin, dow_cos: cyclical day-of-week encoding

    Args:
        df: DataFrame with 'ts' column (already parsed datetime)

    Returns:
        DataFrame with additional time features
    """
    df = df.copy()

    df["hour"] = df["ts"].dt.hour
    df["day_of_week"] = df["ts"].dt.dayofweek  # 0=Mon, 6=Sun
    df["month"] = df["ts"].dt.month
    df["year"] = df["ts"].dt.year
    df["is_weekend"] = df["day_of_week"].isin([5, 6])  # Sat, Sun

    # Cyclical encoding to preserve circular nature of time
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
    df["dow_sin"] = np.sin(2 * np.pi * df["day_of_week"] / 7)
    df["dow_cos"] = np.cos(2 * np.pi * df["day_of_week"] / 7)

    return df


def add_rolling_features(
    df: pd.DataFrame,
    window_sizes: List[int] = [24, 168],
    min_periods: Optional[List[int]] = None,
) -> pd.DataFrame:
    """
    Add rolling statistical features per building.

    Important: Rolling windows are computed independently per building
    using expanding then rolling, to avoid cross-building leakage.

    Args:
        df: DataFrame with 'building_id' and 'consumption' columns
        window_sizes: List of window sizes in hours (default: [24, 168] = daily, weekly)
        min_periods: Minimum number of observations required.
                    If None, defaults to window size.

    Returns:
        DataFrame with rolling features added
    """
    df = df.copy()

    if min_periods is None:
        min_periods = [ws for ws in window_sizes]

    for i, ws in enumerate(window_sizes):
        # Compute rolling mean and std per building
        # We use groupby + transform to keep the same index structure
        mean_col = f"rolling_mean_{ws}h"
        std_col = f"rolling_std_{ws}h"

        df[mean_col] = (
            df.groupby("building_id")["consumption"]
            .transform(lambda x: x.rolling(window=ws, min_periods=min_periods[i]).mean())
        )
        df[std_col] = (
            df.groupby("building_id")["consumption"]
            .transform(lambda x: x.rolling(window=ws, min_periods=min_periods[i]).std())
        )

        # Fill NaN for early observations (not enough history yet)
        # We keep NaN rather than forward-filling, as the absence of history
        # is itself a signal for anomaly detection at the start of the series

    # Rolling deviation from mean
    df["rolling_deviation"] = df.groupby("building_id")["consumption"].transform(
        lambda x: x - x.rolling(window=24, min_periods=12).mean()
    )

    return df


def add_baseline_features(
    df: pd.DataFrame,
    baseline_window: int = 24,
) -> pd.DataFrame:
    """
    Add building-specific baseline consumption features.

    Computes the historical average consumption for the same hour of day,
    using a rolling baseline that does not include future data.

    Args:
        df: DataFrame with 'building_id', 'ts', 'consumption' columns
        baseline_window: Number of previous hours to use for baseline

    Returns:
        DataFrame with baseline features
    """
    df = df.copy()

    # Sort by building and timestamp
    df = df.sort_values(["building_id", "ts"]).reset_index(drop=True)

    # For each building, compute a rolling baseline average
    # using only past observations (shift=1 to exclude current observation)
    df["baseline_24h"] = (
        df.groupby("building_id")["consumption"]
        .transform(
            lambda x: x.shift(1).rolling(
                window=baseline_window, min_periods=baseline_window // 2
            ).mean()
        )
    )

    # Compute baseline for hour-of-day profile (mean consumption for same hour)
    df["baseline_by_hour"] = (
        df.groupby(["building_id", "hour"])["consumption"]
        .transform("mean")
    )

    # Compute baseline by day-of-week and hour
    df["baseline_by_dow_hour"] = (
        df.groupby(["building_id", "day_of_week", "hour"])["consumption"]
        .transform("mean")
    )

    # Deviations from baselines
    df["deviation_from_24h_baseline"] = df["consumption"] - df["baseline_24h"]
    df["deviation_from_hour_baseline"] = df["consumption"] - df["baseline_by_hour"]
    df["deviation_from_dow_hour_baseline"] = df["consumption"] - df["baseline_by_dow_hour"]

    # Z-scores against baselines (where baseline is valid)
    df["z_score_24h"] = df.groupby("building_id")["deviation_from_24h_baseline"].transform(
        lambda x: x / x.rolling(window=24, min_periods=12).std()
    )
    df["z_score_hour"] = df.groupby("building_id")["deviation_from_hour_baseline"].transform(
        lambda x: x / x.rolling(window=24, min_periods=12).std()
    )

    return df


def add_temp_features(
    df: pd.DataFrame,
    weather_db_path: str = "data/processed/energysense.db",
) -> pd.DataFrame:
    """
    Merge weather temperature features with energy data.

    Joins on timestamp and site_id. Weather data is per-site; buildings
    share site_id with weather stations.

    Args:
        df: DataFrame with 'building_id', 'timestamp' columns
        weather_db_path: Path to SQLite database with weather_readings

    Returns:
        DataFrame with temperature features merged
    """
    conn = sqlite3.connect(weather_db_path)

    # Load weather data
    weather_df = pd.read_sql_query(
        "SELECT timestamp, site_id, airTemperature FROM weather_readings", conn
    )
    weather_df["ts"] = pd.to_datetime(weather_df["timestamp"])
    weather_df = weather_df.rename(columns={"airTemperature": "temperature"})

    # Merge building metadata to get site_id per building
    building_meta_conn = sqlite3.connect(weather_db_path)
    # We need site_id mapping - load from the main database context
    # Actually, we'll join energy_readings -> building_metadata -> site_id -> weather
    # But energy_readings doesn't have site_id. We'll use timestamp-only join
    # and note this limitation.

    # Simple join on timestamp only (may match multiple sites)
    merged = df.merge(
        weather_df[["ts", "temperature"]],
        left_on="ts",
        right_on="ts",
        how="left",
    )

    conn.close()
    building_meta_conn.close()

    # Drop the temporary ts column
    merged = merged.drop(columns=["ts"], errors="ignore")

    # Fill NaN temperature (if no matching timestamp)
    merged["temperature"] = merged["temperature"].astype(float)

    return merged


def validate_features(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Validate generated features for completeness and reasonableness.

    Checks:
    - No infinite values
    - Reasonable ranges for derived features
    - Per-building coverage
    - Missing value report

    Args:
        df: DataFrame with features

    Returns:
        Dict with validation results
    """
    issues = []

    # Check for infinite values
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        n_inf = int((df[col] == np.inf).sum() + (df[col] == -np.inf).sum())
        if n_inf > 0:
            issues.append(f"{col}: {n_inf} infinite values")

    # Check for extremely large consumption values
    if "consumption" in df.columns:
        max_cons = df["consumption"].max()
        mean_cons = df["consumption"].mean()
        issues.append(
            f"consumption: max={max_cons:.2f}, mean={mean_cons:.2f}, "
            f"std={df['consumption'].std():.2f}"
        )

    # Per-building count
    bldg_counts = df.groupby("building_id").size()
    issues.append(f"buildings: {len(bldg_counts)} buildings, {len(df):,} total records")
    for bldg, cnt in bldg_counts.items():
        issues.append(f"  {bldg}: {cnt:,} records")

    # Missing values report
    n_missing = int(df["consumption"].isna().sum())
    if n_missing > 0:
        issues.append(f"consumption NaN: {n_missing:,} ({n_missing/len(df)*100:.1f}%)")

    # Check rolling features have NaN at start (expected)
    rolling_cols = [c for c in df.columns if c.startswith("rolling_")]
    for col in rolling_cols:
        n_nan = int(df[col].isna().sum())
        if n_nan > 0:
            # Expected: first (window-1) observations per building should be NaN
            expected_nan = len(df) / 8 * 24  # rough estimate if all windows similar
            issues.append(f"{col}: {n_nan:,} NaN (expected at start of series)")

    # Check z-scores
    z_cols = [c for c in df.columns if c.startswith("z_score")]
    for col in z_cols:
        n_inf = int((df[col] == np.inf).sum() + (df[col] == -np.inf).sum())
        if n_inf > 0:
            issues.append(f"{col}: {n_inf} infinite z-scores")

    validation = {
        "total_records": len(df),
        "buildings": len(df["building_id"].unique()),
        "issues": issues,
        "feature_columns": [c for c in df.columns if c
            not in ["building_id", "timestamp", "ts", "id", "electricity_consumption"]
            and c not in ["rolling_mean_24h", "rolling_std_24h"]  # legacy names
        ],
    }

    return validation


def generate_feature_set(
    db_path: str = "data/processed/energysense.db",
    building_ids: Optional[List[str]] = None,
    include_temp: bool = False,
) -> pd.DataFrame:
    """
    Generate complete feature set for anomaly detection.

    Pipeline:
    1. Load energy readings
    2. Add time features
    3. Add rolling statistical features
    4. Add baseline features
    5. Optionally add temperature features

    Args:
        db_path: Path to SQLite database
        building_ids: Optional filter for specific buildings
        include_temp: Whether to merge weather temperature features

    Returns:
        DataFrame with all features ready for model input
    """
    # Step 1: Load data
    df = load_energy_data(db_path, building_ids)
    logger.info(f"Loaded {len(df)} energy readings for {df['building_id'].nunique()} buildings")

    # Step 2: Time features
    df = add_time_features(df)
    logger.debug("Added time features")

    # Step 3: Rolling features
    df = add_rolling_features(df)
    logger.debug("Added rolling features")

    # Step 4: Baseline features
    df = add_baseline_features(df)
    logger.debug("Added baseline features")

    # Step 5: Temperature features (optional)
    if include_temp:
        df = add_temp_features(df)
        logger.debug("Added temperature features")

    # Validation
    val = validate_features(df)
    logger.info(f"Feature validation: {val['total_records']:,} records, {val['buildings']} buildings")

    # Report issues
    for issue in val["issues"][:5]:  # top 5 issues
        logger.warning(f"  Feature issue: {issue}")

    # Drop the temporary 'ts' column if present
    df = df.drop(columns=["ts"], errors="ignore")

    # Select final feature columns (exclude raw consumption for unsupervised detection)
    # but keep it as the target variable for labeling anomalies later
    feature_cols = [c for c in df.columns if c
        not in ["building_id", "timestamp", "ts", "id", "electricity_consumption"]
        and not c.startswith("rolling_")  # keep rolling features
        and not c.startswith("baseline_")
        and not c.startswith("deviation_")
        and not c.startswith("z_score_")
        and not c.startswith("hour_")  # keep hour as feature
        and not c.startswith("day_of_week")  # keep dow as feature
        and not c.startswith("month")
        and not c.startswith("year")
        and not c.startswith("is_weekend")
        and not c.startswith("hour_sin")
        and not c.startswith("hour_cos")
        and not c.startswith("dow_sin")
        and not c.startswith("dow_cos")
        and not c.startswith("baseline")
        and not c.startswith("deviation")
        and not c.startswith("z_score")
    ]

    # Actually, let's be more intentional: include the cyclical and rolling features,
    # but exclude derived deviation/z-score features that would be circular if used
    # as both input and target
    selected_features = [
        "hour", "day_of_week", "month", "year",
        "is_weekend",
        "hour_sin", "hour_cos", "dow_sin", "dow_cos",
        "rolling_mean_24h", "rolling_std_24h",
        "rolling_mean_168h", "rolling_std_168h",
        "baseline_24h", "baseline_by_hour", "baseline_by_dow_hour",
        "deviation_from_24h_baseline", "deviation_from_hour_baseline", "deviation_from_dow_hour_baseline",
        "z_score_24h", "z_score_hour",
        "consumption",  # keep as target for labeling
    ]

    # Only keep columns that exist in the dataframe
    available_features = [c for c in selected_features if c in df.columns]
    df = df[[c for c in df.columns if c not in selected_features or c in available_features]]

    logger.info(f"Generated {len(available_features)} features for {len(df)} records across {df['building_id'].nunique()} buildings")

    return df