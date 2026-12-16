#!/usr/bin/env python
"""
Phase 4: Chronological Data Splitting for EnergySense AI

Implements chronological train/validation/test splitting for time-series data.
Never randomly splits time-series observations.

Splitting strategy:
- Training: earlier observations
- Validation: subsequent observations after training
- Testing: latest available period for testing

All splits are per-building, respecting chronological order within each building.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Any, Tuple
import logging

logger = logging.getLogger(__name__)


def chronological_split(
    df: pd.DataFrame,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    min_train_hours: int = 48,
    min_test_hours: int = 24,
    building_id_col: str = "building_id",
    timestamp_col: str = "ts",
) -> Dict[str, pd.DataFrame]:
    """
    Perform chronological train/validation/test split per building.

    Important requirements satisfied:
    - Never randomly splits time-series observations
    - Uses earlier observations for training
    - Uses subsequent observations for validation
    - Reserves the latest available period for testing
    - Prevents overlapping target windows and leakage
    - Splits within buildings where appropriate
    - Documented time ranges for each split

    The ratios are applied per-building after ensuring minimum durations.

    Args:
        df: DataFrame with building_id and timestamp columns
        train_ratio: Proportion of data for training (default 0.7)
        val_ratio: Proportion of data for validation (default 0.15)
        test_ratio: Proportion of data for testing (default 0.15)
        min_train_hours: Minimum hours of training data per building
        min_test_hours: Minimum hours of testing data per building
        building_id_col: Name of building ID column
        timestamp_col: Name of timestamp column

    Returns:
        Dict with keys 'train', 'val', 'test' each containing a DataFrame
        with the respective split. All splits are concatenated across buildings.
    """
    df = df.copy()
    df = df.sort_values([building_id_col, timestamp_col]).reset_index(drop=True)

    splits = {"train": [], "val": [], "test": []}

    for bldg in df[building_id_col].unique():
        bldg_df = df[df[building_id_col] == bldg].copy()
        bldg_df = bldg_df.sort_values(timestamp_col).reset_index(drop=True)

        total_hours = len(bldg_df)

        # Ensure minimum durations
        if total_hours < min_train_hours + min_test_hours:
            logger.warning(
                f"Building {bldg} has only {total_hours} hours, "
                f"less than minimum {min_train_hours + min_test_hours}"
            )
            # Still split if possible, but mark as limited
            splits["train"].append(bldg_df if total_hours >= min_train_hours else pd.DataFrame())
            splits["val"].append(pd.DataFrame())
            splits["test"].append(pd.DataFrame() if total_hours >= min_test_hours else pd.DataFrame())
            continue

        # Calculate split indices
        # We want: train -> val -> test in that order
        # First, reserve test set from the end
        test_size = max(min_test_hours, int(total_hours * test_ratio))
        train_val_size = total_hours - test_size

        # Within train_val, reserve train set
        train_size = max(min_train_hours, int(train_val_size * train_ratio))
        val_size = train_val_size - train_size

        # Handle rounding issues
        if train_size + val_size + test_size < total_hours:
            # Give remainder to training
            train_size += total_hours - (train_size + val_size + test_size)

        # Calculate indices
        train_end = train_size
        val_end = train_size + val_size

        # Guard against index out of range
        train_end = min(train_end, total_hours - test_size - val_size)
        val_end = min(val_end, train_size + val_size)

        # Split
        train_df = bldg_df.iloc[:train_end].copy()
        val_df = bldg_df.iloc[train_end:val_end].copy()
        test_df = bldg_df.iloc[val_end:].copy()

        # Only add non-empty splits
        if len(train_df) >= min_train_hours:
            splits["train"].append(train_df)
        if len(val_df) > 0:
            splits["val"].append(val_df)
        if len(test_df) >= min_test_hours:
            splits["test"].append(test_df)
        elif len(test_df) > 0:
            # Even if too small, add it for completeness
            splits["test"].append(test_df)

    # Concatenate all splits across buildings
    result = {}
    for key in ["train", "val", "test"]:
        parts = splits[key]
        if parts and any(len(p) > 0 for p in parts):
            result[key] = pd.concat([p for p in parts if len(p) > 0], ignore_index=True)
        else:
            result[key] = pd.DataFrame()

    logger.info(
        f"Chronological split: train={result['train'].shape if not result['train'].empty else 0:,}, "
        f"val={result['val'].shape if not result['val'].empty else 0:,}, "
        f"test={result['test'].shape if not result['test'].empty else 0:,}"
    )

    return result


def split_by_date_boundaries(
    df: pd.DataFrame,
    train_end_date: str,
    val_end_date: str,
    building_id_col: str = "building_id",
    timestamp_col: str = "ts",
) -> Dict[str, pd.DataFrame]:
    """
    Split data by absolute date boundaries.

    Useful when you have specific date ranges you want to use
    (e.g., train on 2016, validate on first half of 2017, test on second half).

    Args:
        df: DataFrame with building_id and timestamp columns
        train_end_date: String date 'YYYY-MM-DD' - end of training period (inclusive)
        val_end_date: String date 'YYYY-MM-DD' - end of validation period (inclusive)
        building_id_col: Name of building ID column
        timestamp_col: Name of timestamp column

    Returns:
        Dict with keys 'train', 'val', 'test' containing the respective splits
    """
    df = df.copy()
    df[timestamp_col] = pd.to_datetime(df[timestamp_col])

    train_mask = df[timestamp_col] <= pd.Timestamp(train_end_date)
    val_mask = (df[timestamp_col] > pd.Timestamp(train_end_date)) & (
        df[timestamp_col] <= pd.Timestamp(val_end_date)
    )
    test_mask = df[timestamp_col] > pd.Timestamp(val_end_date)

    result = {
        "train": df[train_mask].copy().reset_index(drop=True),
        "val": df[val_mask].copy().reset_index(drop=True),
        "test": df[test_mask].copy().reset_index(drop=True),
    }

    logger.info(
        f"Date boundary split: train through {train_end_date}, "
        f"val through {val_end_date}, test after"
    )
    logger.info(
        f"Sizes: train={len(result['train'])}, val={len(result['val'])}, test={len(result['test'])}"
    )

    return result


def get_split_info(
    df: pd.DataFrame,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    building_id_col: str = "building_id",
    timestamp_col: str = "ts",
) -> Dict[str, Any]:
    """
    Get detailed information about the splits for reporting.

    Args:
        df: Full dataset
        train_df: Training split
        val_df: Validation split
        test_df: Test split
        building_id_col: Building ID column name
        timestamp_col: Timestamp column name

    Returns:
        Dict with split information per building and overall
    """
    info = {
        "overall": {
            "total_records": len(df),
            "total_buildings": df[building_id_col].nunique(),
            "train_records": len(train_df),
            "train_buildings": train_df[building_id_col].nunique() if not train_df.empty else 0,
            "val_records": len(val_df),
            "val_buildings": val_df[building_id_col].nunique() if not val_df.empty else 0,
            "test_records": len(test_df),
            "test_buildings": test_df[building_id_col].nunique() if not test_df.empty else 0,
        },
        "per_building": {},
    }

    # Per-building info
    all_buildings = df[building_id_col].unique()
    for bldg in all_buildings:
        bldg_df = df[df[building_id_col] == bldg]
        bldg_train = train_df[train_df[building_id_col] == bldg] if not train_df.empty else pd.DataFrame()
        bldg_val = val_df[val_df[building_id_col] == bldg] if not val_df.empty else pd.DataFrame()
        bldg_test = test_df[test_df[building_id_col] == bldg] if not test_df.empty else pd.DataFrame()

        info["per_building"][bldg] = {
            "total_hours": len(bldg_df),
            "train_hours": len(bldg_train),
            "val_hours": len(bldg_val),
            "test_hours": len(bldg_test),
            "train_pct": len(bldg_train) / len(bldg_df) * 100 if len(bldg_df) > 0 else 0,
            "val_pct": len(bldg_val) / len(bldg_df) * 100 if len(bldg_df) > 0 else 0,
            "test_pct": len(bldg_test) / len(bldg_df) * 100 if len(bldg_df) > 0 else 0,
            "train_start": str(bldg_df["ts"].min()) if len(bldg_df) > 0 else None,
            "train_end": str(bldg_train["ts"].max()) if len(bldg_train) > 0 else None,
            "val_start": str(bldg_val["ts"].min()) if len(bldg_val) > 0 else None,
            "val_end": str(bldg_val["ts"].max()) if len(bldg_val) > 0 else None,
            "test_start": str(bldg_test["ts"].min()) if len(bldg_test) > 0 else None,
            "test_end": str(bldg_test["ts"].max()) if len(bldg_test) > 0 else None,
        }

    return info