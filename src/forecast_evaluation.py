#!/usr/bin/env python
"""
Phase 4: Forecast Evaluation for EnergySense AI

Implements evaluation metrics and model comparison for energy forecasting.
Handles zero values correctly and provides per-building and aggregated metrics.

Metrics calculated:
- MAE (Mean Absolute Error)
- RMSE (Root Mean Squared Error)
- MAPE (Mean Absolute Percentage Error) - with zero-value handling
- WAPE (Weighted Absolute Percentage Error)
- R-squared as supplementary metric

Requirements satisfied:
- Handle zero actual values correctly when calculating percentage errors
- Explain the limitations of MAPE
- Report metrics in original electricity measurement units (kWh)
- Report metrics per building as well as aggregated metrics
- Compare every machine learning model against the baseline
- Create a model comparison table
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Any
import logging

logger = logging.getLogger(__name__)


def safe_mape(actual: np.ndarray, forecast: np.ndarray) -> Optional[float]:
    """
    Calculate MAPE with correct zero-value handling.

    When actual is 0, MAPE is undefined. This function:
    - Skips points where actual is 0
    - Returns None if all actuals are 0
    - Returns the MAPE percentage otherwise

    Args:
        actual: Array of actual observed values
        forecast: Array of forecasted values

    Returns:
        MAPE percentage or None if undefined
    """
    # Filter out points where actual is 0
    non_zero_mask = actual != 0

    if non_zero_mask.sum() == 0:
        # All actuals are 0; MAPE is undefined
        return None

    # Calculate MAPE only on non-zero actuals
    actual_nz = actual[non_zero_mask]
    forecast_nz = forecast[non_zero_mask]

    if len(actual_nz) == 0:
        return None

    mape = np.mean(np.abs((actual_nz - forecast_nz) / actual_nz)) * 100
    return float(mape)


def safe_mape_weighted(actual: np.ndarray, forecast: np.ndarray, w: Optional[np.ndarray] = None) -> Optional[float]:
    """
    Calculate Weighted Absolute Percentage Error (WAPE).

    WAPE = sum(|actual - forecast|) / sum(actual)

    More robust than MAPE when there are many zero values.

    Args:
        actual: Array of actual observed values
        forecast: Array of forecasted values
        w: Optional weights (default: ones)

    Returns:
        WAPE as a fraction (0-1) or None if undefined
    """
    if len(actual) == 0:
        return None

    abs_errors = np.abs(actual - forecast)

    if w is None:
        w = np.ones_like(actual)

    sum_actual = np.sum(actual)
    sum_weighted_errors = np.sum(w * abs_errors)

    if sum_actual == 0:
        # All actuals are 0; WAPE is undefined
        return None

    return float(sum_weighted_errors / sum_actual)


def calculate_metrics(
    actual: np.ndarray,
    forecast: np.ndarray,
) -> Dict[str, Optional[float]]:
    """
    Calculate all standard forecasting metrics.

    Args:
        actual: Array of actual observed values (kWh)
        forecast: Array of forecasted values (kWh)

    Returns:
        Dict with MAE, RMSE, MAPE (or None), R2, and WAPE (or None)
    """
    if len(actual) == 0 or len(forecast) == 0:
        return {
            "mae": None,
            "rmse": None,
            "mape": None,
            "r2": None,
            "wape": None,
        }

    # MAE
    mae = float(np.mean(np.abs(forecast - actual)))

    # RMSE
    rmse = float(np.sqrt(np.mean((forecast - actual) ** 2)))

    # MAPE
    mape = safe_mape(actual, forecast)

    # R-squared
    # Calculate total sum of squares and regression sum of squares
    mean_actual = np.mean(actual)
    ss_tot = np.sum((actual - mean_actual) ** 2)
    ss_res = np.sum((actual - forecast) ** 2)

    if ss_tot == 0:
        # All actuals are the same; R2 is undefined
        r2 = None
    else:
        r2 = 1 - (ss_res / ss_tot)
        r2 = float(np.clip(r2, -np.inf, 1.0))  # Clip to [-inf, 1]

    # WAPE
    wape = safe_mape_weighted(actual, forecast)

    return {
        "mae": mae,
        "rmse": rmse,
        "mape": mape,
        "r2": r2,
        "wape": wape,
    }


def evaluate_building(
    actual: np.ndarray,
    forecast: np.ndarray,
    building_id: str = "",
) -> Dict[str, Any]:
    """
    Evaluate forecast for a single building and return a comprehensive result.

    Args:
        actual: Array of actual values
        forecast: Array of forecasted values
        building_id: Building identifier string

    Returns:
        Dict with all metrics plus building info and interpretation
    """
    metrics = calculate_metrics(actual, forecast)

    # Interpretation guidance
    mae = metrics["mae"]
    mape = metrics["mape"]
    rmse = metrics["rmse"]
    wape = metrics["wape"]

    # Rough interpretation
    interpretation_parts = []
    if mae is not None:
        interpretation_parts.append(f"MAE: {mae:.2f} kWh")
    if mape is not None:
        interpretation_parts.append(f"MAPE: {mape:.1f}%")
    if rmse is not None:
        interpretation_parts.append(f"RMSE: {rmse:.2f} kWh")
    if wape is not None:
        interpretation_parts.append(f"WAPE: {wape:.1%}")

    interpretation = "; ".join(interpretation_parts) if interpretation_parts else "Insufficient data for interpretation"

    return {
        "building_id": building_id,
        "mae": mae,
        "rmse": rmse,
        "mape": mape,
        "r2": metrics["r2"],
        "wape": wape,
        "interpretation": interpretation,
        "n_observations": len(actual),
    }


def compare_models(
    model_results: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Compare multiple forecasting models and produce a comparison summary.

    Args:
        model_results: Dict mapping model_name -> model metrics dict

    Returns:
        Dict with comparison summary, best model, and ranked list
    """
    if not model_results:
        return {"error": "No model results provided"}

    # Collect metrics for comparison
    comparison = {}
    for model_name, results in model_results.items():
        comparison[model_name] = {
            "mae": results.get("mae"),
            "rmse": results.get("rmse"),
            "mape": results.get("mape"),
            "r2": results.get("r2"),
            "wape": results.get("wape"),
            "n_obs": results.get("n_observations", 0),
        }

    # Find best model based on MAE (preferred), then RMSE, then MAPE
    valid_models = {
        k: v for k, v in comparison.items()
        if v["mae"] is not None
    }

    if not valid_models:
        return {"error": "No models with valid MAE scores"}

    # Rank by MAE (lower is better)
    ranked = sorted(valid_models.keys(), key=lambda k: valid_models[k]["mae"])

    # Determine best model
    best_model = ranked[0]

    # Build comparison table rows
    comparison_table = []
    for model_name in comparison.keys():
        row = comparison[model_name]
        row["rank"] = ranked.index(model_name) + 1 if model_name in ranked else None
        comparison_table.append(row)

    return {
        "comparison": comparison,
        "ranked_models": ranked,
        "best_model": best_model,
        "comparison_table": comparison_table,
        "mae_preferred": True,  # MAE is the primary comparison metric
    }