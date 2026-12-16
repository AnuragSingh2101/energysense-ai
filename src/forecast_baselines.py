#!/usr/bin/env python
"""
Phase 4: Baseline Forecasting Models for EnergySense AI

Implements baseline forecasting models that must be outperformed by ML models.
These are the mandatory baselines against which all machine learning models
are compared.

Models implemented:
A. Persistence baseline - predict next observation = latest available
B. Seasonal naive baseline - use consumption from same period previous day/week
C. Historical average baseline - use historical averages for corresponding time period
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Any
import logging

logger = logging.getLogger(__name__)


def persistence_forecast(
    train_data: pd.Series,
    horizon: int,
) -> np.ndarray:
    """
    Persistence baseline: predict the next observation using the latest available.

    Simple: the forecast for each future step is the last observed value.

    Args:
        train_data: Training series (pandas Series with datetime index)
        horizon: Number of future steps to forecast

    Returns:
        Array of forecasted values (length = horizon)
    """
    if len(train_data) == 0:
        return np.full(horizon, np.nan)

    # Last observed value
    last_value = train_data.iloc[-1]

    # Persistence: repeat last value for all horizon steps
    return np.full(horizon, last_value)


def seasonal_naive_forecast(
    train_data: pd.Series,
    horizon: int,
    period: int = 24,
) -> np.ndarray:
    """
    Seasonal naive baseline: use consumption from the corresponding
    previous daily or weekly period.

    For hourly data with daily seasonality (period=24):
    - The forecast for hour t is the value from hour (t - period) in the past
    - We use the most recent complete seasonal cycle

    For data with weekly seasonality (period=168=7*24):
    - The forecast for hour t is the value from the same hour in the same
      day of the previous week

    Args:
        train_data: Training series (pandas Series with datetime index)
        horizon: Number of future steps to forecast
        period: Seasonal period (24 for hourly daily, 168 for hourly weekly)

    Returns:
        Array of forecasted values (length = horizon)
    """
    if len(train_data) < period:
        # Not enough data for one full seasonal cycle
        # Fall back to persistence
        from .forecast_baselines import persistence_forecast
        return persistence_forecast(train_data, horizon)

    # Get the most recent complete seasonal cycle
    # train_data[-period:] gives us the last 'period' observations
    last_season = train_data.iloc[-period:].values

    # Repeat the seasonal pattern for the requested horizon
    n_repeats = int(np.ceil(horizon / period))
    forecast = np.tile(last_season, n_repeats)[:horizon]

    return forecast


def historical_average_forecast(
    train_data: pd.Series,
    horizon: int,
    period: int = 24,
) -> np.ndarray:
    """
    Historical average baseline: use historical averages for a corresponding
    time period when appropriate.

    Computes the average consumption for each hour-of-day across the entire
    training period, then repeats this pattern for the forecast horizon.

    Args:
        train_data: Training series (pandas Series with datetime index)
        horizon: Number of future steps to forecast
        period: Number of distinct patterns to average over (default 24 for hourly)

    Returns:
        Array of forecasted values (length = horizon)
    """
    if len(train_data) < period:
        # Not enough data
        from .forecast_baselines import persistence_forecast
        return persistence_forecast(train_data, horizon)

    # Compute average consumption for each hour-of-day
    # We use the hour from the timestamp to map to the appropriate average
    hours = train_data.index.hour if hasattr(train_data.index, 'hour') else list(range(period))

    # Build hourly average array
    hourly_avg = np.zeros(period)
    hour_counts = np.zeros(period)

    for i, hour in enumerate(hours):
        mask = train_data.index.hour == hour
        if mask.any():
            hourly_avg[i] = np.mean(train_data[mask].values)
            hour_counts[i] = mask.sum()

    # Avoid division by zero
    hour_counts = np.where(hour_counts == 0, 1, hour_counts)
    hourly_avg = hourly_avg / hour_counts

    # Repeat the hourly pattern for the forecast horizon
    n_repeats = int(np.ceil(horizon / period))
    forecast = np.tile(hourly_avg, n_repeats)[:horizon]

    return forecast


def evaluate_baseline(
    baseline_forecast: np.ndarray,
    actual: np.ndarray,
) -> Dict[str, float]:
    """
    Evaluate a baseline forecast against actual values.

    Calculates MAE, RMSE, and handles zero values correctly for percentage errors.

    Args:
        baseline_forecast: Array of forecasted values
        actual: Array of actual observed values

    Returns:
        Dict with MAE, RMSE, and MAPE (or None if invalid)
    """
    # Ensure same length
    min_len = min(len(baseline_forecast), len(actual))
    forecast = baseline_forecast[:min_len]
    actual_vals = actual[:min_len]

    # MAE
    mae = np.mean(np.abs(forecast - actual_vals))

    # RMSE
    rmse = np.sqrt(np.mean((forecast - actual_vals) ** 2))

    # MAPE - handle zero actual values correctly
    # When actual is 0, MAPE is undefined; we skip those points
    non_zero_mask = actual_vals != 0
    if non_zero_mask.sum() > 0:
        mape = np.mean(np.abs((forecast[non_zero_mask] - actual_vals[non_zero_mask])
                              / actual_vals[non_zero_mask])) * 100
    else:
        mape = None  # All actuals are 0, MAPE undefined

    return {
        "mae": float(mae),
        "rmse": float(rmse),
        "mape": float(mape) if mape is not None and not np.isnan(mape) else None,
    }


def get_baseline_recommendation(
    building_consumption: pd.Series,
    horizon: int = 24,
    period: int = 24,
) -> Dict[str, Any]:
    """
    Get all baseline forecasts for a building and recommend the best one.

    Compares persistence, seasonal naive, and historical average,
    and returns the one with the lowest MAE on the available data.

    Args:
        building_consumption: Series of historical consumption for one building
        horizon: Forecast horizon in hours (default 24)
        period: Seasonal period in hours (default 24 for daily)

    Returns:
        Dict with each baseline's performance and the recommended one
    """
    # Split data: use all but last 'horizon' hours for training
    if len(building_consumption) <= horizon:
        return {"error": "Not enough data for baseline evaluation"}

    train = building_consumption.iloc[:-horizon]
    test = building_consumption.iloc[-horizon:]

    # persistence
    p_forecast = persistence_forecast(train, horizon)
    p_metrics = evaluate_baseline(p_forecast, test.values)

    # seasonal naive
    sn_forecast = seasonal_naive_forecast(train, horizon, period)
    sn_metrics = evaluate_baseline(sn_forecast, test.values)

    # historical average
    ha_forecast = historical_average_forecast(train, horizon, period)
    ha_metrics = evaluate_baseline(ha_forecast, test.values)

    # Build results
    results = {
        "persistence": {
            "forecast": p_forecast.tolist(),
            "mae": p_metrics["mae"],
            "rmse": p_metrics["rmse"],
            "mape": p_metrics["mape"],
        },
        "seasonal_naive": {
            "forecast": sn_forecast.tolist(),
            "mae": sn_metrics["mae"],
            "rmse": sn_metrics["rmse"],
            "mape": sn_metrics["mape"],
        },
        "historical_average": {
            "forecast": ha_forecast.tolist(),
            "mae": ha_metrics["mae"],
            "rmse": ha_metrics["rmse"],
            "mape": ha_metrics["mape"],
        },
    }

    # Find best model based on MAE (preferred over MAPE due to zero-handling)
    valid_models = {k: v for k, v in results.items() if v["mape"] is not None or v["mae"] is not None}
    if valid_models:
        best = min(valid_models.keys(), key=lambda k: valid_models[k]["mae"] if valid_models[k]["mae"] is not None else float('inf'))
        results["best"] = best
        results["best_mae"] = valid_models[best]["mae"]
    else:
        results["best"] = None
        results["best_mae"] = None

    return results