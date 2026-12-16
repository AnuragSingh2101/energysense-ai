#!/usr/bin/env python
"""
Phase 4: Forecast Inference for EnergySense AI

Runs forecasting on new data using trained models.
Supports both recursive and direct multi-step forecasting.

Features:
- Next 24-hour forecasts per building
- Next 7-day forecasts (if data supports recursive forecasting)
- Recursive prediction handling (when future lags are unavailable)
- Direct multi-step forecasting (when future features are available)
- Prediction intervals (if defensible method implemented)
- Building-specific forecasts
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Any, Tuple
from pathlib import Path
import logging
import joblib

from src.forecast_models import (
    ForecastingModel,
    train_rf_model,
    train_hgb_model,
    recursive_forecast,
    direct_forecast,
    save_model_artifact,
    load_model_artifact,
)
from src.forecast_features import (
    load_energy_data,
    add_temporal_features,
    add_lag_features,
    add_rolling_features,
    add_building_features,
    generate_feature_set,
)
from src.forecast_evaluation import calculate_metrics

logger = logging.getLogger(__name__)

# Default forecasting horizon
DEFAULT_HORIZON_24 = 24
DEFAULT_HORIZON_168 = 168  # 7 days


class ForecastInference:
    """Run inference/forecasting using trained models."""

    def __init__(
        self,
        model_name: str = "random_forest",
        artifact_dir: str = "artifacts/forecasting",
        horizon_24: int = DEFAULT_HORIZON_24,
        horizon_168: int = DEFAULT_HORIZON_168,
    ):
        self.model_name = model_name
        self.artifact_dir = artifact_dir
        self.horizon_24 = horizon_24
        self.horizon_168 = horizon_168
        self.model = None
        self.feature_names = []
        self.model_params = {}

    def load_model(self) -> bool:
        """Load trained model from artifacts."""
        try:
            artifacts = load_model_artifact(self.artifact_dir, self.model_name)
            self.model = artifacts["model"]  # ForecastingModel wrapper
            self.feature_names = artifacts["feature_names"]
            self.model_params = artifacts.get("model_params", {})
            logger.info(f"Loaded {self.model_name} model from {self.artifact_dir}")
            return True
        except FileNotFoundError:
            logger.warning(f"No saved model found at {self.artifact_dir}")
            return False

    def prepare_forecast_data(
        self,
        db_path: str = "data/processed/energysense.db",
        building_id: str,
        horizon: int = None,
    ) -> Optional[pd.DataFrame]:
        """
        Prepare feature data for forecasting a single building.

        Args:
            db_path: Path to SQLite database
            building_id: Building to forecast
            horizon: Number of hours to forecast (uses DEFAULT_HORIZON_24 if None)

        Returns:
            DataFrame with features for forecasting, or None if insufficient data
        """
        horizon = horizon or self.horizon_24

        # Load energy data for this building
        df = load_energy_data(db_path, building_ids=[building_id])

        if len(df) < horizon + 48:  # Need minimum historical data
            logger.warning(
                f"Insufficient data for building {building_id}: "
                f"{len(df)} hours, need at least {horizon + 48}"
            )
            return None

        # Sort chronologically
        df = df.sort_values("ts").reset_index(drop=True)

        # Add temporal features
        df = add_temporal_features(df)

        # Add lag features (important: shift=1 within the function)
        df = add_lag_features(df, lag_hours=[1, 2, 3, 24, 48, 168])

        # Add rolling features
        df = add_rolling_features(df, window_hours=[3, 24, 168])

        # Add building features
        df = add_building_features(df)

        # We need the most recent 'horizon' hours for forecasting
        # But for recursive forecasting, we need to start from some historical point
        # Let's take the last part of the data

        # For recursive forecasting, we need to generate features step by step
        # Start from a point where we have enough history
        min_history = 168  # Need at least 1 week of history for good lags/rolls
        if len(df) < min_history:
            logger.warning(
                f"Building {building_id} has only {len(df)} hours, need at least {min_history}"
            )
            return None

        # Use the last part of the data for generating future features
        # We'll use the most recent data as the starting point
        start_idx = len(df) - min_history
        historical_data = df.iloc[start_idx:].copy()

        return historical_data

    def generate_recursive_forecast(
        self,
        building_id: str,
        horizon: int = None,
        db_path: str = "data/processed/energysense.db",
    ) -> Dict[str, Any]:
        """
        Generate recursive multi-step forecast for a building.

        In recursive forecasting, each step uses the previous forecast as input.
        This is necessary when future lag/rolling values are unavailable.

        Args:
            building_id: Building to forecast
            horizon: Number of hours to forecast (default 24)
            db_path: Path to SQLite database

        Returns:
            Dict with forecast results including timestamps, predictions, and metrics
        """
        horizon = horizon or self.horizon_24

        # Load and prepare historical data
        historical_data = self.prepare_forecast_data(db_path, building_id, horizon)
        if historical_data is None:
            return {"error": f"Insufficient data for building {building_id}"}

        # Extract the consumption series
        consumption_series = historical_data["consumption"]

        # Load the trained model
        if not self.load_model():
            return {"error": f"Model not found. Train first or load existing model."}

        # For recursive forecasting, we need a feature generator function
        # That takes a series and returns features for the next step
        def feature_generator_for_recursive(series: pd.Series) -> pd.DataFrame:
            """Generate features for recursive forecasting step."""
            # Create a temporary DataFrame
            temp_df = pd.DataFrame({"consumption": series})
            temp_df["ts"] = pd.date_range(
                start=historical_data["ts"].iloc[-1] + pd.Timedelta(hours=1),
                periods=len(series),
                freq="H",
            )
            temp_df = temp_df.set_index("ts")

            # Add temporal features
            temp_df = add_temporal_features(temp_df)

            # Add lag features - for recursive, we use the most recent known lags
            # and the previously forecasted values
            temp_df = add_lag_features(temp_df, lag_hours=[1, 2, 3])

            # Add rolling features
            temp_df = add_rolling_features(temp_df, window_hours=[3, 24])

            # Add building features (static, from the merged data)
            # We'll use the last known building features
            if "sqm" in temp_df.columns:
                # Use the last non-NaN value
                temp_df["sqm"] = temp_df["sqm"].ffill().bfill()
            if "is_Office" in temp_df.columns:
                temp_df["is_Office"] = temp_df["is_Office"].ffill().bfill()

            return temp_df

        # Get initial history for starting the recursive process
        # Use the last portion of historical data as starting point
        initial_history_len = max(168, len(consumption_series) // 2)
        initial_history = consumption_series.iloc[-initial_history_len:]

        # Generate recursive forecast
        try:
            forecasts = recursive_forecast(
                model=self.model,
                initial_data=initial_history,
                horizon=horizon,
                feature_generator=feature_generator_for_recursive,
            )
        except Exception as e:
            logger.error(f"Recursive forecast failed for {building_id}: {e}")
            return {"error": str(e)}

        # Generate timestamps for the forecast
        last_ts = historical_data["ts"].iloc[-1]
        forecast_timestamps = pd.date_range(
            start=last_ts + pd.Timedelta(hours=1),
            periods=horizon,
            freq="H",
        )

        # Calculate metrics if we have actual test data
        # For now, we'll just return the forecast
        # In a full pipeline, we'd have a test set to evaluate against

        results = {
            "building_id": building_id,
            "forecast_horizon": horizon,
            "model_name": self.model_name,
            "forecast_timestamps": forecast_timestamps.strftime("%Y-%m-%d %H:%M:%S").tolist(),
            "predicted_consumption": forecasts.tolist(),
            "forecast_type": "recursive",
        }

        return results

    def generate_direct_forecast(
        self,
        building_id: str,
        future_timestamps: List[str],
        db_path: str = "data/processed/energysense.db",
    ) -> Dict[str, Any]:
        """
        Generate direct multi-step forecast for a building.

        In direct forecasting, each step predicts the target directly using
        features constructed from actual historical data (not previous forecasts).
        Requires that future feature values are available.

        Args:
            building_id: Building to forecast
            future_timestamps: List of timestamp strings for forecast horizon
            db_path: Path to SQLite database

        Returns:
            Dict with forecast results
        """
        # Load historical data to generate features from
        historical_data = self.prepare_forecast_data(db_path, building_id)
        if historical_data is None:
            return {"error": f"Insufficient data for building {building_id}"}

        # Create future feature DataFrame
        future_df = pd.DataFrame(index=pd.to_datetime(future_timestamps))

        # Add temporal features
        future_df = add_temporal_features(future_df)

        # Add lag features - for direct forecast, we need actual lag values
        # We'll use the most recent known lag values from historical data
        last_lags = {}
        for lag in [1, 2, 3, 24, 48, 168]:
            if len(historical_data) >= lag:
                last_lags[f"lag_{lag}h"] = historical_data["consumption"].iloc[-lag]
            else:
                last_lags[f"lag_{lag}h"] = historical_data["consumption"].iloc[-1] if len(historical_data) > 0 else 0

        # Add lag columns to future_df
        for lag_col, lag_val in last_lags.items():
            future_df[lag_col] = lag_val

        # Add rolling features using last known values
        for window in [3, 24, 168]:
            if len(historical_data) >= window:
                last_vals = historical_data["consumption"].iloc[-window:]
                future_df[f"rolling_mean_{window}h"] = np.mean(last_vals)
                future_df[f"rolling_std_{window}h"] = np.std(last_vals)
            else:
                future_df[f"rolling_mean_{window}h"] = historical_data["consumption"].mean()
                future_df[f"rolling_std_{window}h"] = historical_data["consumption"].std()

        # Add building features
        if "sqm" in historical_data.columns:
            future_df["sqm"] = historical_data["sqm"].iloc[-1]
        if "is_Office" in historical_data.columns:
            future_df["is_Office"] = historical_data["is_Office"].iloc[-1]

        # Add weather features if available
        # Note: future weather should NOT be used; this is for historical analysis

        # Align features with model expectations
        # The model expects specific feature names
        if self.feature_names:
            # Only keep features the model expects, in the right order
            aligned_features = future_df[self.feature_names].copy()
            # Fill NaN with 0
            aligned_features = aligned_features.fillna(0)
        else:
            # If we don't know the feature names, use available features
            aligned_features = future_df.select_dtypes(include=[np.number]).fillna(0)

        # Load the trained model
        if not self.load_model():
            return {"error": f"Model not found. Train first or load existing model."}

        # Generate direct forecast
        try:
            predictions = direct_forecast(self.model, aligned_features)
        except Exception as e:
            logger.error(f"Direct forecast failed for {building_id}: {e}")
            return {"error": str(e)}

        # Generate timestamps
        last_ts = historical_data["ts"].iloc[-1]
        forecast_timestamps = pd.date_range(
            start=last_ts + pd.Timedelta(hours=1),
            periods=len(future_timestamps),
            freq="H",
        )

        results = {
            "building_id": building_id,
            "forecast_horizon": len(future_timestamps),
            "model_name": self.model_name,
            "forecast_type": "direct",
            "forecast_timestamps": forecast_timestamps.strftime("%Y-%m-%d %H:%M:%S").tolist(),
            "predicted_consumption": predictions.tolist()
            if hasattr(predictions, 'tolist')
            else [float(p) for p in predictions],
        }

        return results

    def forecast_building(
        self,
        building_id: str,
        horizon: int = None,
        forecast_type: str = "recursive",
        db_path: str = "data/processed/energysense.db",
    ) -> Dict[str, Any]:
        """
        Forecast for a building using the specified method.

        Args:
            building_id: Building to forecast
            horizon: Number of hours to forecast (default 24)
            forecast_type: "recursive" or "direct"
            db_path: Path to SQLite database

        Returns:
            Dict with forecast results
        """
        horizon = horizon or self.horizon_24

        if forecast_type == "recursive":
            return self.generate_recursive_forecast(building_id, horizon, db_path)
        elif forecast_type == "direct":
            # For direct forecast, we need specified future timestamps
            # Generate default 24-hour timestamps
            future_timestamps = pd.date_range(
                start=None,  # Will be set in the method
                periods=self.horizon_24,
                freq="H",
            ).strftime("%Y-%m-%d %H:%M:%S").tolist()
            return self.generate_direct_forecast(building_id, future_timestamps, db_path)
        else:
            return {"error": f"Unknown forecast type: {forecast_type}"}


def run_forecast_pipeline(
    building_ids: List[str] = None,
    model_name: str = "random_forest",
    artifact_dir: str = "artifacts/forecasting",
    horizon: int = 24,
    forecast_type: str = "recursive",
    db_path: str = "data/processed/energysense.db",
) -> Dict[str, Any]:
    """
    Run the full forecasting pipeline for multiple buildings.

    Args:
        building_ids: List of building IDs to forecast (default: all 8 from BDG2)
        model_name: Name of the model to use
        artifact_dir: Directory with saved model artifacts
        horizon: Forecast horizon in hours
        forecast_type: "recursive" or "direct"
        db_path: Path to SQLite database

    Returns:
        Dict with results for all buildings
    """
    if building_ids is None:
        building_ids = [
            "COCKATOO_OFFICE_ALTON",
            "FOX_OFFICE_ROWENA",
            "HOG_PARKING_JOAN",
            "LAMB_EDUCATION_SALVADOR",
            "RAT_EDUCATION_TIM",
            "RAT_LODGING_LUCILLE",
            "RAT_PUBLIC_ROBERTA",
            "WOLF_OFFICE_CARY",
        ]

    # Create inference object
    inference = ForecastInference(
        model_name=model_name,
        artifact_dir=artifact_dir,
        horizon_24=horizon,
    )

    # Run forecasts for all buildings
    results = {}
    for bldg in building_ids:
        result = inference.forecast_building(
            building_id=bldg,
            horizon=horizon,
            forecast_type=forecast_type,
            db_path=db_path,
        )
        results[bldg] = result

    # Summary
    successful = sum(1 for r in results.values() if "error" not in r)
    failed = sum(1 for r in results.values() if "error" in r)

    summary = {
        "model_name": model_name,
        "forecast_type": forecast_type,
        "horizon_hours": horizon,
        "total_buildings": len(building_ids),
        "successful_forecasts": successful,
        "failed_forecasts": failed,
        "building_results": results,
    }

    logger.info(
        f"Forecast pipeline complete: {successful}/{len(building_ids)} buildings "
        f"forecast successfully"
    )

    return summary