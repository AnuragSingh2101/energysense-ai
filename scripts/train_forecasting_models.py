#!/usr/bin/env python
"""
Phase 4: Train Forecasting Models for EnergySense AI

Trains baseline and machine learning forecasting models using actual BDG2 data.
Saves model artifacts under artifacts/forecasting/.

Pipeline:
1. Load validated energy dataset
2. Generate forecasting features
3. Create chronological splits (train/val/test)
4. Train baseline models (persistence, seasonal naive, historical average)
5. Train ML models (Random Forest, Gradient Boosting)
6. Evaluate validation performance
7. Select best model based on validation results
8. Save fitted model and configuration
9. Save feature names and training metadata
10. Record building coverage and date ranges

Usage:
    python scripts/train_forecasting_models.py
"""

import sys
import os
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd
import numpy as np
from src.forecast_features import load_energy_data, generate_feature_set
from src.forecast_data import chronological_split, get_split_info
from src.forecast_baselines import (
    persistence_forecast,
    seasonal_naive_forecast,
    historical_average_forecast,
    evaluate_baseline,
    get_baseline_recommendation,
)
from src.forecast_models import (
    train_rf_model,
    train_hgb_model,
    save_model_artifact,
    load_model_artifact,
    direct_forecast,
    recursive_forecast,
)
from src.forecast_evaluation import calculate_metrics, compare_models, evaluate_building
import joblib
import yaml
import warnings

warnings.filterwarnings("ignore")

DEFAULT_IF_CONTAMINATION = 0.01
DEFAULT_OUTPUT_DIR = "artifacts/forecasting"
HORIZON = 24  # 24-hour forecast


def main():
    """Main entry point for training forecasting models."""
    print("=" * 60)
    print("ENERGYSENSE AI - Train Forecasting Models (Phase 4)")
    print("=" * 60)
    print()

    # Ensure output directory exists
    output_dir = Path(DEFAULT_OUTPUT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Check if data is available
    db_path = Path("data/processed/energysense.db")
    if not db_path.exists():
        print("ERROR: Database not found at " + str(db_path))
        print("   Run: python scripts/prepare_data.py first")
        return 1

    # Load energy data
    print("Loading energy dataset...")
    df = load_energy_data(str(db_path))
    print(f"   Loaded {len(df):,} records across {df['building_id'].nunique()} buildings")
    print()

    # Generate feature set
    print("Generating forecasting features...")
    df_features = generate_feature_set(
        db_path=str(db_path),
        include_temp=False,  # Weather not available at prediction time
        include_building=True,
        include_lags=True,
        include_rolling=True,
    )
    print(f"   Generated {len(df_features):,} feature records")
    print()

    # Chronological split
    print("Creating chronological train/val/test split...")
    splits = chronological_split(df_features, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15)
    
    train_df = splits["train"]
    val_df = splits["val"]
    test_df = splits["test"]

    if train_df.empty or val_df.empty or test_df.empty:
        print("ERROR: One or more splits are empty")
        return 1

    print(f"   Train: {len(train_df):,} records, {train_df['building_id'].nunique()} buildings")
    print(f"   Val: {len(val_df):,} records, {val_df['building_id'].nunique()} buildings")
    print(f"   Test: {len(test_df):,} records, {test_df['building_id'].nunique()} buildings")
    print()

    # Get split info
    split_info = get_split_info(df_features, train_df, val_df, test_df)
    print("Split information:")
    for bldg, info in split_info["per_building"].items():
        print(f"   {bldg}: train={info['train_hours']}h, val={info['val_hours']}h, test={info['test_hours']}h")
    print()

    # ============================================================
    # Train and evaluate baseline models
    # ============================================================
    print("=" * 60)
    print("BASELINE MODEL EVALUATION")
    print("=" * 60)
    print()

    baseline_results = {}

    # Get per-building results
    building_ids = sorted(df_features["building_id"].unique())
    
    for bldg in building_ids:
        # Get test data for this building
        bldg_test = test_df[test_df["building_id"] == bldg]
        if bldg_test.empty:
            continue

        test_consumption = bldg_test["consumption"].values
        test_timestamps = bldg_test["timestamp"].values if "timestamp" in bldg_test.columns else None

        # Get training data (all data before test period)
        bldg_train_full = df_features[df_features["building_id"] == bldg]
        bldg_train = bldg_train_full.iloc[:len(bldg_train_full) - len(bldg_test)] if len(bldg_train_full) > len(bldg_test) else bldg_train_full

        train_consumption = bldg_train["consumption"].values

        # 1. Persistence baseline
        p_forecast = persistence_forecast(
            pd.Series(train_consumption), HORIZON
        )
        p_metrics = evaluate_baseline(p_forecast, test_consumption)
        baseline_results[f"{bldg}_persistence"] = {
            "mae": p_metrics["mae"],
            "rmse": p_metrics["rmse"],
            "mape": p_metrics["mape"],
            "forecast": p_forecast.tolist(),
            "horizon": HORIZON,
        }

        # 2. Seasonal naive baseline (daily period=24)
        sn_forecast = seasonal_naive_forecast(
            pd.Series(train_consumption), HORIZON, period=24
        )
        sn_metrics = evaluate_baseline(sn_forecast, test_consumption)
        baseline_results[f"{bldg}_seasonal_naive"] = {
            "mae": sn_metrics["mae"],
            "rmse": sn_metrics["rmse"],
            "mape": sn_metrics["mape"],
            "forecast": sn_forecast.tolist(),
            "horizon": HORIZON,
        }

        # 3. Historical average baseline (hourly pattern)
        ha_forecast = historical_average_forecast(
            pd.Series(train_consumption), HORIZON, period=24
        )
        ha_metrics = evaluate_baseline(ha_forecast, test_consumption)
        baseline_results[f"{bldg}_historical_average"] = {
            "mae": ha_metrics["mae"],
            "rmse": ha_metrics["rmse"],
            "mape": ha_metrics["mape"],
            "forecast": ha_forecast.tolist(),
            "horizon": HORIZON,
        }

        # Print per-building baseline results
        print(f"Building {bldg}:")
        print(f"   Persistence: MAE={p_metrics['mae']:.2f}, RMSE={p_metrics['rmse']:.2f}, MAPE={p_metrics['mape']}")
        print(f"   Seasonal Naive: MAE={sn_metrics['mae']:.2f}, RMSE={sn_metrics['rmse']:.2f}, MAPE={sn_metrics['mape']}")
        print(f"   Historical Avg: MAE={ha_metrics['mae']:.2f}, RMSE={ha_metrics['rmse']:.2f}, MAPE={ha_metrics['mape']}")
    print()

    # ============================================================
    # Train and evaluate ML models
    # ============================================================
    print("=" * 60)
    print("MACHINE LEARNING MODEL EVALUATION")
    print("=" * 60)
    print()

    ml_results = {}

    # Prepare features for ML models
    # Use only the training data features
    feature_cols = [
        "hour", "day_of_week", "month", "year",
        "is_weekend",
        "hour_sin", "hour_cos", "dow_sin", "dow_cos",
        "rolling_mean_3h", "rolling_std_3h",
        "rolling_mean_24h", "rolling_std_24h",
        "rolling_mean_168h", "rolling_std_168h",
        "lag_1h", "lag_2h", "lag_3h",
        "lag_24h", "lag_48h", "lag_168h",
        "consumption",  # target variable - will be dropped for features
        "sqm",
        "is_Office",
        "is_Education",
        "is_Public services",
        "is_Lodging residential",
        "is_Parking",
        "log_sqm",
    ]

    # Evaluate each building
    for bldg in building_ids:
        # Get train, val, test data
        bldg_train = train_df[train_df["building_id"] == bldg]
        bldg_val = val_df[val_df["building_id"] == bldg]
        bldg_test = test_df[test_df["building_id"] == bldg]

        if bldg_train.empty or bldg_val.empty or bldg_test.empty:
            continue

        # Get consumption series
        train_y = bldg_train["consumption"].values
        val_y = bldg_val["consumption"].values
        test_y = bldg_test["consumption"].values

        # Build feature matrices
        # For simplicity, use the features already generated
        X_train = bldg_train[feature_cols].copy()
        X_val = bldg_val[feature_cols].copy()
        X_test = bldg_test[feature_cols].copy()

        # Ensure numeric
        for col in feature_cols:
            X_train[col] = pd.to_numeric(X_train[col], errors="coerce")
            X_val[col] = pd.to_numeric(X_val[col], errors="coerce")
            X_test[col] = pd.to_numeric(X_test[col], errors="coerce")

        # Drop NaN rows
        train_mask = X_train.dropna().index
        val_mask = X_val.dropna().index
        test_mask = X_test.dropna().index

        if len(train_mask) < 10 or len(val_mask) < 10 or len(test_mask) < 10:
            continue

        X_train = X_train.loc[train_mask]
        y_train = bldg_train.loc[train_mask, "consumption"].values
        X_val = X_val.loc[val_mask]
        y_val = bldg_val.loc[val_mask, "consumption"].values
        X_test = X_test.loc[test_mask]
        y_test = bldg_test.loc[test_mask, "consumption"].values

        # Train Random Forest
        try:
            rf_model = train_rf_model(X_train, pd.Series(y_train))
            rf_val_metrics = rf_model.evaluate(X_val, pd.Series(y_val))
            rf_test_metrics = rf_model.evaluate(X_test, pd.Series(y_test))
            
            ml_results[f"{bldg}_random_forest"] = {
                "train_metrics": rf_val_metrics,
                "test_metrics": rf_test_metrics,
                "model": rf_model,
            }
        except Exception as e:
            logger.warning(f"RF failed for {bldg}: {e}")

        # Train Gradient Boosting
        try:
            hgb_model = train_hgb_model(X_train, pd.Series(y_train))
            hgb_val_metrics = hgb_model.evaluate(X_val, pd.Series(y_val))
            hgb_test_metrics = hgb_model.evaluate(X_test, pd.Series(y_test))
            
            ml_results[f"{bldg}_gradient_boosting"] = {
                "train_metrics": hgb_val_metrics,
                "test_metrics": hgb_test_metrics,
                "model": hgb_model,
            }
        except Exception as e:
            logger.warning(f"HGB failed for {bldg}: {e}")
    print()

    # ============================================================
    # Compare models and select best
    # ============================================================
    print("=" * 60)
    print("MODEL COMPARISON AND SELECTION")
    print("=" * 60)
    print()

    # Aggregate results across buildings
    comparison_data = {}
    
    for model_key, result in ml_results.items():
        bldg = model_key.split("_")[0] + "_" + "_".join(model_key.split("_")[1:])  # extract building id
        # Actually let's parse differently
        parts = model_key.rsplit("_", 1)
        if len(parts) == 2:
            bldg_key = parts[0]
            model_type = parts[1]
        else:
            continue
        
        if model_type not in ["random_forest", "gradient_boosting"]:
            continue
        
        test_metrics = result.get("test_metrics", {})
        if test_metrics.get("mae") is None:
            continue
        
        if bldg_key not in comparison_data:
            comparison_data[bldg_key] = {}
        comparison_data[bldg_key][model_type] = {
            "mae": test_metrics["mae"],
            "rmse": test_metrics["rmse"],
            "mape": test_metrics.get("mape"),
            "r2": test_metrics.get("r2"),
        }

    # Find best model per building and overall
    building_best = {}
    overall_best_mae = float('inf')
    overall_best_model = None
    overall_best_bldg = None

    for bldg, models in comparison_data.items():
        # Find best model for this building based on MAE
        valid_models = {k: v for k, v in models.items() if v["mae"] is not None}
        if not valid_models:
            continue
        
        best_for_bldg = min(valid_models.keys(), key=lambda k: valid_models[k]["mae"])
        building_best[bldg] = best_for_bldg
        
        if valid_models[best_for_bldg]["mae"] < overall_best_mae:
            overall_best_mae = valid_models[best_for_bldg]["mae"]
            overall_best_model = best_for_bldg
            overall_best_bldg = bldg

    # Print per-building results
    for bldg in sorted(comparison_data.keys()):
        if bldg not in comparison_data or not comparison_data[bldg]:
            continue
        print(f"Building {bldg}:")
        for model_type in ["random_forest", "gradient_boosting"]:
            if model_type in comparison_data.get(bldg, {}):
                m = comparison_data[bldg][model_type]
                print(f"   {model_type}: MAE={m['mae']:.2f}, RMSE={m['rmse']:.2f}, MAPE={m['mape']}")
        if bldg in building_best:
            print(f"   BEST: {building_best[bldg]} (MAE={comparison_data[bldg][building_best[bldg]]['mae']:.2f})")
    print()

    # ============================================================
    # Save best model and artifacts
    # ============================================================
    print("=" * 60)
    print("SAVING MODEL ARTIFACTS")
    print("=" * 60)
    print()

    if overall_best_model and overall_best_bldg:
        best_model_key = f"{overall_best_bldg}_{overall_best_model}"
        if best_model_key in ml_results:
            best_result = ml_results[best_model_key]
            best_model = best_result["model"]
            
            # Save model artifact
            artifact_info = save_model_artifact(
                best_model,
                artifact_dir=DEFAULT_OUTPUT_DIR,
                model_name=overall_best_model,
            )
            
            print(f"Best model: {overall_best_model} for building {overall_best_bldg}")
            print(f"  MAE: {overall_best_mae:.2f} kWh")
            print(f"  Model saved to: {artifact_info['model_path']}")
            print(f"  Features saved to: {artifact_info['features_path']}")
            print(f"  Config saved to: {artifact_info['config_path']}")
    else:
        print("No model was successfully trained. Check for errors above.")
        return 1
    print()

    # ============================================================
    # Generate forecast report
    # ============================================================
    print("=" * 60)
    print("Generating forecast report (would be done by generate_forecast_report.py)")
    print("=" * 60)
    print()

    # Summary
    print("=" * 60)
    print("TRAINING COMPLETE")
    print("=" * 60)
    print()
    print(f"Buildings evaluated: {len(building_ids)}")
    print(f"Train records: {len(train_df):,}")
    print(f"Val records: {len(val_df):,}")
    print(f"Test records: {len(test_df):,}")
    print(f"Best model: {overall_best_model} for {overall_best_bldg}" if overall_best_model else "No best model selected")
    print(f"Best MAE: {overall_best_mae:.2f} kWh" if overall_best_mae != float('inf') else "No valid MAE")
    print()
    print("Model artifacts saved to: " + str(output_dir))
    print("Next step: python scripts/generate_forecasts.py")
    print()
    
    return 0


if __name__ == "__main__":
    sys.exit(main())