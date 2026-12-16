#!/usr/bin/env python
"""
Phase 5: Optimization Features for EnergySense AI
"""
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Any
import logging
import sqlite3
import os

logger = logging.getLogger(__name__)


def load_energy_data(db_path="data/processed/energysense.db", building_ids=None):
    import sqlite3
    conn = sqlite3.connect(db_path)
    if building_ids:
        placeholders = ",".join(["?"] * len(building_ids))
        query = f"SELECT building_id, timestamp, electricity_consumption FROM energy_readings WHERE building_id IN ({placeholders})"
        df = pd.read_sql_query(query, conn, params=building_ids)
    else:
        df = pd.read_sql_query("SELECT building_id, timestamp, electricity_consumption FROM energy_readings", conn)
    df['ts'] = pd.to_datetime(df['timestamp'])
    df = df.sort_values(["building_id", "ts"]).reset_index(drop=True)
    df = df.rename(columns={"electricity_consumption": "consumption"})
    df["consumption"] = df["consumption"].astype(float)
    conn.close()
    return df


def load_building_metadata(db_path="data/processed/energysense.db", building_ids=None):
    import sqlite3
    conn = sqlite3.connect(db_path)
    if building_ids:
        placeholders = ",".join(["?"] * len(building_ids))
        query = f"SELECT building_id, site_id, primaryspaceusage, sqm, sqft, yearbuilt, occupants, energystarscore, eui, site_eui FROM building_metadata WHERE building_id IN ({placeholders})"
        df = pd.read_sql_query(query, conn, params=building_ids)
    else:
        df = pd.read_sql_query("SELECT building_id, site_id, primaryspaceusage, sqm, sqft, yearbuilt, occupants, energystarscore, eui, site_eui FROM building_metadata", conn)
    conn.close()
    return df


def load_anomaly_results(db_path="data/processed/energysense.db", building_ids=None):
    parquet_path = os.path.join(
        os.path.dirname(db_path) if os.path.dirname(db_path) else "data/processed",
        "anomaly_results.parquet")
    if os.path.exists(parquet_path):
        df = pd.read_parquet(parquet_path)
        if building_ids and 'building_id' in df.columns:
            df = df[df['building_id'].isin(building_ids)]
        return df
    else:
        return pd.DataFrame(columns=['building_id', 'anomaly_score', 'severity',
                                      'method', 'timestamp'])


def load_anomaly_events(db_path="data/processed/energysense.db", building_ids=None):
    parquet_path = os.path.join(
        os.path.dirname(db_path) if os.path.dirname(db_path) else "data/processed",
        "anomaly_events.parquet")
    if os.path.exists(parquet_path):
        df = pd.read_parquet(parquet_path)
        if building_ids and 'building_id' in df.columns:
            df = df[df['building_id'].isin(building_ids)]
        return df
    else:
        return pd.DataFrame(columns=['building_id', 'event_id', 'start_timestamp',
                                      'end_timestamp', 'duration_hours', 'max_severity',
                                      'num_readings'])


def load_forecast_results(db_path="data/processed/energysense.db", building_ids=None):
    parquet_path = os.path.join(
        os.path.dirname(db_path) if os.path.dirname(db_path) else "data/processed",
        "forecasts.parquet")
    if os.path.exists(parquet_path):
        df = pd.read_parquet(parquet_path)
        if building_ids and 'building_id' in df.columns:
            df = df[df['building_id'].isin(building_ids)]
        return df
    else:
        return pd.DataFrame(columns=['building_id', 'forecast_timestamp',
                                      'predicted_consumption', 'model_name',
                                      'forecast_horizon'])


def calculate_consumption_stats(consumption):
    if len(consumption) == 0 or consumption.isna().all():
        return {"avg_consumption": np.nan, "median_consumption": np.nan,
                "max_consumption": np.nan, "min_consumption": np.nan,
                "consumption_range": np.nan, "total_consumption": np.nan}
    valid = consumption.dropna()
    return {"avg_consumption": float(valid.mean()), "median_consumption": float(valid.median()),
            "max_consumption": float(valid.max()), "min_consumption": float(valid.min()),
            "consumption_range": float(valid.max() - valid.min()), "total_consumption": float(valid.sum())}


def calculate_variability(consumption):
    valid = consumption.dropna()
    if len(valid) < 2:
        return {"consumption_variance": np.nan, "consumption_std": np.nan,
                "coefficient_of_variation": np.nan}
    return {"consumption_variance": float(valid.var()), "consumption_std": float(valid.std()),
            "coefficient_of_variation": float(valid.std() / valid.mean()) if valid.mean() != 0 else np.nan}


def calculate_peak_hour_consumption(consumption, timestamps):
    valid_mask = consumption.notna()
    if not valid_mask.any():
        return {"peak_hour": np.nan, "peak_consumption": np.nan, "off_peak_avg": np.nan}
    valid_hours = timestamps[valid_mask].dt.hour
    valid_values = consumption[valid_mask].values
    hour_series = pd.Series(valid_values, index=valid_hours)
    hour_avg = hour_series.groupby(level=0).mean()
    if hour_avg.empty:
        return {"peak_hour": np.nan, "peak_consumption": np.nan, "off_peak_avg": np.nan}
    peak_hour = hour_avg.idxmax()
    peak_consumption = hour_avg.max()
    off_peak_vals = [v for h, v in zip(valid_hours, valid_values) if h != peak_hour]
    off_peak_avg = float(np.mean(off_peak_vals)) if off_peak_vals else np.nan
    return {"peak_hour": int(peak_hour), "peak_consumption": float(peak_consumption),
            "off_peak_avg": off_peak_avg if not np.isnan(off_peak_avg) else np.nan}


def calculate_overnight_consumption(consumption, timestamps, night_hour_start=22, night_hour_end=6):
    valid_mask = consumption.notna()
    if not valid_mask.any():
        return {"overnight_consumption_kwh": np.nan, "overnight_fraction": np.nan,
                "night_avg_hpf": np.nan}
    hours = timestamps[valid_mask].dt.hour
    night_mask = ((hours >= night_hour_start) | (hours <= night_hour_end))
    night_consumption = consumption[valid_mask & night_mask]
    if len(night_consumption) == 0:
        return {"overnight_consumption_kwh": np.nan, "overnight_fraction": np.nan,
                "night_avg_hpf": np.nan}
    total_consumption = consumption[valid_mask].sum()
    overnight_kwh = night_consumption.sum()
    overnight_fraction = overnight_kwh / total_consumption if total_consumption != 0 else np.nan
    n_night_hours = int(night_mask.sum()) if hasattr(night_mask, 'sum') else int(night_mask)
    night_avg_hpf = overnight_kwh / n_night_hours if n_night_hours > 0 else np.nan
    return {"overnight_consumption_kwh": float(overnight_kwh),
            "overnight_fraction": float(overnight_fraction) if not np.isnan(overnight_fraction) else np.nan,
            "night_avg_hpf": float(night_avg_hpf) if not np.isnan(night_avg_hpf) else np.nan}


def calculate_energy_intensity(consumption_stats, sqm=None, sqft=None):
    avg = consumption_stats.get("avg_consumption", np.nan)
    if np.isnan(avg) or (sqm is None and sqft is None):
        return {"energy_intensity_kwh_per_sqm": np.nan, "energy_intensity_kwh_per_sqft": np.nan,
                "sqm_used": None, "sqft_used": None}
    if sqm is None and sqft is not None:
        sqm = sqft / 10.7639
    if sqm is not None and sqm > 0:
        intensity_kwh_per_sqm = avg / sqm
        intensity_kwh_per_sqft = avg / sqft if sqft is not None else np.nan
    else:
        intensity_kwh_per_sqm = np.nan
        intensity_kwh_per_sqft = np.nan
    return {"energy_intensity_kwh_per_sqm": float(intensity_kwh_per_sqm) if not np.isnan(intensity_kwh_per_sqm) else np.nan,
            "energy_intensity_kwh_per_sqft": float(intensity_kwh_per_sqft) if not np.isnan(intensity_kwh_per_sqft) else np.nan,
            "sqm_used": sqm, "sqft_used": sqft}


def calculate_historical_trend(consumption, timestamps):
    valid_mask = consumption.notna()
    if not valid_mask.any() or valid_mask.sum() < 10:
        return {"trend_slope_kwh_per_hr": np.nan, "trend_r2": np.nan}
    valid_consumption = consumption[valid_mask].values
    valid_timestamps = timestamps[valid_mask]
    n = len(valid_consumption)
    mid = n // 2
    early = valid_consumption[:mid]
    late = valid_consumption[mid:]
    early_avg = np.mean(early)
    late_avg = np.mean(late)
    time_span_hours = (valid_timestamps.iloc[-1] - valid_timestamps.iloc[0]).total_seconds() / 3600
    time_span_hours = time_span_hours if time_span_hours > 0 else n
    n_segments = max(1, n // 2)
    slope = (late_avg - early_avg) / (time_span_hours / n_segments) if time_span_hours > 0 else 0
    if np.var(valid_consumption) > 0:
        y_mean = np.mean(valid_consumption)
        ss_tot = np.sum((valid_consumption - y_mean) ** 2)
        predicted = early_avg + slope * np.arange(n) / (time_span_hours / n_segments) if time_span_hours > 0 else np.full(n, early_avg)
        ss_res = np.sum((valid_consumption - predicted) ** 2)
        r2 = 1 - (ss_res / ss_tot) if ss_tot > 0 else np.nan
    else:
        r2 = np.nan
    return {"trend_slope_kwh_per_hr": float(slope), "trend_r2": float(r2) if not np.isnan(r2) else np.nan}


def calculate_anomaly_statistics(anomaly_results, anomaly_events, building_id):
    bldg_anomalies = anomaly_results[anomaly_results['building_id'] == building_id] if not anomaly_results.empty else pd.DataFrame()
    bldg_events = anomaly_events[anomaly_events['building_id'] == building_id] if not anomaly_events.empty else pd.DataFrame()
    n_anomalies = len(bldg_anomalies)
    severity_counts = {}
    if n_anomalies > 0 and 'severity' in bldg_anomalies.columns:
        severity_counts = bldg_anomalies['severity'].value_counts().to_dict()
    elif n_anomalies > 0:
        severity_counts = {"unknown": n_anomalies}
    n_events = len(bldg_events)
    total_duration = 0
    avg_duration = 0
    max_severity = "none"
    if n_events > 0 and not bldg_events.empty:
        if 'duration_hours' in bldg_events.columns:
            total_duration = float(bldg_events['duration_hours'].sum())
            avg_duration = float(bldg_events['duration_hours'].mean())
        if 'max_severity' in bldg_events.columns:
            max_severity = str(bldg_events['max_severity'].mode()[0]) if len(bldg_events['max_severity'].mode()) > 0 else "none"
        elif 'severity' in bldg_events.columns:
            max_severity = str(bldg_events['severity'].mode()[0]) if len(bldg_events['severity'].mode()) > 0 else "none"
    avg_anomaly_score = np.nan
    if n_anomalies > 0 and 'anomaly_score' in bldg_anomalies.columns:
        avg_anomaly_score = float(bldg_anomalies['anomaly_score'].mean())
    return {"n_anomalies": n_anomalies, "n_anomaly_events": n_events,
            "total_anomaly_duration_hours": total_duration, "avg_anomaly_duration_hours": avg_duration,
            "max_anomaly_severity": max_severity, "avg_anomaly_score": avg_anomaly_score,
            "severity_distribution": str(severity_counts) if severity_counts else "none"}


def calculate_forecast_demand(forecast_results, building_id, horizon=24):
    bldg_forecast = forecast_results[forecast_results['building_id'] == building_id] if not forecast_results.empty else pd.DataFrame()
    if bldg_forecast.empty:
        return {"forecast_horizon_hours": horizon, "forecasted_peak_kwh": np.nan,
                "forecasted_total_kwh": np.nan, "forecasted_avg_hpf": np.nan}
    preds = bldg_forecast['predicted_consumption'].values
    peak_kwh = float(np.max(preds)) if len(preds) > 0 else np.nan
    total_kwh = float(np.sum(preds)) if len(preds) > 0 else np.nan
    avg_hpf = float(np.mean(preds)) if len(preds) > 0 else np.nan
    actual_horizon = len(preds)
    return {"forecast_horizon_hours": actual_horizon, "forecasted_peak_kwh": peak_kwh,
            "forecasted_total_kwh": total_kwh, "forecasted_avg_hpf": avg_hpf}


def generate_optimization_features(building_id, db_path="data/processed/energysense.db",
                                    include_anomalies=True, include_forecasts=True):
    energy_df = load_energy_data(db_path, [building_id])
    if energy_df.empty:
        logger.warning(f"No energy data for building {building_id}")
        return {}
    meta_df = load_building_metadata(db_path, [building_id])
    bldg_meta = meta_df[meta_df['building_id'] == building_id]
    consumption = energy_df['consumption']
    timestamps = energy_df['ts']
    stats = calculate_consumption_stats(consumption)
    variability = calculate_variability(consumption)
    peak = calculate_peak_hour_consumption(consumption, timestamps)
    overnight = calculate_overnight_consumption(consumption, timestamps)
    intensity = calculate_energy_intensity(stats,
        sqm=bldg_meta.iloc[0]['sqm'] if not bldg_meta.empty else None,
        sqft=bldg_meta.iloc[0]['sqft'] if not bldg_meta.empty else None)
    trend = calculate_historical_trend(consumption, timestamps)
    anomaly_stats = {}
    if include_anomalies:
        anomaly_results = load_anomaly_results(db_path, [building_id])
        anomaly_events = load_anomaly_events(db_path, [building_id])
        anomaly_stats = calculate_anomaly_statistics(anomaly_results, anomaly_events, building_id)
    forecast_stats = {}
    if include_forecasts:
        forecast_results = load_forecast_results(db_path, [building_id])
        forecast_stats = calculate_forecast_demand(forecast_results, building_id)
    features = {"building_id": building_id,
                "avg_consumption_kwh": stats["avg_consumption"],
                "median_consumption_kwh": stats["median_consumption"],
                "max_consumption_kwh": stats["max_consumption"],
                "min_consumption_kwh": stats["min_consumption"],
                "total_consumption_kwh": stats["total_consumption"],
                "consumption_range_kwh": stats["consumption_range"],
                "consumption_variance": variability["consumption_variance"],
                "consumption_std": variability["consumption_std"],
                "coefficient_of_variation": variability["coefficient_of_variation"],
                "peak_hour": peak["peak_hour"], "peak_consumption_kwh": peak["peak_consumption"],
                "off_peak_avg_kwh": peak["off_peak_avg"],
                "overnight_consumption_kwh": overnight["overnight_consumption_kwh"],
                "overnight_fraction_pct": overnight["overnight_fraction"] * 100 if not np.isnan(overnight["overnight_fraction"]) else np.nan,
                "nightly_avg_kwh_per_hour": overnight["night_avg_hpf"],
                "energy_intensity_kwh_per_sqm": intensity["energy_intensity_kwh_per_sqm"],
                "energy_intensity_kwh_per_sqft": intensity["energy_intensity_kwh_per_sqft"],
                "building_sqm": intensity["sqm_used"], "building_sqft": intensity["sqft_used"],
                "trend_slope_kwh_per_hr": trend["trend_slope_kwh_per_hr"],
                "trend_r2": trend["trend_r2"],
                "n_anomalies": anomaly_stats["n_anomalies"],
                "n_anomaly_events": anomaly_stats["n_anomaly_events"],
                "total_anomaly_duration_hours": anomaly_stats["total_anomaly_duration_hours"],
                "avg_anomaly_duration_hours": anomaly_stats["avg_anomaly_duration_hours"],
                "max_anomaly_severity": anomaly_stats["max_anomaly_severity"],
                "avg_anomaly_score": anomaly_stats["avg_anomaly_score"],
                "forecast_horizon_hours": forecast_stats["forecast_horizon_hours"],
                "forecasted_peak_kwh": forecast_stats["forecasted_peak_kwh"],
                "forecasted_total_kwh": forecast_stats["forecasted_total_kwh"],
                "forecasted_avg_hpf": forecast_stats["forecasted_avg_hpf"]}
    if not bldg_meta.empty and 'primaryspaceusage' in bldg_meta.columns:
        features["building_category"] = str(bldg_meta.iloc[0]['primaryspaceusage'])
    else:
        features["building_category"] = "unknown"
    if not bldg_meta.empty and 'site_id' in bldg_meta.columns:
        features["site_id"] = str(bldg_meta.iloc[0]['site_id'])
    else:
        features["site_id"] = "unknown"
    logger.info(f"Generated {len(features)} optimization features for {building_id}")
    return features