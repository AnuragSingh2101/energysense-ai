"""
Forecasting Module for EnergySense

Implements baseline and ML-based energy consumption forecasting.
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
import joblib
import yaml

logger = logging.getLogger(__name__)


class EnergyForecaster:
    """Forecasts building energy consumption using multiple methods."""

    def __init__(self, config_path: str = "config/settings.yaml"):
        """Initialize forecaster with configuration."""
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.forecast_config = self.config['forecasting']
        self.preprocessing_config = self.config['preprocessing']
        
        self.building_id_col = self.preprocessing_config['building_id_column']
        self.timestamp_col = self.preprocessing_config['timestamp_column']
        self.consumption_col = self.preprocessing_config['consumption_column']
        
        self.forecast_horizon = self.forecast_config['forecast_horizon']
        self.test_size = self.forecast_config['test_size']
        self.seasonal_period = self.forecast_config['seasonal_period']
        self.ma_window = self.forecast_config['ma_window']
        self.models_to_evaluate = self.forecast_config['models']
        
        self.models = {}
        self.scalers = {}

    def prepare_building_data(self, df: pd.DataFrame, building_id: str) -> pd.DataFrame:
        """Prepare time series data for a single building."""
        building_df = df[df[self.building_id_col] == building_id].copy()
        building_df = building_df.sort_values(self.timestamp_col).reset_index(drop=True)
        
        # Set timestamp as index
        building_df = building_df.set_index(self.timestamp_col)
        
        # Ensure hourly frequency
        building_df = building_df.asfreq('h')
        
        # Forward fill missing values (up to a limit)
        building_df[self.consumption_col] = building_df[self.consumption_col].ffill(limit=6)
        
        return building_df

    def create_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create time-based features for ML models."""
        df = df.copy()
        
        # Time features
        df['hour'] = df.index.hour
        df['day_of_week'] = df.index.dayofweek
        df['day'] = df.index.day
        df['month'] = df.index.month
        df['year'] = df.index.year
        df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
        df['quarter'] = df.index.quarter
        
        # Cyclical encoding
        df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
        df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
        df['dow_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
        df['dow_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 7)
        df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
        df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)
        
        # Lag features
        for lag in [1, 2, 3, 6, 12, 24, 48, 168]:  # 1h, 2h, 3h, 6h, 12h, 1d, 2d, 1w
            df[f'lag_{lag}'] = df[self.consumption_col].shift(lag)
        
        # Rolling features
        for window in [6, 12, 24, 168]:
            df[f'rolling_mean_{window}'] = df[self.consumption_col].rolling(window=window, min_periods=1).mean()
            df[f'rolling_std_{window}'] = df[self.consumption_col].rolling(window=window, min_periods=1).std()
        
        # Drop NaN rows created by lagging
        df = df.dropna()
        
        return df

    def seasonal_naive_forecast(self, train_data: pd.Series, 
                                horizon: int) -> np.ndarray:
        """Seasonal naive forecast (same as same period last season)."""
        period = self.seasonal_period
        last_season = train_data[-period:]
        
        # Repeat the seasonal pattern
        n_repeats = int(np.ceil(horizon / period))
        forecast = np.tile(last_season.values, n_repeats)[:horizon]
        
        return forecast

    def moving_average_forecast(self, train_data: pd.Series, 
                                horizon: int) -> np.ndarray:
        """Moving average forecast."""
        window = self.ma_window
        last_ma = train_data.rolling(window=window, min_periods=1).mean().iloc[-1]
        return np.full(horizon, last_ma)

    def train_ml_model(self, train_df: pd.DataFrame, 
                       model_type: str = 'linear_regression') -> Any:
        """Train ML model for forecasting."""
        # Prepare features and target - exclude non-numeric columns
        exclude_cols = [self.consumption_col, self.building_id_col, self.timestamp_col]
        feature_cols = [c for c in train_df.columns if c not in exclude_cols 
                       and pd.api.types.is_numeric_dtype(train_df[c])]
        X = train_df[feature_cols]
        y = train_df[self.consumption_col]
        
        if model_type == 'linear_regression':
            model = LinearRegression()
        elif model_type == 'random_forest':
            model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
        else:
            raise ValueError(f"Unknown model type: {model_type}")
        
        model.fit(X, y)
        return model, feature_cols

    def evaluate_model(self, model: Any, test_df: pd.DataFrame, 
                       feature_cols: List[str]) -> Dict[str, float]:
        """Evaluate model on test data."""
        X_test = test_df[feature_cols]
        y_test = test_df[self.consumption_col]
        
        y_pred = model.predict(X_test)
        
        mae = mean_absolute_error(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        mape = np.mean(np.abs((y_test - y_pred) / y_test.replace(0, np.nan))) * 100
        
        return {
            'mae': float(mae),
            'rmse': float(rmse),
            'mape': float(mape) if not np.isnan(mape) else None
        }

    def forecast_building(self, df: pd.DataFrame, building_id: str) -> Dict[str, Any]:
        """Run complete forecasting pipeline for a building."""
        logger.info(f"Forecasting for building: {building_id}")
        
        # Prepare data
        building_df = self.prepare_building_data(df, building_id)
        
        if len(building_df) < 100:
            logger.warning(f"Insufficient data for building {building_id}: {len(building_df)} readings")
            return {}
        
        # Create features
        feature_df = self.create_features(building_df)
        
        if len(feature_df) < 50:
            logger.warning(f"Insufficient feature data for building {building_id}")
            return {}
        
        # Chronological train/test split
        split_idx = int(len(feature_df) * (1 - self.test_size))
        train_df = feature_df.iloc[:split_idx]
        test_df = feature_df.iloc[split_idx:]
        
        train_series = train_df[self.consumption_col]
        test_series = test_df[self.consumption_col]
        
        results = {
            'building_id': building_id,
            'train_size': len(train_df),
            'test_size': len(test_df),
            'forecast_horizon': self.forecast_horizon,
            'models': {}
        }
        
        # Baseline 1: Seasonal Naive
        if 'seasonal_naive' in self.models_to_evaluate:
            logger.info("Running Seasonal Naive forecast...")
            sn_forecast = self.seasonal_naive_forecast(train_series, len(test_series))
            
            mae = mean_absolute_error(test_series, sn_forecast)
            rmse = np.sqrt(mean_squared_error(test_series, sn_forecast))
            mape = np.mean(np.abs((test_series - sn_forecast) / test_series.replace(0, np.nan))) * 100
            
            results['models']['seasonal_naive'] = {
                'test_predictions': sn_forecast.tolist(),
                'mae': float(mae),
                'rmse': float(rmse),
                'mape': float(mape) if not np.isnan(mape) else None
            }
        
        # Baseline 2: Moving Average
        if 'moving_average' in self.models_to_evaluate:
            logger.info("Running Moving Average forecast...")
            ma_forecast = self.moving_average_forecast(train_series, len(test_series))
            
            mae = mean_absolute_error(test_series, ma_forecast)
            rmse = np.sqrt(mean_squared_error(test_series, ma_forecast))
            mape = np.mean(np.abs((test_series - ma_forecast) / test_series.replace(0, np.nan))) * 100
            
            results['models']['moving_average'] = {
                'test_predictions': ma_forecast.tolist(),
                'mae': float(mae),
                'rmse': float(rmse),
                'mape': float(mape) if not np.isnan(mape) else None
            }
        
        # ML Models
        if 'linear_regression' in self.models_to_evaluate:
            logger.info("Training Linear Regression...")
            model, feature_cols = self.train_ml_model(train_df, 'linear_regression')
            metrics = self.evaluate_model(model, test_df, feature_cols)
            
            # Future forecast
            future_features = self._create_future_features(building_df, self.forecast_horizon)
            future_pred = model.predict(future_features[feature_cols])
            
            results['models']['linear_regression'] = {
                'test_predictions': model.predict(test_df[feature_cols]).tolist(),
                'future_predictions': future_pred.tolist(),
                'mae': metrics['mae'],
                'rmse': metrics['rmse'],
                'mape': metrics['mape'],
                'feature_cols': feature_cols
            }
            
            # Save model
            self.models[f'{building_id}_lr'] = model
        
        if 'random_forest' in self.models_to_evaluate:
            logger.info("Training Random Forest...")
            model, feature_cols = self.train_ml_model(train_df, 'random_forest')
            metrics = self.evaluate_model(model, test_df, feature_cols)
            
            future_features = self._create_future_features(building_df, self.forecast_horizon)
            future_pred = model.predict(future_features[feature_cols])
            
            results['models']['random_forest'] = {
                'test_predictions': model.predict(test_df[feature_cols]).tolist(),
                'future_predictions': future_pred.tolist(),
                'mae': metrics['mae'],
                'rmse': metrics['rmse'],
                'mape': metrics['mape'],
                'feature_cols': feature_cols
            }
            
            self.models[f'{building_id}_rf'] = model
        
        # Store actual values for comparison
        results['actual_test'] = test_series.tolist()
        results['test_timestamps'] = test_series.index.strftime('%Y-%m-%d %H:%M:%S').tolist()
        results['future_timestamps'] = pd.date_range(
            start=building_df.index[-1] + pd.Timedelta(hours=1),
            periods=self.forecast_horizon,
            freq='H'
        ).strftime('%Y-%m-%d %H:%M:%S').tolist()
        
        return results

    def _create_future_features(self, building_df: pd.DataFrame, 
                                horizon: int) -> pd.DataFrame:
        """Create feature dataframe for future predictions."""
        # Get last known values for lag features
        last_values = building_df[self.consumption_col].values
        
        # Create future timestamps
        future_index = pd.date_range(
            start=building_df.index[-1] + pd.Timedelta(hours=1),
            periods=horizon,
            freq='H'
        )
        
        future_df = pd.DataFrame(index=future_index)
        
        # Time features
        future_df['hour'] = future_df.index.hour
        future_df['day_of_week'] = future_df.index.dayofweek
        future_df['day'] = future_df.index.day
        future_df['month'] = future_df.index.month
        future_df['year'] = future_df.index.year
        future_df['is_weekend'] = (future_df['day_of_week'] >= 5).astype(int)
        future_df['quarter'] = future_df.index.quarter
        
        # Cyclical encoding
        future_df['hour_sin'] = np.sin(2 * np.pi * future_df['hour'] / 24)
        future_df['hour_cos'] = np.cos(2 * np.pi * future_df['hour'] / 24)
        future_df['dow_sin'] = np.sin(2 * np.pi * future_df['day_of_week'] / 7)
        future_df['dow_cos'] = np.cos(2 * np.pi * future_df['day_of_week'] / 7)
        future_df['month_sin'] = np.sin(2 * np.pi * future_df['month'] / 12)
        future_df['month_cos'] = np.cos(2 * np.pi * future_df['month'] / 12)
        
        # Lag features - use last known values
        for lag in [1, 2, 3, 6, 12, 24, 48, 168]:
            if lag <= len(last_values):
                future_df[f'lag_{lag}'] = last_values[-lag]
            else:
                future_df[f'lag_{lag}'] = last_values[0]  # fallback
        
        # Rolling features - approximate using last values
        for window in [6, 12, 24, 168]:
            if window <= len(last_values):
                future_df[f'rolling_mean_{window}'] = np.mean(last_values[-window:])
                future_df[f'rolling_std_{window}'] = np.std(last_values[-window:])
            else:
                future_df[f'rolling_mean_{window}'] = np.mean(last_values)
                future_df[f'rolling_std_{window}'] = np.std(last_values)
        
        return future_df

    def run_forecasting_pipeline(self, df: pd.DataFrame, 
                                 building_ids: Optional[List[str]] = None) -> Dict[str, Any]:
        """Run forecasting for multiple buildings."""
        if building_ids is None:
            building_ids = df[self.building_id_col].unique().tolist()
        
        all_results = {}
        
        for building_id in building_ids:
            try:
                results = self.forecast_building(df, building_id)
                if results:
                    all_results[building_id] = results
            except Exception as e:
                logger.error(f"Forecasting failed for {building_id}: {e}")
                all_results[building_id] = {'error': str(e)}
        
        # Save results
        self._save_results(all_results)
        
        return all_results

    def _save_results(self, results: Dict[str, Any]) -> None:
        """Save forecasting results to files."""
        # Save detailed results
        import json
        results_path = Path("reports/forecasting_results.json")
        results_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Convert numpy arrays to lists for JSON serialization
        def convert(obj):
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, (np.integer, np.floating)):
                return float(obj)
            elif isinstance(obj, dict):
                return {k: convert(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [convert(v) for v in obj]
            return obj
        
        with open(results_path, 'w') as f:
            json.dump(convert(results), f, indent=2, default=str)
        
        logger.info(f"Forecasting results saved to {results_path}")

    def create_forecast_dataframe(self, results: Dict[str, Any]) -> pd.DataFrame:
        """Create a unified DataFrame from forecasting results for database insertion."""
        rows = []
        
        for building_id, result in results.items():
            if 'error' in result:
                continue
            
            # Test set predictions
            test_timestamps = result.get('test_timestamps', [])
            actual_test = result.get('actual_test', [])
            
            for model_name, model_result in result.get('models', {}).items():
                test_preds = model_result.get('test_predictions', [])
                
                for i, (ts, actual, pred) in enumerate(zip(test_timestamps, actual_test, test_preds)):
                    rows.append({
                        'building_id': building_id,
                        'timestamp': ts,
                        'actual_consumption': actual,
                        'predicted_consumption': pred,
                        'model_name': model_name,
                        'model_version': '1.0',
                        'horizon_hours': 1,  # One-step ahead on test set
                        'mae': model_result.get('mae'),
                        'rmse': model_result.get('rmse'),
                        'mape': model_result.get('mape'),
                        'is_future': 0
                    })
                
                # Future predictions
                future_timestamps = result.get('future_timestamps', [])
                future_preds = model_result.get('future_predictions', [])
                
                for i, (ts, pred) in enumerate(zip(future_timestamps, future_preds)):
                    rows.append({
                        'building_id': building_id,
                        'timestamp': ts,
                        'actual_consumption': None,
                        'predicted_consumption': pred,
                        'model_name': model_name,
                        'model_version': '1.0',
                        'horizon_hours': i + 1,
                        'mae': model_result.get('mae'),
                        'rmse': model_result.get('rmse'),
                        'mape': model_result.get('mape'),
                        'is_future': 1
                    })
        
        return pd.DataFrame(rows)


def run_forecasting(config_path: str = "config/settings.yaml") -> Dict[str, Any]:
    """Run complete forecasting pipeline."""
    logging.basicConfig(level=logging.INFO)
    
    # Load processed data
    data_path = Path("data/processed/analytical_dataset.parquet")
    if not data_path.exists():
        raise FileNotFoundError(f"Processed data not found at {data_path}. Run preprocessing first.")
    
    df = pd.read_parquet(data_path)
    logger.info(f"Loaded data: {df.shape}")
    
    # Initialize forecaster
    forecaster = EnergyForecaster(config_path)
    
    # Get building IDs
    building_ids = df[forecaster.building_id_col].unique().tolist()
    logger.info(f"Forecasting for {len(building_ids)} buildings: {building_ids}")
    
    # Run forecasting
    results = forecaster.run_forecasting_pipeline(df, building_ids)
    
    # Create forecast dataframe for database
    forecast_df = forecaster.create_forecast_dataframe(results)
    
    # Save forecast dataframe
    forecast_path = Path("data/processed/forecasts.parquet")
    forecast_df.to_parquet(forecast_path, index=False)
    logger.info(f"Forecast dataframe saved to {forecast_path}")
    
    return results


def main():
    """Main function for command-line usage."""
    results = run_forecasting()
    print("Forecasting complete.")
    import json
    print(json.dumps({k: v.get('models', {}) for k, v in results.items()}, indent=2, default=str))


if __name__ == "__main__":
    main()