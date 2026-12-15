"""
Tests for Forecasting Module
"""

import pytest
import pandas as pd
import numpy as np
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).parent.parent / "src"))

from src.forecasting import EnergyForecaster


class TestForecasting:
    """Test cases for EnergyForecaster class."""
    
    @pytest.fixture
    def sample_building_data(self):
        """Create sample building data for testing."""
        np.random.seed(42)
        n = 2000  # Enough for train/test split
        
        dates = pd.date_range('2016-01-01', periods=n, freq='h')
        
        # Create realistic consumption pattern with daily/weekly seasonality
        base = 100
        daily_pattern = 20 * np.sin(2 * np.pi * np.arange(n) / 24)
        weekly_pattern = 10 * np.sin(2 * np.pi * np.arange(n) / (24 * 7))
        noise = np.random.normal(0, 5, n)
        
        consumption = base + daily_pattern + weekly_pattern + noise
        consumption = np.maximum(consumption, 10)  # No negative consumption
        
        df = pd.DataFrame({
            'building_id': ['BLDG_001'] * n,
            'timestamp': dates,
            'electricity_consumption': consumption
        })
        
        return df
    
    def test_prepare_building_data(self, sample_building_data):
        """Test building data preparation."""
        forecaster = EnergyForecaster()
        building_df = forecaster.prepare_building_data(sample_building_data, 'BLDG_001')
        
        assert isinstance(building_df.index, pd.DatetimeIndex)
        assert building_df.index.freq is not None
        assert 'electricity_consumption' in building_df.columns
    
    def test_create_features(self, sample_building_data):
        """Test feature creation."""
        forecaster = EnergyForecaster()
        building_df = forecaster.prepare_building_data(sample_building_data, 'BLDG_001')
        feature_df = forecaster.create_features(building_df)
        
        # Check time features
        assert 'hour' in feature_df.columns
        assert 'day_of_week' in feature_df.columns
        assert 'month' in feature_df.columns
        assert 'is_weekend' in feature_df.columns
        
        # Check cyclical features
        assert 'hour_sin' in feature_df.columns
        assert 'hour_cos' in feature_df.columns
        
        # Check lag features
        assert 'lag_1' in feature_df.columns
        assert 'lag_24' in feature_df.columns
        assert 'lag_168' in feature_df.columns
        
        # Check rolling features
        assert 'rolling_mean_24' in feature_df.columns
        assert 'rolling_std_24' in feature_df.columns
        
        # No NaN values
        assert not feature_df.isna().any().any()
    
    def test_seasonal_naive_forecast(self, sample_building_data):
        """Test seasonal naive forecast."""
        forecaster = EnergyForecaster()
        building_df = forecaster.prepare_building_data(sample_building_data, 'BLDG_001')
        
        train = building_df['electricity_consumption'].iloc[:-100]
        forecast = forecaster.seasonal_naive_forecast(train, 24)
        
        assert len(forecast) == 24
        assert not np.isnan(forecast).any()
    
    def test_moving_average_forecast(self, sample_building_data):
        """Test moving average forecast."""
        forecaster = EnergyForecaster()
        building_df = forecaster.prepare_building_data(sample_building_data, 'BLDG_001')
        
        train = building_df['electricity_consumption'].iloc[:-100]
        forecast = forecaster.moving_average_forecast(train, 24)
        
        assert len(forecast) == 24
        assert all(forecast == forecast[0])  # All same value
    
    def test_train_ml_model(self, sample_building_data):
        """Test ML model training."""
        forecaster = EnergyForecaster()
        building_df = forecaster.prepare_building_data(sample_building_data, 'BLDG_001')
        feature_df = forecaster.create_features(building_df)
        
        # Use small subset for speed
        train_df = feature_df.iloc[:500]
        
        model, feature_cols = forecaster.train_ml_model(train_df, 'linear_regression')
        
        assert model is not None
        assert len(feature_cols) > 0
        assert hasattr(model, 'predict')
    
    def test_evaluate_model(self, sample_building_data):
        """Test model evaluation."""
        forecaster = EnergyForecaster()
        building_df = forecaster.prepare_building_data(sample_building_data, 'BLDG_001')
        feature_df = forecaster.create_features(building_df)
        
        split = int(len(feature_df) * 0.8)
        train_df = feature_df.iloc[:split]
        test_df = feature_df.iloc[split:]
        
        model, feature_cols = forecaster.train_ml_model(train_df, 'linear_regression')
        metrics = forecaster.evaluate_model(model, test_df, feature_cols)
        
        assert 'mae' in metrics
        assert 'rmse' in metrics
        assert 'mape' in metrics
        assert metrics['mae'] >= 0
        assert metrics['rmse'] >= 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])