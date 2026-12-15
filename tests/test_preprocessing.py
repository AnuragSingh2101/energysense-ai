"""
Tests for Preprocessing Module
"""

import pytest
import pandas as pd
import numpy as np
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).parent.parent / "src"))

from src.preprocessing import DataPreprocessor


class TestPreprocessing:
    """Test cases for DataPreprocessor class."""
    
    def test_validate_timestamps(self):
        """Test timestamp validation."""
        preprocessor = DataPreprocessor()
        
        df = pd.DataFrame({
            'timestamp': ['2016-01-01 00:00:00', '2016-01-01 01:00:00', 'invalid'],
            'value': [1, 2, 3]
        })
        
        result = preprocessor.validate_timestamps(df)
        
        assert len(result) == 2  # Invalid timestamp dropped
        assert pd.api.types.is_datetime64_any_dtype(result['timestamp'])
    
    def test_handle_missing_values_interpolate(self):
        """Test missing value interpolation."""
        preprocessor = DataPreprocessor()
        
        df = pd.DataFrame({
            'timestamp': pd.date_range('2016-01-01', periods=10, freq='h'),
            'value': [1, np.nan, 3, np.nan, 5, 6, np.nan, 8, 9, 10]
        })
        df = df.set_index('timestamp')
        
        result = preprocessor.handle_missing_values(df, ['value'])
        
        assert result['value'].isna().sum() == 0
        # Check interpolated values are reasonable
        assert not np.isnan(result['value'].iloc[1])
        assert not np.isnan(result['value'].iloc[3])
        assert not np.isnan(result['value'].iloc[6])
    
    def test_remove_duplicates(self):
        """Test duplicate removal."""
        preprocessor = DataPreprocessor()
        
        df = pd.DataFrame({
            'timestamp': pd.date_range('2016-01-01', periods=3, freq='h'),
            'value': [1, 2, 3]
        })
        # Add duplicate
        df = pd.concat([df, df.iloc[[0]]], ignore_index=True)
        
        result = preprocessor.remove_duplicates(df)
        
        assert len(result) == 3
    
    def test_detect_invalid_readings(self):
        """Test invalid reading detection."""
        preprocessor = DataPreprocessor()
        
        df = pd.DataFrame({
            'timestamp': pd.date_range('2016-01-01', periods=5, freq='h'),
            'consumption': [100, -50, 200, 10000, 150]  # Negative and outlier
        })
        
        result = preprocessor.detect_invalid_readings(df, ['consumption'])
        
        assert 'consumption_negative_flag' in result.columns
        assert 'consumption_outlier_flag' in result.columns
        assert result['consumption_negative_flag'].sum() == 1
    
    def test_add_time_features(self):
        """Test time feature creation."""
        preprocessor = DataPreprocessor()
        
        df = pd.DataFrame({
            'timestamp': pd.date_range('2016-01-01', periods=24, freq='h'),
            'value': range(24)
        })
        
        result = preprocessor.add_time_features(df)
        
        assert 'hour' in result.columns
        assert 'day_of_week' in result.columns
        assert 'month' in result.columns
        assert 'year' in result.columns
        assert 'is_weekend' in result.columns
        assert 'hour_sin' in result.columns
        assert 'hour_cos' in result.columns
        
        # Check values
        assert result['hour'].tolist() == list(range(24))
        assert all(result['hour_sin']**2 + result['hour_cos']**2 - 1 < 0.001)
    
    def test_add_rolling_features(self):
        """Test rolling feature creation."""
        preprocessor = DataPreprocessor()
        
        df = pd.DataFrame({
            'building_id': ['A'] * 10,
            'timestamp': pd.date_range('2016-01-01', periods=10, freq='h'),
            'electricity_consumption': [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
        })
        
        result = preprocessor.add_rolling_features(df, window_hours=3)
        
        assert 'rolling_mean_3h' in result.columns
        assert 'rolling_std_3h' in result.columns
        
        # First value should be just the first consumption (min_periods=1)
        assert result['rolling_mean_3h'].iloc[0] == 10
        # Third value should be mean of first 3
        assert abs(result['rolling_mean_3h'].iloc[2] - 20) < 0.01


if __name__ == "__main__":
    pytest.main([__file__, "-v"])