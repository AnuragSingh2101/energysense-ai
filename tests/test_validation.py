"""
Tests for Validation Module
"""

import pytest
import pandas as pd
import numpy as np
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).parent.parent / "src"))

from src.validation import DataValidator


class TestValidation:
    """Test cases for DataValidator class."""
    
    @pytest.fixture
    def validator(self, test_config):
        """Create validator with test config."""
        return DataValidator(test_config)
    
    @pytest.fixture
    def raw_electricity_data(self):
        """Create raw electricity data (wide format)."""
        np.random.seed(42)
        n = 100
        dates = pd.date_range('2016-01-01', periods=n, freq='h')
        
        data = {'timestamp': dates}
        for i in range(5):
            data[f'BLDG_{i:03d}'] = np.random.normal(100 + i * 20, 15, n)
        
        return pd.DataFrame(data)
    
    @pytest.fixture
    def metadata(self):
        """Create metadata."""
        return pd.DataFrame({
            'building_id': [f'BLDG_{i:03d}' for i in range(5)],
            'building_type': ['Office', 'Retail', 'Hospital', 'School', 'Hotel'],
            'gross_floor_area': [50000, 30000, 100000, 40000, 60000]
        })
    
    @pytest.fixture
    def weather_data(self):
        """Create weather data."""
        np.random.seed(42)
        n = 100
        dates = pd.date_range('2016-01-01', periods=n, freq='h')
        
        return pd.DataFrame({
            'timestamp': dates,
            'temperature': np.random.normal(15, 10, n),
            'humidity': np.random.uniform(30, 90, n)
        })
    
    def test_validate_raw_electricity(self, validator, raw_electricity_data):
        """Test raw electricity validation."""
        result = validator.validate_raw_electricity(raw_electricity_data)
        
        assert result['passed'] == True
        assert 'checks' in result
        assert result['checks']['row_count'] == 100
        assert result['checks']['building_count'] == 5
    
    def test_validate_raw_electricity_missing_timestamp(self, validator):
        """Test validation fails without timestamp column."""
        df = pd.DataFrame({'value': [1, 2, 3]})
        result = validator.validate_raw_electricity(df)
        
        assert result['passed'] == False
        assert any('timestamp' in e for e in result['errors'])
    
    def test_validate_metadata(self, validator, metadata):
        """Test metadata validation."""
        result = validator.validate_metadata(metadata)
        
        assert result['passed'] == True
        assert result['checks']['building_count'] == 5
        assert 'building_type_column' in result['checks']
    
    def test_validate_metadata_missing_building_id(self, validator):
        """Test validation fails without building_id."""
        df = pd.DataFrame({'name': ['A', 'B']})
        result = validator.validate_metadata(df)
        
        assert result['passed'] == False
        assert any('building_id' in e for e in result['errors'])
    
    def test_validate_weather(self, validator, weather_data):
        """Test weather validation."""
        result = validator.validate_weather(weather_data)
        
        assert result['passed'] == True
        assert 'temperature_columns' in result['checks']
    
    def test_validate_processed_data(self, validator):
        """Test processed data validation."""
        np.random.seed(42)
        n = 500
        
        df = pd.DataFrame({
            'timestamp': pd.date_range('2016-01-01', periods=n, freq='h'),
            'building_id': np.repeat(['BLDG_001', 'BLDG_002'], 250),
            'electricity_consumption': np.random.normal(100, 20, n),
            'hour': np.tile(np.arange(24), n // 24 + 1)[:n],
            'day_of_week': np.tile(np.repeat(np.arange(7), 24), n // (7*24) + 1)[:n],
            'month': 1,
            'year': 2016,
            'is_weekend': 0,
            'quarter': 1,
            'rolling_mean_24h': np.random.normal(100, 5, n),
            'rolling_std_24h': np.abs(np.random.normal(10, 2, n)),
            'temperature': np.random.normal(15, 10, n),
            'building_type': np.repeat(['Office', 'Retail'], 250)
        })
        df.loc[df['day_of_week'].isin([5, 6]), 'is_weekend'] = 1
        
        result = validator.validate_processed_data(df)
        
        assert result['passed'] == True
        assert result['checks']['no_duplicates'] == True
        assert 'consumption_stats' in result['checks']
        assert result['checks']['buildings'] == 2
    
    def test_validate_processed_data_duplicates(self, validator):
        """Test validation catches duplicates."""
        df = pd.DataFrame({
            'timestamp': ['2016-01-01 00:00:00'] * 2,
            'building_id': ['BLDG_001'] * 2,
            'electricity_consumption': [100, 150],
            'hour': [0, 0],
            'day_of_week': [4, 4],
            'month': [1, 1],
            'year': [2016, 2016],
            'is_weekend': [0, 0],
            'quarter': [1, 1]
        })
        
        result = validator.validate_processed_data(df)
        
        assert result['passed'] == False
        assert any('duplicate' in e.lower() for e in result['errors'])
    
    def test_validate_anomaly_results(self, validator):
        """Test anomaly results validation."""
        df = pd.DataFrame({
            'anomaly_score': np.random.normal(0, 1, 100),
            'is_anomaly': [0] * 95 + [1] * 5
        })
        
        result = validator.validate_anomaly_results(df)
        
        assert result['passed'] == True
        assert result['checks']['anomaly_count'] == 5
        assert result['checks']['anomaly_percentage'] == 5.0
    
    def test_validate_forecast_results(self, validator):
        """Test forecast results validation."""
        np.random.seed(42)
        n = 100
        actual = np.random.normal(100, 20, n)
        predicted = actual + np.random.normal(0, 5, n)
        
        df = pd.DataFrame({
            'actual': actual,
            'predicted': predicted
        })
        
        result = validator.validate_forecast_results(df)
        
        assert result['passed'] == True
        assert 'mae' in result['checks']
        assert 'rmse' in result['checks']
        assert result['checks']['mae'] >= 0
        assert result['checks']['rmse'] >= 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])