"""
Pytest configuration and shared fixtures
"""

import pytest
import pandas as pd
import numpy as np
from pathlib import Path
import tempfile
import yaml


@pytest.fixture(scope="session")
def test_config():
    """Create a test configuration."""
    config = {
        'dataset': {
            'source': 'kaggle',
            'kaggle_dataset': 'claytonmiller/buildingdatagenomeproject2',
            'sample_buildings': 5,
            'random_seed': 42,
            'start_date': '2016-01-01',
            'end_date': '2017-12-31'
        },
        'preprocessing': {
            'timestamp_column': 'timestamp',
            'building_id_column': 'building_id',
            'consumption_column': 'electricity_consumption',
            'temperature_column': 'temperature',
            'missing_value_strategy': 'interpolate',
            'max_interpolation_gap': 6,
            'remove_duplicates': True,
            'validate_hourly_frequency': True,
            'min_data_coverage': 0.7
        },
        'database': {
            'path': 'test.db',
            'pool_size': 5,
            'max_overflow': 10
        },
        'anomaly_detection': {
            'contamination': 0.01,
            'n_estimators': 10,
            'random_state': 42,
            'features': ['hour', 'day_of_week', 'consumption', 'rolling_mean_24h', 'rolling_std_24h'],
            'min_readings_per_building': 100
        },
        'forecasting': {
            'forecast_horizon': 24,
            'test_size': 0.2,
            'models': ['seasonal_naive', 'moving_average', 'linear_regression'],
            'seasonal_period': 24,
            'ma_window': 24
        },
        'recommendations': {
            'overnight_hours': [0, 1, 2, 3, 4, 5],
            'weekend_days': [5, 6],
            'high_consumption_threshold': 2.0,
            'min_trend_duration': 7,
            'priority_levels': {
                'high': 'High',
                'medium': 'Medium',
                'low': 'Low'
            }
        },
        'dashboard': {
            'title': 'EnergySense – Smart Building Energy Intelligence',
            'subtitle': 'Building Energy Analytics & Optimization Platform',
            'default_date_range_days': 30,
            'chart_theme': 'plotly_white',
            'pages': [
                'Executive Overview',
                'Building Analytics',
                'Anomaly Monitoring',
                'Energy Forecasting',
                'Energy Insights',
                'Data Quality & Reports'
            ]
        },
        'reporting': {
            'formats': ['csv', 'html'],
            'output_dir': 'test_reports/',
            'include_charts': True
        },
        'logging': {
            'level': 'DEBUG',
            'format': '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            'file': 'test_logs/energysense.log'
        }
    }
    
    with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
        yaml.dump(config, f)
        config_path = f.name
    
    yield config_path
    
    # Cleanup
    Path(config_path).unlink(missing_ok=True)


@pytest.fixture
def sample_electricity_data():
    """Create sample electricity data."""
    np.random.seed(42)
    n = 1000
    dates = pd.date_range('2016-01-01', periods=n, freq='H')
    
    data = {'timestamp': dates}
    for i in range(5):
        data[f'BLDG_{i:03d}'] = np.random.normal(100 + i * 20, 15, n)
    
    return pd.DataFrame(data)


@pytest.fixture
def sample_metadata():
    """Create sample metadata."""
    return pd.DataFrame({
        'building_id': [f'BLDG_{i:03d}' for i in range(5)],
        'building_type': ['Office', 'Retail', 'Hospital', 'School', 'Hotel'],
        'primary_use': ['Office', 'Retail', 'Healthcare', 'Education', 'Lodging'],
        'gross_floor_area': [50000, 30000, 100000, 40000, 60000],
        'year_built': [2000, 1995, 2010, 1985, 2005]
    })


@pytest.fixture
def sample_weather():
    """Create sample weather data."""
    np.random.seed(42)
    n = 1000
    dates = pd.date_range('2016-01-01', periods=n, freq='H')
    
    return pd.DataFrame({
        'timestamp': dates,
        'temperature': np.random.normal(15, 10, n),
        'humidity': np.random.uniform(30, 90, n),
        'wind_speed': np.abs(np.random.normal(5, 3, n))
    })


@pytest.fixture
def sample_analytical_data():
    """Create sample analytical dataset."""
    np.random.seed(42)
    n = 5000
    
    df = pd.DataFrame({
        'building_id': np.repeat([f'BLDG_{i:03d}' for i in range(5)], 1000),
        'timestamp': pd.date_range('2016-01-01', periods=n, freq='H'),
        'electricity_consumption': np.random.normal(100, 20, n),
        'hour': np.tile(np.arange(24), n // 24 + 1)[:n],
        'day_of_week': np.tile(np.repeat(np.arange(7), 24), n // (7*24) + 1)[:n],
        'day': 1,
        'month': 1,
        'year': 2016,
        'is_weekend': 0,
        'quarter': 1,
        'rolling_mean_24h': np.random.normal(100, 5, n),
        'rolling_std_24h': np.abs(np.random.normal(10, 2, n)),
        'temperature': np.random.normal(15, 10, n),
        'building_type': np.repeat(['Office', 'Retail', 'Hospital', 'School', 'Hotel'], 1000)
    })
    
    df.loc[df['day_of_week'].isin([5, 6]), 'is_weekend'] = 1
    df['electricity_consumption'] = np.maximum(df['electricity_consumption'], 10)
    
    return df