"""
Tests for Database Module
"""

import pytest
import pandas as pd
import numpy as np
from pathlib import Path
import tempfile
import sys

sys.path.append(str(Path(__file__).parent.parent / "src"))

from src.database import DatabaseManager


class TestDatabase:
    """Test cases for DatabaseManager class."""
    
    @pytest.fixture
    def temp_db(self):
        """Create a temporary database for testing."""
        with tempfile.NamedTemporaryFile(suffix='.db', delete=False) as f:
            db_path = f.name
        
        # Create config with temp path
        import yaml
        config = {
            'database': {'path': db_path, 'pool_size': 5, 'max_overflow': 10},
            'preprocessing': {
                'timestamp_column': 'timestamp',
                'building_id_column': 'building_id',
                'consumption_column': 'electricity_consumption',
                'temperature_column': 'temperature'
            }
        }
        
        config_path = Path(db_path).with_suffix('.yaml')
        with open(config_path, 'w') as f:
            yaml.dump(config, f)
        
        db = DatabaseManager(str(config_path))
        db.initialize_schema()
        
        yield db
        
        # Cleanup
        db.close()
        Path(db_path).unlink(missing_ok=True)
        config_path.unlink(missing_ok=True)
    
    def test_initialize_schema(self, temp_db):
        """Test schema creation."""
        tables = temp_db.check_tables_exist()
        assert all(tables.values())
    
    def test_insert_buildings(self, temp_db):
        """Test building insertion."""
        df = pd.DataFrame({
            'building_id': ['BLDG_001', 'BLDG_002'],
            'building_type': ['Office', 'Retail'],
            'gross_floor_area': [50000, 30000]
        })
        
        n = temp_db.insert_buildings(df)
        assert n == 2
        
        # Verify
        with temp_db.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT COUNT(*) FROM buildings")
            count = cursor.fetchone()[0]
            assert count == 2
    
    def test_insert_energy_readings(self, temp_db):
        """Test energy readings insertion."""
        df = pd.DataFrame({
            'building_id': ['BLDG_001'] * 3,
            'timestamp': pd.date_range('2016-01-01', periods=3, freq='h'),
            'electricity_consumption': [100, 150, 120],
            'hour': [0, 1, 2],
            'day': [1, 1, 1],
            'day_of_week': [4, 4, 4],
            'month': [1, 1, 1],
            'year': [2016, 2016, 2016],
            'is_weekend': [0, 0, 0],
            'quarter': [1, 1, 1]
        })
        
        n = temp_db.insert_energy_readings(df)
        assert n == 3
    
    def test_get_total_consumption(self, temp_db):
        """Test total consumption query."""
        # Insert test data
        df = pd.DataFrame({
            'building_id': ['BLDG_001'] * 3,
            'timestamp': pd.date_range('2016-01-01', periods=3, freq='h'),
            'electricity_consumption': [100, 150, 120],
            'hour': [0, 1, 2],
            'day': [1, 1, 1],
            'day_of_week': [4, 4, 4],
            'month': [1, 1, 1],
            'year': [2016, 2016, 2016],
            'is_weekend': [0, 0, 0],
            'quarter': [1, 1, 1]
        })
        temp_db.insert_energy_readings(df)
        
        total = temp_db.get_total_consumption()
        assert total == 370
    
    def test_get_building_consumption(self, temp_db):
        """Test building consumption query."""
        df = pd.DataFrame({
            'building_id': ['BLDG_001', 'BLDG_001', 'BLDG_002'],
            'timestamp': pd.date_range('2016-01-01', periods=3, freq='h'),
            'electricity_consumption': [100, 150, 200],
            'hour': [0, 1, 2],
            'day': [1, 1, 1],
            'day_of_week': [4, 4, 4],
            'month': [1, 1, 1],
            'year': [2016, 2016, 2016],
            'is_weekend': [0, 0, 0],
            'quarter': [1, 1, 1]
        })
        temp_db.insert_energy_readings(df)
        
        result = temp_db.get_building_consumption()
        assert len(result) == 2
        # Both buildings have same total (450), order may vary
        assert set(result['building_id'].tolist()) == {'BLDG_001', 'BLDG_002'}
    
    def test_get_hourly_profile(self, temp_db):
        """Test hourly profile query."""
        df = pd.DataFrame({
            'building_id': ['BLDG_001'] * 24,
            'timestamp': pd.date_range('2016-01-01', periods=24, freq='h'),
            'electricity_consumption': list(range(100, 124)),
            'hour': list(range(24)),
            'day': [1] * 24,
            'day_of_week': [4] * 24,
            'month': [1] * 24,
            'year': [2016] * 24,
            'is_weekend': [0] * 24,
            'quarter': [1] * 24
        })
        temp_db.insert_energy_readings(df)
        
        result = temp_db.get_hourly_profile()
        assert len(result) == 24
        assert list(result['hour']) == list(range(24))


if __name__ == "__main__":
    pytest.main([__file__, "-v"])