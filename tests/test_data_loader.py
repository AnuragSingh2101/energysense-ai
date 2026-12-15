"""
Tests for Data Loader Module
"""

import pytest
import pandas as pd
import numpy as np
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).parent.parent / "src"))

from src.data_loader import DataLoader


class TestDataLoader:
    """Test cases for DataLoader class."""
    
    def test_init(self):
        """Test DataLoader initialization."""
        loader = DataLoader()
        assert loader.config is not None
        assert 'dataset' in loader.config
        assert 'preprocessing' in loader.config
    
    def test_check_dataset_exists(self):
        """Test dataset existence check."""
        loader = DataLoader()
        exists = loader.check_dataset_exists()
        assert isinstance(exists, dict)
        assert 'electricity' in exists
    
    def test_select_sample_buildings(self):
        """Test building selection logic."""
        loader = DataLoader()
        
        # Create mock data
        np.random.seed(42)
        dates = pd.date_range('2016-01-01', periods=100, freq='h')
        buildings = [f'BLDG_{i:03d}' for i in range(10)]
        
        electricity_data = {'timestamp': dates}
        for b in buildings:
            electricity_data[b] = np.random.rand(100) * 100
        electricity_df = pd.DataFrame(electricity_data)
        
        metadata_df = pd.DataFrame({'building_id': buildings})
        
        selected = loader.select_sample_buildings(electricity_df, metadata_df)
        
        assert len(selected) == min(loader.dataset_config['sample_buildings'], len(buildings))
        assert all(b in buildings for b in selected)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])