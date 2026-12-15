#!/usr/bin/env python
"""
Data Download Script for EnergySense

Downloads the BDG2 dataset from Kaggle or provides manual download instructions.
"""

import sys
import logging
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from src.data_loader import DataLoader

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def main():
    """Main function to download and verify dataset."""
    print("=" * 60)
    print("EnergySense - BDG2 Dataset Download")
    print("=" * 60)
    
    loader = DataLoader()
    
    # Check existing files
    print("\n🔍 Checking for existing data...")
    exists = loader.check_dataset_exists()
    
    if exists.get('electricity', False):
        print("✓ Electricity data already exists")
        print("\n📊 Inspecting existing files...")
        inspection = loader.inspect_raw_files()
        for key, info in inspection.items():
            if 'error' not in info and 'status' not in info:
                print(f"  {key}: {info['shape'][0]:,} rows × {info['shape'][1]} cols, {info['memory_mb']:.1f} MB")
        
        response = input("\n❓ Re-download anyway? (y/N): ").strip().lower()
        if response != 'y':
            print("✅ Using existing data. Run prepare_data.py next.")
            return
    
    # Attempt download
    print("\n📥 Attempting to download from Kaggle...")
    print("   Dataset: claytonmiller/buildingdatagenomeproject2")
    print("   Note: Requires Kaggle API credentials (kaggle.json)")
    
    success = loader.download_from_kaggle()
    
    if success:
        print("✅ Download successful!")
        print("\n📦 Extracting archives...")
        loader.extract_archives()
        
        print("\n🔍 Verifying downloaded files...")
        exists = loader.check_dataset_exists()
        inspection = loader.inspect_raw_files()
        
        for key, info in inspection.items():
            if 'error' not in info and 'status' not in info:
                print(f"  ✓ {key}: {info['shape'][0]:,} rows × {info['shape'][1]} cols")
            elif 'status' in info:
                print(f"  ⚠ {key}: {info['status']}")
            else:
                print(f"  ✗ {key}: {info.get('error', 'Unknown error')}")
        
        print("\n✅ Download complete! Run prepare_data.py next.")
    else:
        print("\n❌ Automatic download failed.")
        print("\n📋 Manual Download Instructions:")
        print("   1. Go to: https://www.kaggle.com/datasets/claytonmiller/buildingdatagenomeproject2")
        print("   2. Click 'Download' (requires Kaggle account)")
        print("   3. Place downloaded files in: data/raw/")
        print("   4. Expected files:")
        for key, filename in loader.expected_files.items():
            print(f"      - {filename}")
        print("   5. If files are in a ZIP, extract them to data/raw/")
        print("\n   Alternative sources:")
        print("   - Zenodo: https://zenodo.org/records/3887306")
        print("   - GitHub: https://github.com/buds-lab/building-data-genome-project-2")
        
        sys.exit(1)


if __name__ == "__main__":
    main()