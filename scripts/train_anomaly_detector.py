#!/usr/bin/env python
"""
Phase 3: Train Anomaly Detector for EnergySense AI

Trains the Isolation Forest model using actual processed BDG2 data.
Saves model artifacts under artifacts/anomaly_detection/.
Uses chronological data (no random time-series split needed for unsupervised).

Usage:
    python scripts/train_anomaly_detector.py
"""

import sys
import os
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.anomaly_detection import train_all_models

# Default: train on all available buildings from the BDG2 dataset
DEFAULT_IF_CONTAMINATION = 0.01  # 1% expected anomaly rate
DEFAULT_OUTPUT_DIR = "artifacts/anomaly_detection"


def main():
    """Main entry point for training the anomaly detector."""
    print("=" * 60)
    print("ENERGYSENSE AI - Train Anomaly Detector (Phase 3)")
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
        print("   Or run: python scripts/download_data.py && python scripts/prepare_data.py")
        return 1

    # Train the anomaly detection model
    print("Training on database: " + str(db_path))
    print("Contamination parameter: " + str(DEFAULT_IF_CONTAMINATION) + " expected anomalies")
    print("Output directory: " + str(output_dir.resolve()))
    print()

    try:
        artifact_info = train_all_models(
            db_path=str(db_path),
            if_contamination=DEFAULT_IF_CONTAMINATION,
            output_dir=str(output_dir),
        )

        # Print summary
        print("Training complete!")
        print()
        print("Model artifacts saved:")
        print("  - Model: " + artifact_info['model_path'])
        print("  - Features: " + artifact_info['feature_names_path'])
        print("  - Config: " + artifact_info['config_path'])
        print()
        print("Training metadata:")
        print("  - Buildings trained: " + ", ".join(artifact_info['buildings_trained']))
        print("  - Training records: " + str(artifact_info['training_records']) + ",")
        print("  - Data coverage: " + artifact_info['data_coverage']['start'] + " to "
              + artifact_info['data_coverage']['end'])
        print("  - Buildings: " + str(artifact_info['data_coverage']['buildings']))
        print()
        print("Next step: python scripts/detect_anomalies.py")
        return 0

    except Exception as e:
        print("ERROR during training: " + str(e))
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())