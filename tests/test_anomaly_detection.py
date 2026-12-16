"""
Tests for Anomaly Detection Module
"""
import sys
from pathlib import Path

import pytest
import pandas as pd
import numpy as np

sys.path.append(str(Path(__file__).parent.parent / "src"))

from src.anomaly_detection import AnomalyDetector