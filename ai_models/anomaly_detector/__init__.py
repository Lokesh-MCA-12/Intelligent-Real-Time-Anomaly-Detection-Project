"""
Lightweight Anomaly Detector Module
====================================
Scikit-learn only ensemble for anomaly detection.
No PyTorch dependency.
"""

from .ensemble import HybridAnomalyDetector
from .isolation_forest import IsolationForestDetector

__all__ = ["HybridAnomalyDetector", "IsolationForestDetector"]
