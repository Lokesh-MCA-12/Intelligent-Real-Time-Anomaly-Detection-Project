"""
verify_lightweight.py
=====================
Verification script for the Lightweight Anomaly Detection Platform.
Tests all core components and reports any issues.

Usage:
    python verify_lightweight.py
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent))


def check_import(module_name: str, description: str) -> bool:
    """Check if a module can be imported."""
    try:
        importlib.import_module(module_name)
        print(f"  ✅ {description}: OK")
        return True
    except ImportError as e:
        print(f"  ❌ {description}: FAILED - {e}")
        return False
    except Exception as e:
        print(f"  ⚠️  {description}: ERROR - {e}")
        return False


def check_file_exists(path: str, description: str) -> bool:
    """Check if a file exists."""
    if Path(path).exists():
        print(f"  ✅ {description}: EXISTS")
        return True
    else:
        print(f"  ❌ {description}: MISSING")
        return False


def main():
    """Run all verification checks."""
    print("=" * 70)
    print("  Lightweight Anomaly Detection Platform - Verification")
    print("=" * 70)
    
    all_passed = True
    
    # 1. Check core dependencies
    print("\n📦 Checking Core Dependencies...")
    deps = [
        ("fastapi", "FastAPI"),
        ("uvicorn", "Uvicorn"),
        ("pydantic", "Pydantic"),
        ("sklearn", "Scikit-learn"),
        ("numpy", "NumPy"),
        ("pandas", "Pandas"),
        ("scipy", "SciPy"),
        ("joblib", "Joblib"),
        ("httpx", "HTTPX"),
        ("apscheduler", "APScheduler"),
    ]
    for module, desc in deps:
        if not check_import(module, desc):
            all_passed = False
    
    # 2. Check project files
    print("\n📁 Checking Project Files...")
    files = [
        ("config.py", "Configuration"),
        ("main.py", "Main Entry Point"),
        ("requirements.txt", "Requirements"),
        ("ai_models/api/main.py", "API Server"),
        ("ai_models/api/schemas.py", "API Schemas"),
        ("ai_models/anomaly_detector/ensemble.py", "Ensemble Detector"),
        ("data_pipeline/streaming/lightweight_stream.py", "Lightweight Streaming"),
        ("feature_store/lightweight_feature_store.py", "Feature Store"),
        ("llm_context_engine/lightweight_explainer.py", "LLM Explainer"),
        ("scheduler/lightweight_scheduler.py", "Scheduler"),
        ("dashboard/streamlit_app.py", "Streamlit Dashboard"),
        ("data_quality/lightweight_quality.py", "Data Quality"),
        ("mlops/drift/lightweight_drift.py", "Drift Detection"),
        ("docker-compose.lightweight.yml", "Docker Compose"),
        ("docker/Dockerfile.lightweight", "Dockerfile"),
    ]
    for path, desc in files:
        if not check_file_exists(path, desc):
            all_passed = False
    
    # 3. Check custom modules
    print("\n🔧 Checking Custom Modules...")
    custom_modules = [
        ("config", "Configuration Module"),
        ("ai_models.anomaly_detector.ensemble", "Ensemble Module"),
        ("ai_models.api.main", "API Module"),
        ("data_pipeline.streaming.lightweight_stream", "Streaming Module"),
        ("feature_store.lightweight_feature_store", "Feature Store Module"),
        ("scheduler.lightweight_scheduler", "Scheduler Module"),
        ("data_quality.lightweight_quality", "Data Quality Module"),
        ("mlops.drift.lightweight_drift", "Drift Detection Module"),
    ]
    for module, desc in custom_modules:
        if not check_import(module, desc):
            all_passed = False
    
    # 4. Test basic functionality
    print("\n🧪 Testing Basic Functionality...")
    try:
        from config import config
        print(f"  ✅ Config loaded: API port={config.api_port}")
    except Exception as e:
        print(f"  ❌ Config test failed: {e}")
        all_passed = False
    
    try:
        from data_pipeline.streaming.lightweight_stream import get_stream
        stream = get_stream()
        stream.publish("test", "key1", {"value": 42})
        msgs = stream.peek("test")
        print(f"  ✅ Streaming test: {len(msgs)} messages")
    except Exception as e:
        print(f"  ❌ Streaming test failed: {e}")
        all_passed = False
    
    try:
        import numpy as np
        from ai_models.anomaly_detector.ensemble import HybridAnomalyDetector
        
        # Generate test data
        np.random.seed(42)
        X_normal = np.random.randn(100, 8).astype(np.float32)
        X_test = np.vstack([np.random.randn(50, 8), np.random.randn(10, 8) + 3])
        
        # Train detector
        detector = HybridAnomalyDetector()
        detector.fit(X_normal, feature_names=[f"feat_{i}" for i in range(8)])
        
        # Test prediction
        proba = detector.predict_proba(X_test)
        labels = detector.predict(X_test)
        
        print(f"  ✅ Detector test: {len(proba)} predictions, {labels.sum()} anomalies")
    except Exception as e:
        print(f"  ❌ Detector test failed: {e}")
        all_passed = False
    
    # Summary
    print("\n" + "=" * 70)
    if all_passed:
        print("✅ All checks passed! The lightweight stack is ready.")
        print("\n🚀 To run the platform:")
        print("   1. Install dependencies: pip install -r requirements.txt")
        print("   2. Start API server: python main.py --mode api")
        print("   3. Start scheduler: python main.py --mode scheduler")
        print("   4. Start simulator: python main.py --mode simulator")
        print("   5. Open dashboard: streamlit run dashboard/streamlit_app.py")
    else:
        print("❌ Some checks failed. Please review the errors above.")
    print("=" * 70)
    
    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
