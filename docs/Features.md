# System Features and Capabilities

## Core Modules

### 1. Hybrid Anomaly Detector Ensemble
- **Isolation Forest**: Identifies global outliers by isolating features.
- **AutoEncoder (PyTorch)**: A neural network that learns normal data distributions and flags anomalies based on high reconstruction error values.
- **Local Outlier Factor (LOF)**: Detects anomalies based on local density deviations.
- **Meta-Combiner**: Combines scores into a single confidence value.

### 2. LLM RAG Explainer Engine
- Embeds operational manuals and runbooks into Qdrant.
- Retrieves context for detected anomalies and uses Groq's LLaMA 3.3-70b model to write clear troubleshooting instructions.

### 3. Automated MLOps Pipeline
- **Drift Monitoring**: Uses Evidently AI to check for data and feature drift.
- **Self-Healing Retraining**: Automatically triggers retraining when drift levels cross configured thresholds.

### 4. Interactive Streamlit Dashboard
- Displays real-time charts of active sensor streams, anomaly alerts, model health, and data quality metrics.
