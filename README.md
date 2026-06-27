# 🚀 Intelligent Real-Time Anomaly Detection Platform

> **AI Engineering + Data Engineering · 4-Month Capstone · 2026**

An end-to-end production-grade platform that ingests multi-source streaming data, detects anomalies in real-time using a hybrid ML ensemble, explains every alert in plain language via an LLM-powered RAG engine, and self-heals through automated model retraining — all observable via a live Grafana dashboard.

## 📺 Demo Video
<video src="https://github.com/Lokesh-MCA-12/Intelligent-Real-Time-Anomaly-Detection-Project/raw/main/Demo%20Video-Intelligent%20Real-Time%20Anomaly%20Detection.mp4" controls width="100%"></video>

---

## 🏗️ Architecture Overview

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                    INTELLIGENT ANOMALY DETECTION PLATFORM                    │
│                                                                              │
│  DATA SOURCES          PIPELINE              INTELLIGENCE         DELIVERY  │
│  ─────────────        ──────────           ─────────────        ──────────  │
│                                                                              │
│  IoT Sensors    ─┐                         Isolation Forest ─┐              │
│  App Logs       ─┼─► Kafka ─► Flink ─► Feature Store ─► AutoEncoder ─┼─►  │
│  User Events    ─┘    │        │        (Feast+Redis)     Ensemble     │    │
│                       │        │                                        │    │
│                       ▼        ▼                                        ▼    │
│                    Delta Lake (Bronze/Silver/Gold)              LLM Explainer│
│                    MinIO S3-compatible storage               (RAG+Claude API)│
│                                                                        │    │
│  OBSERVABILITY                  MLOps                                  ▼    │
│  ─────────────                 ──────                          Grafana       │
│  Prometheus ◄── FastAPI ◄── Evidently AI ◄── Auto-Retrain     Dashboard     │
│  Grafana        Dashboard     Drift Monitor   (CI/CD)          Alerts        │
└─────────────────────────────────────────────────────────────────────────────┘
```

## 🎯 Key Metrics & Targets

| Metric | Target |
|--------|--------|
| End-to-end detection latency | **< 500ms** |
| Anomaly detection accuracy | **≥ 95%** |
| Pipeline throughput | **≥ 10,000 events/sec** |
| LLM explanation time | **≤ 3 seconds** |
| Model drift auto-retrain | **< 2 hours after detection** |

---

## 🗂️ Project Structure

```
anomaly-detection-platform/
│
├── 📁 data-pipeline/              # Module 1 — Real-Time Data Pipeline
│   ├── kafka/                     # Kafka topic configs & producers
│   │   └── producer/
│   │       └── data_simulator.py  # Synthetic IoT + log event generator
│   ├── flink/                     # Apache Flink streaming jobs
│   │   ├── streaming_job.py       # Main stream processing job
│   │   └── anomaly_enrichment.py  # Stream enrichment transforms
│   ├── lakehouse/                 # Delta Lake schema & ingestion
│   │   ├── schema.py              # Bronze/Silver/Gold table definitions
│   │   └── ingestion.py           # Kafka → Delta Lake pipeline
│   ├── airflow/                   # Orchestration DAGs
│   │   └── dags/
│   │       ├── pipeline_dag.py    # Main hourly pipeline DAG
│   │       └── quality_check_dag.py
│   └── great_expectations/        # Data quality contracts
│
├── 📁 feature-store/              # Feature Engineering Layer
│   ├── feast/                     # Feast feature definitions
│   │   ├── feature_repo.py
│   │   └── feature_store.yaml
│   └── transformations/
│       └── feature_engineering.py # Rolling stats, lag, z-score
│
├── 📁 ai-models/                  # Module 2 — Anomaly Detection Engine
│   ├── anomaly_detector/
│   │   ├── isolation_forest.py    # Isolation Forest wrapper
│   │   ├── autoencoder.py         # PyTorch AutoEncoder
│   │   ├── ensemble.py            # Hybrid ensemble combiner
│   │   ├── train.py               # Training entrypoint (CLI)
│   │   └── evaluate.py            # Evaluation & metrics
│   ├── mlflow/
│   │   └── config.py              # MLflow tracking config
│   └── api/
│       ├── main.py                # FastAPI prediction server
│       └── schemas.py             # Pydantic request/response models
│
├── 📁 llm-context-engine/         # Module 3 — LLM RAG Engine
│   ├── knowledge_base/
│   │   ├── sample_reports.json    # Historical anomaly incidents
│   │   ├── runbooks.json          # Operational runbooks
│   │   └── indexer.py             # Document → Qdrant indexer
│   ├── rag_pipeline/
│   │   ├── prompts.py             # LangChain prompt templates
│   │   ├── chain.py               # RAG retrieval chain
│   │   └── explainer.py           # High-level explanation service
│   └── evaluation/
│       ├── edd_metrics.py         # LLM output quality metrics
│       └── test_explanations.py   # Pytest test suite
│
├── 📁 mlops/                      # Module 4 — MLOps & Automation
│   ├── evidently/
│   │   ├── drift_monitor.py       # Data + model drift detection
│   │   ├── reports.py             # Report aggregation
│   │   └── reports/               # Generated drift reports (HTML/JSON)
│   ├── retraining/
│   │   ├── retrain_trigger.py     # Auto-retrain trigger service
│   │   └── retrain_job.py         # Retraining job with MLflow
│   └── ci_cd/
│       └── github_workflows/
│           ├── ci.yml             # CI pipeline (lint, test, build)
│           └── retrain.yml        # Scheduled retraining workflow
│
├── 📁 dashboard/                  # Observability & Visualization
│   ├── backend/
│   │   ├── main.py                # FastAPI dashboard API
│   │   └── metrics.py             # Prometheus metrics exporter
│   ├── grafana/
│   │   ├── dashboards/            # Grafana dashboard JSON
│   │   └── provisioning/          # Auto-provisioning config
│   └── prometheus/
│       └── prometheus.yml         # Prometheus scrape config
│
├── 📁 data/                       # Data utilities
│   └── generate_sample_data.py    # Synthetic dataset generator
│
├── 📁 notebooks/                  # Jupyter notebooks
│   └── 01_eda.ipynb               # Exploratory Data Analysis
│
├── 📁 docker/                     # Docker configs
│   ├── Dockerfile.model-server
│   └── Dockerfile.dashboard
│
├── docker-compose.yml             # Full local stack (all services)
├── requirements.txt               # Python dependencies
├── .env.example                   # Environment variable template
├── .gitignore
└── README.md                      # This file
```

---

## 🛠️ Technology Stack

| Category | Technology | Version | Purpose |
|----------|-----------|---------|---------|
| **Event Streaming** | Apache Kafka | 7.5.0 | Real-time event ingestion |
| **Stream Processing** | Apache Flink | 1.18 | Stateful stream computation |
| **CDC** | Debezium | - | Change data capture |
| **Lakehouse** | Delta Lake | 0.14 | ACID storage (Bronze/Silver/Gold) |
| **Object Storage** | MinIO | latest | S3-compatible local storage |
| **Feature Store** | Feast | 0.36 | Online + offline feature serving |
| **Online Cache** | Redis | 7 | Low-latency feature retrieval |
| **ML Framework** | PyTorch | 2.2 | AutoEncoder neural network |
| **ML Library** | scikit-learn | 1.4 | Isolation Forest |
| **Explainability** | SHAP | 0.44 | Feature importance |
| **Experiment Tracking** | MLflow | 2.10 | Model versioning & registry |
| **Vector DB** | Qdrant | latest | RAG knowledge base |
| **LLM Orchestration** | LangChain | 0.1 | RAG chain construction |
| **LLM API** | Claude API | latest | Natural language explanations |
| **Embeddings** | Sentence-BERT | 2.4 | Document embeddings |
| **Drift Detection** | Evidently AI | 0.4 | Data & model drift monitoring |
| **Orchestration** | Apache Airflow | 2.8 | Pipeline scheduling |
| **Serving** | FastAPI | 0.109 | REST API endpoints |
| **Monitoring** | Prometheus | 2.48 | Metrics collection |
| **Dashboards** | Grafana | 10.2 | Visualization & alerting |
| **Containerization** | Docker Compose | 3.9 | Local deployment |
| **CI/CD** | GitHub Actions | - | Automated testing & deployment |

---

## 🚀 Quick Start

### Prerequisites
- Docker Desktop (Windows/Mac/Linux) with at least **16 GB RAM** allocated
- Python 3.11+
- Git

### Step 1 — Clone & Configure

```bash
git clone https://github.com/yourusername/anomaly-detection-platform.git
cd anomaly-detection-platform

# Copy environment config
cp .env.example .env

# Edit .env and add your Anthropic API key (for LLM explanations)
# ANTHROPIC_API_KEY=your-key-here
```

### Step 2 — Start All Services

```bash
# Start the full stack (Kafka, Flink, MLflow, Grafana, etc.)
docker-compose up -d

# Verify all services are healthy
docker-compose ps
```

### Step 3 — Generate Sample Data

```bash
pip install -r requirements.txt

# Generate 50,000 labeled IoT sensor readings
python data/generate_sample_data.py
```

### Step 4 — Start Data Simulator

```bash
# Stream synthetic IoT + log events to Kafka
python data-pipeline/kafka/producer/data_simulator.py
```

### Step 5 — Train the Anomaly Detection Model

```bash
# Train Isolation Forest + AutoEncoder ensemble
python ai-models/anomaly_detector/train.py \
    --data-path data/sample_iot_data.csv \
    --labels-path data/sample_iot_labels.csv \
    --experiment-name anomaly-detection-v1

# View results in MLflow UI
open http://localhost:5000
```

### Step 6 — Index Knowledge Base for RAG

```bash
# Embed historical reports into Qdrant
python llm-context-engine/knowledge_base/indexer.py

# Test RAG explanation
python -c "
from llm_context_engine.rag_pipeline.explainer import AnomalyExplainer
explainer = AnomalyExplainer()
result = explainer.explain({'sensor_id': 'S-07', 'anomaly_type': 'spike', 'score': 0.92})
print(result.explanation_text)
"
```

### Step 7 — Open the Dashboards

| Service | URL | Credentials |
|---------|-----|-------------|
| **Grafana Dashboard** | http://localhost:3000 | admin / admin123 |
| **MLflow Tracking** | http://localhost:5000 | — |
| **Kafka UI** | http://localhost:8080 | — |
| **Flink UI** | http://localhost:8081 | — |
| **Airflow** | http://localhost:8082 | admin / admin123 |
| **MinIO Console** | http://localhost:9001 | minioadmin / minioadmin123 |
| **Model API** | http://localhost:8000/docs | — |
| **Dashboard API** | http://localhost:8001/docs | — |

---

## 📊 API Reference

### Model Server (Port 8000)

```bash
# Single prediction
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "sensor_id": "S-07",
    "features": {
      "temperature": 145.3,
      "pressure": 8.7,
      "vibration": 2.1,
      "rolling_mean_temp_1min": 72.4,
      "rolling_std_temp_1min": 45.2
    }
  }'

# Response
{
  "sensor_id": "S-07",
  "anomaly_score": 0.89,
  "is_anomaly": true,
  "confidence": 0.92,
  "contributing_features": ["temperature", "rolling_std_temp_1min"],
  "model_version": "v2.1.0",
  "latency_ms": 23
}
```

### Dashboard Backend (Port 8001)

```bash
# Recent anomaly alerts
GET http://localhost:8001/api/anomalies/recent

# Pipeline health
GET http://localhost:8001/api/pipeline/health

# Model & drift status
GET http://localhost:8001/api/model/status
GET http://localhost:8001/api/drift/status
```

---

## 🧪 Running Tests

```bash
# All tests with coverage
pytest --cov=. --cov-report=html -v

# Module-specific tests
pytest ai-models/ -v
pytest llm-context-engine/evaluation/ -v

# Open coverage report
open htmlcov/index.html
```

---

## 📈 Model Performance

| Metric | Isolation Forest | AutoEncoder | Hybrid Ensemble |
|--------|-----------------|-------------|-----------------|
| Precision | 0.87 | 0.91 | **0.95** |
| Recall | 0.82 | 0.88 | **0.93** |
| F1-Score | 0.84 | 0.89 | **0.94** |
| AUC-ROC | 0.91 | 0.93 | **0.97** |

---

## 🔄 MLOps Workflow

```
New Data Arrives → Feature Drift Check (Evidently)
                          │
                    Drift > 0.3? ──NO──► Continue
                          │
                         YES
                          │
                    Trigger Retraining ──► New Model Trained
                          │
                    Evaluate vs Champion
                          │
                    F1 Improvement > 2%? ──NO──► Keep Champion
                          │
                         YES
                          │
                    Promote to Production (MLflow Registry)
                          │
                    Update Serving Endpoint
```

---

## 🏆 Career Impact

This project demonstrates mastery of:

| Skill Area | Technologies |
|-----------|-------------|
| **Real-Time Data Engineering** | Kafka, Flink, Delta Lake, Airflow |
| **Applied ML / Deep Learning** | PyTorch, scikit-learn, SHAP |
| **LLM Integration & RAG** | LangChain, Claude API, Qdrant |
| **MLOps & Model Lifecycle** | MLflow, Evidently AI, auto-retraining |
| **Production Deployment** | Docker, Kubernetes-ready, GitHub Actions |
| **Observability** | Grafana, Prometheus, structured logging |

**Target Roles**: Senior Data Engineer · ML Engineer · MLOps Engineer · AI/LLM Engineer · Data Platform Engineer

---

## 📅 Development Timeline

| Month | Focus | Key Deliverable |
|-------|-------|----------------|
| **Month 1** | Foundation & Data Pipeline | End-to-end streaming: sources → Kafka → Flink → Delta Lake |
| **Month 2** | Feature Store & ML Models | Live REST API serving anomaly scores with MLflow tracking |
| **Month 3** | LLM Context Engine & RAG | Every alert explained in plain language (≥80% expert score) |
| **Month 4** | MLOps, Dashboard & Deploy | Self-healing platform with Grafana dashboard |

---

## 🤝 Contributing

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'feat: add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

---

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.

---

*Built with ❤️ as a 2026 AI + Data Engineering Capstone Project*
