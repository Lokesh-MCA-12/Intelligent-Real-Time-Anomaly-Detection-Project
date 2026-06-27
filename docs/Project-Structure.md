# Project Structure

```
anomaly-detection-platform/
├── ai_models/                     # Anomaly Detection Engines
│   ├── anomaly_detector/           # Model definitions
│   │   ├── autoencoder.py          # PyTorch AutoEncoder
│   │   ├── ensemble.py             # Hybrid ensemble combiner
│   │   ├── isolation_forest.py     # Isolation Forest wrapper
│   │   └── train.py                # Model training script
│   └── api/                        # FastAPI Inference Server
│       ├── main.py                 # FastAPI endpoints
│       └── schemas.py              # Pydantic schemas
├── data_pipeline/                 # Real-time Ingestion Layer
│   ├── kafka/                      # Kafka producers & simulator
│   └── streaming/                  # Stream transformation files
├── feature_store/                 # Feature Store Engineering
│   ├── feast/                      # Feast configuration
│   └── transformations/            # Feature transforms
├── llm_context_engine/            # LLM RAG Explainer
│   ├── knowledge_base/             # Incident indexes & runbooks
│   └── rag_pipeline/               # Retrieval chains
├── mlops/                         # Drift Monitoring & Retraining
│   ├── evidently/                  # Drift reports
│   └── retraining/                 # Retraining workflows
├── dashboard/                     # Visualization Interface
│   ├── backend/                    # Dashboard API
│   └── streamlit_app.py            # Streamlit dashboard
├── config.py                      # Application configuration
├── start_platform.py              # Platform launcher
├── requirements.txt               # Requirements
└── README.md
```

## Major Directories & Responsibilities
- **ai_models**: Manages model training, evaluation, and FastAPI endpoints.
- **llm_context_engine**: Handles document indexing and LLM prompt generation.
- **data_pipeline**: Manages streaming data simulations.
