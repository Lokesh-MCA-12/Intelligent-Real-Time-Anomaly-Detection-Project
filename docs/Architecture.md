# Architecture & Data Flow

## System Design
The platform uses a decoupled architecture to process data streams, run inference, and generate explanations:

```mermaid
graph TD
    Sim[Telemetry Simulator] -->|JSON Stream| Kafka[Kafka Ingestion]
    Kafka -->|Flink Job| FE[Feature Engineering Store]
    FE -->|Input Vector| Model[Hybrid Inference Engine]
    Model -->|Anomaly Flag| FastAPI[FastAPI Server]
    FastAPI -->|Incident Metadata| RAG[RAG Explainer Engine]
    RAG -->|Query| Qdrant[(Qdrant Vector DB)]
    Qdrant -->|Context| LLM[Groq LLaMA Model]
    LLM -->|Incident Report| UI[Streamlit Dashboard]
```

## Operational Data Flow
1. **Data Ingestion**: The simulator generates sensor readings and streams them to Kafka.
2. **Feature Engineering**: Features (rolling averages, standard deviations) are computed and cached in Redis.
3. **Inference**: The model server processes feature vectors and generates anomaly scores.
4. **Explanation**: If an anomaly is detected, the RAG engine queries Qdrant for context and generates an incident report via the Groq API.
