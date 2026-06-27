# 🚀 Intelligent Real-Time Anomaly Detection Platform

![System Preview](../Demo%20Video-Intelligent%20Real-Time%20Anomaly%20Detection.mp4)

An end-to-end, production-grade AI platform that ingests multi-source streaming sensor telemetry, detects system anomalies in real-time using a hybrid ML ensemble, and explains incident causes in plain language using a RAG-backed Groq/LLaMA explainer engine.

## 📖 Documentation Catalog
* [Overview](Overview.md)
* [Features](Features.md)
* [Project Structure](Project-Structure.md)
* [Requirements](Requirements.md)
* [Installation](Installation.md)
* [Run Guide](Run-Guide.md)
* [Architecture](Architecture.md)
* [Database](Database.md)
* [API](API.md)
* [Security](Security.md)
* [Deployment](Deployment.md)
* [Testing](Testing.md)
* [Performance](Performance.md)
* [Troubleshooting](Troubleshooting.md)
* [FAQ](FAQ.md)
* [Future Improvements](Future-Improvements.md)
* [License](License.md)
* [Contributing](Contributing.md)
* [Changelog](Changelog.md)
* [Code Quality Report](Code-Quality-Report.md)
* [Security Audit](Security-Audit.md)
* [Performance Analysis](Performance-Analysis.md)
* [Scalability Analysis](Scalability-Analysis.md)

## 🛠 Tech Stack Overview
* **ML/AI Core**: Python 3.11, PyTorch (AutoEncoder), scikit-learn (Isolation Forest & Local Outlier Factor)
* **LLM RAG Explainer**: Groq LLaMA-3.3-70b, Qdrant Vector DB, LangChain, Sentence-BERT Embeddings
* **Backend API Server**: FastAPI (Uvicorn), Pydantic v2
* **Streaming & Pipelines**: Feast (Feature Store), Redis (Online feature caching), Apache Kafka & Apache Flink (Streaming simulation), Evidently AI (Drift tracking)
* **Scheduler**: APScheduler
* **Observability Dashboard**: Streamlit web dashboard, Prometheus exporter, Grafana dashboards
