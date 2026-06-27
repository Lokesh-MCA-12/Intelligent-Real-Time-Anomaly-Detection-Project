# Performance Optimization

## Core Enhancements
- **Asynchronous HTTP Client**: The API server uses `httpx.AsyncClient` to handle concurrent requests to the Groq API without blocking threads.
- **Ensemble Model Inference**: Baseline models (Isolation Forest, LOF) use optimized NumPy array operations, keeping inference times under 15ms.
- **Lightweight Embeddings**: Uses Sentence-BERT model files locally to optimize text embedding calculations.
