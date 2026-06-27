# Database and Storage Schema

## Data Architecture
The platform utilizes file-based storage, caching layers, and vector databases instead of relational tables:

### 1. Vector Database (Qdrant)
- **Collection**: `operational_runbooks`
- **Embeddings**: Sentence-BERT (384 dimensions)
- **Schema**:
  - `id`: UUID
  - `vector`: Array[Float](384)
  - `payload`: `{ "title": "...", "content": "...", "incident_type": "..." }`

### 2. Feature Caching (Feast Feature Store)
- Redis is used as the online feature store.
- **Key Schema**: `entity:sensor_id` -> `{ "temperature": 12.3, "vibration": 1.2 }`

### 3. Alerts Storage
- Bounded logs are saved locally in [data/alerts.jsonl](file:///l:/Projects/Project/Intelligent%20Real-Time%20Anomaly%20Detection/data/alerts.jsonl).
