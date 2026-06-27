# API Route Catalog

## Base URL
`http://localhost:8002`

## Endpoints

### 1. Model Inference
*   **POST** `/predict`
    - **Body**:
      ```json
      {
        "sensor_id": "S-01",
        "features": {
          "temperature": 85.0,
          "pressure": 12.5,
          "vibration": 0.5
        }
      }
      ```
    - **Response**: Anomaly score, classification, and confidence level.

*   **POST** `/predict/batch`
    - **Body**: List of prediction payloads.

### 2. Explainer Engine
*   **POST** `/explain`
    - **Body**: Anomaly metadata payload.
    - **Response**: HTML and text explanations.
