# Testing Strategy

## Unit and Integration Tests
The project features an automated test suite driven by `pytest`:
- File path: [llm_context_engine/evaluation/test_explanations.py](file:///l:/Projects/Project/Intelligent%20Real-Time%20Anomaly%20Detection/llm_context_engine/evaluation/test_explanations.py)

### Running the Test Suite
Ensure the virtual environment is active, then run:
```bash
pytest -v
```

To test only the RAG explainer module:
```bash
pytest llm_context_engine/evaluation/ -v
```
