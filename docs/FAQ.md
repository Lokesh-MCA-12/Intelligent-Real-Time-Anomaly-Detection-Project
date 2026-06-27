# Frequently Asked Questions

### Can the system run offline?
Yes, the anomaly detection models run locally. However, generating LLM-powered explanations requires an internet connection to access the Groq API.

### What models are used in the ensemble?
The ensemble combines PyTorch AutoEncoder, scikit-learn Isolation Forest, and Local Outlier Factor models.

### How are runbooks indexed?
Runbooks are converted into vector embeddings using Sentence-BERT and indexed in Qdrant.
