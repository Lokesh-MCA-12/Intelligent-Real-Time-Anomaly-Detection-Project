# Troubleshooting Guide

### 1. Issue: "GROQ_API_KEY not found" warnings
- **Cause**: The API key is missing from your configuration.
- **Solution**: Add your key to the `GROQ_API_KEY` variable in the `.env` file.

### 2. Issue: Model files are missing
- **Cause**: The initial training step was skipped.
- **Solution**: Run `python run_training.py` to train and save the model files.

### 3. Issue: Port conflicts on 8501 or 8002
- **Cause**: Another service is already using these ports.
- **Solution**: Change the port configurations in your `.env` file.
