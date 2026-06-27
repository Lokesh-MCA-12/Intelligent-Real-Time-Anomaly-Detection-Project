# Installation Guide

## Local Installation

1. Clone the repository and navigate to the directory:
   ```bash
   git clone <repo-url>
   cd anomaly-detection-platform
   ```

2. Create a virtual environment and activate it:
   ```bash
   python -m venv venv
   # On Windows
   venv\Scripts\activate
   # On Linux/macOS
   source venv/bin/activate
   ```

3. Install required packages:
   ```bash
   pip install -r requirements.txt
   ```

4. Configure the environment variables:
   ```bash
   cp .env.example .env
   ```
   - Open `.env` and add your `GROQ_API_KEY`.

5. Initialize the database and models:
   ```bash
   python run_training.py
   ```

6. Start the platform:
   ```bash
   python start_platform.py
   ```
   - Dashboard: `http://localhost:8501`
   - API Docs: `http://localhost:8002/docs`
