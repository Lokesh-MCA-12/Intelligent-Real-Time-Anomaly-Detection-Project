# Deployment Guide

## Production Checklist
- [ ] Set your `GROQ_API_KEY` in the environment.
- [ ] Enable firewall rules to restrict access to ports `8002` and `8501`.
- [ ] Set up log rotation for `alerts.jsonl` files.
- [ ] Configure database backups for Qdrant.

## Docker Deployment
1. Build the Docker images:
   ```bash
   docker-compose build
   ```

2. Start the services:
   ```bash
   docker-compose up -d
   ```

3. Verify service health:
   ```bash
   docker-compose ps
   ```
