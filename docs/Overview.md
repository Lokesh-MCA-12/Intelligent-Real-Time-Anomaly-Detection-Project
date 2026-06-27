# Project Overview

## Project Name
Intelligent Real-Time Anomaly Detection Platform

## Purpose
The platform processes high-velocity sensor feeds from factory machinery, cloud servers, or IoT devices to detect mechanical failures or digital anomalies. By providing explanations of the root causes of alerts in plain language, it enables maintenance engineers to troubleshoot incidents quickly, reducing downtime and preventing equipment damage.

## Business Value
Unscheduled downtime in manufacturing or IT systems can cost millions.
- **Problem**: Traditional rule-based threshold warnings generate too many false positives and do not explain *why* an alert was triggered.
- **Solution**: A hybrid Machine Learning ensemble flags anomalies, and an LLM explainer cross-references runbooks to generate human-readable explanations within seconds.

## Scope
- Real-time sensor stream ingestion.
- Hybrid Isolation Forest + AutoEncoder scoring.
- Automated data drift checking and retraining loops.
- Explainer pipeline leveraging Groq API.
- Dashboard with live charting.

## Current Limitations
- Streaming simulations are configured locally; deploying on distributed clusters requires manual configuration of Kafka brokers and Flink task managers.
- Groq/LLaMA explanations require an active internet connection to access the API.
