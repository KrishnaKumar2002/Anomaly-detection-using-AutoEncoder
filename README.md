# Generic Time Series Anomaly Detection Platform

This repository is a complete end-to-end anomaly detection application for generic time series data, including:
- React frontend for dataset upload and result visualization
- Node.js backend API and middleware
- Python ML microservice running a production-ready autoencoder model
- Docker and Kubernetes deployment manifests
- Logging, request validation, caching, and health checks

## System Architecture

1. **Frontend**: React SPA uploads files, collects detection configuration, and displays anomaly scores and chart summaries.
2. **Backend**: Node.js Express service validates requests, applies caching, logs requests, and forwards inference jobs to the Python microservice.
3. **Python ML Service**: FastAPI service transforms time series data, trains a generic autoencoder model, detects anomalies for both univariate and multivariate input, and returns structured results.
4. **Redis Cache**: Optional caching layer for repeated anomaly detection jobs.

## Features

- Generic support for both univariate and multivariate time series anomaly detection
- CSV file upload or JSON timeseries payloads
- Autoencoder reconstruction-based anomaly scoring
- Configurable threshold factor and window split
- Production-grade logging and structured error handling
- Redis-backed caching with in-memory fallback
- Docker compose and Kubernetes manifests for local and cloud deployment

## Getting Started

### Prerequisites

- Docker Engine
- Docker Compose
- Node.js 18+ (for local frontend/backend development)
- Python 3.11+ (for local Python service development)

### Run locally with Docker Compose

```bash
docker compose up --build
```

Open the frontend at `http://localhost:3000`.

### API Endpoints

- `POST /api/v1/detect` — upload CSV or JSON payload for anomaly detection
- `GET /api/v1/health` — backend health check
- `GET /health` — Python service health check

### Kubernetes Deployment

Apply manifests under `kubernetes/` to deploy to a Kubernetes cluster.

```bash
kubectl apply -f kubernetes/
```

## Project Structure

- `frontend/` — React app and UI components
- `backend/` — Node.js API gateway, request validation, and cache layer
- `python-service/` — FastAPI inference service with model and preprocessing logic
- `kubernetes/` — Production deployment manifests
- `docker-compose.yml` — Local development and integration orchestration

## Production Considerations

- Use managed Redis or Azure Cache for Redis for caching
- Replace `python-service` container with GPU-enabled TensorFlow image if needed
- Use HTTPS, secrets management, and RBAC on Kubernetes
- Enable metrics and tracing in real deployment

## Notes

The original Streamlit demo remains in the root as a reference implementation. The new architecture is designed for extensibility and real-world deployment.
