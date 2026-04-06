# Advanced Time Series Anomaly Detection Platform

This repository is a complete end-to-end anomaly detection application for generic time series data, including:
- React frontend for dataset upload and result visualization
- Node.js backend API and middleware
- Python ML microservice running advanced PyTorch autoencoder models (Dense and LSTM variants)
- Docker and Kubernetes deployment manifests
- Logging, request validation, caching, and health checks

## System Architecture

1. **Frontend**: React SPA uploads files, collects detection configuration, and displays anomaly scores and chart summaries.
2. **Backend**: Node.js Express service validates requests, applies caching, logs requests, and forwards inference jobs to the Python microservice.
3. **Python ML Service**: FastAPI service transforms time series data using sliding windows, trains advanced autoencoder models (Dense or LSTM), detects anomalies for univariate time series, and returns structured results.
4. **Redis Cache**: Optional caching layer for repeated anomaly detection jobs.

## Features

- Advanced autoencoder models: Dense MLP and LSTM sequence-aware variants
- Sliding window preprocessing for temporal context
- Unsupervised anomaly detection with reconstruction error scoring
- Configurable hyperparameters: model type, window size, latent dimension, epochs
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

### Local Development without Docker

For development and testing without Docker, use the provided scripts to set up a virtual environment and run all services locally.

#### Prerequisites
- Python 3.11+
- Node.js 18+
- Redis (optional, for caching)

#### Setup
```bash
# Run setup script to create venv and install dependencies
setup_local.bat
```

#### Run All Services
```bash
# Start all services in separate windows
run_local.bat
```

This will start:
- Python ML Service on http://localhost:8000
- Node.js Backend on http://localhost:3001
- React Frontend on http://localhost:5173

#### Manual Setup (Alternative)
If you prefer manual setup:

1. **Python Service**:
   ```bash
   cd python-service
   python -m venv venv
   venv\Scripts\activate
   pip install -r requirements.txt
   uvicorn app:app --host 0.0.0.0 --port 8000 --reload
   ```

2. **Backend**:
   ```bash
   cd backend
   npm install
   npm run dev
   ```

3. **Frontend**:
   ```bash
   cd frontend
   npm install
   npm run dev
   ```

### API Endpoints

- `POST /api/v1/detect` — upload CSV or JSON payload for anomaly detection
- `GET /api/v1/health` — backend health check
- `GET /health` — Python service health check

### Python Service API

The Python microservice accepts the following parameters:
- `modelType`: 'dense' or 'lstm' (default: 'dense')
- `windowSize`: sliding window size (default: 50)
- `stride`: window stride (default: 5)
- `latentDim`: latent dimension (default: 8)
- `epochs`: training epochs (default: 60)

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
