# GridPulse ML

GridPulse ML is a production-style machine learning pipeline that predicts EV charging station surge risk before demand overloads a site. It is built as a GitHub portfolio project for 2026 hiring conversations: data processing, feature engineering, training, validation, testing, monitoring, CI/CD, Docker, deployment manifests, and an inference API are all included.

## Why this project stands out

- **Modern problem:** EV charging demand, grid-aware pricing, weather, local events, and traffic are timely operational signals.
- **End-to-end MLOps:** reproducible data generation, data processing, feature engineering, training, validation gates, model artifacting, drift reports, API serving, tests, CI, and deployment assets.
- **Production habits:** typed boundaries, model cards, Prometheus metrics, Docker build, and GitHub Actions.
- **Demo friendly:** the repo runs without external datasets, API keys, or cloud accounts.

## Architecture

```mermaid
flowchart LR
    A["Raw EV station events"] --> B["Data cleaning"]
    B --> C["Feature engineering"]
    C --> D["Training + validation"]
    D --> E["Model artifact + metrics"]
    E --> F["FastAPI inference service"]
    F --> G["Prometheus /metrics"]
    C --> H["Reference baseline"]
    I["Recent traffic window"] --> J["Drift monitor"]
    H --> J
    J --> K["JSON + Markdown report"]
    L["GitHub Actions"] --> D
    L --> J
    L --> M["Tests + lint + Docker build"]
    M --> N["Container release"]
```

## Quickstart

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[api,dev]"

make train
make monitor
make test
make api
```

The API will run at [http://127.0.0.1:8000](http://127.0.0.1:8000).
Use `make api-dev` if you want Uvicorn reload mode during local development.

Example request:

```bash
curl -X POST http://localhost:8000/predict \
  -H "content-type: application/json" \
  -d @examples/predict_payload.json
```

## What gets produced

- `data/raw/ev_station_events.csv`: generated raw training data.
- `data/processed/training_features.csv`: cleaned and feature-engineered training data.
- `artifacts/model.joblib`: trained scikit-learn pipeline, threshold, schema, and metrics.
- `artifacts/metrics.json`: ROC AUC, PR AUC, F1, precision, recall, and selected threshold.
- `artifacts/validation_report.json`: validation gate result.
- `artifacts/model_card.md`: generated model card for review.
- `artifacts/training_reference.csv`: baseline feature window for drift checks.
- `reports/drift_report.json`: machine-readable drift report.
- `reports/drift_report.md`: human-readable monitoring report.

Generated artifacts are ignored by Git so the repo stays clean.

## CI/CD

The workflow in `.github/workflows/ci.yml` runs on pull requests and pushes:

1. Install package with API and dev dependencies.
2. Run `ruff` and `pytest`.
3. Train a fresh model artifact.
4. Run the drift monitor.
5. Build the Docker image.

The release workflow in `.github/workflows/release.yml` publishes a container image to GitHub Container Registry when a `v*` tag is pushed.

## API

Core endpoints:

- `GET /health`: service and model readiness.
- `POST /predict`: single surge-risk prediction.
- `POST /batch-predict`: batch predictions for station windows.
- `GET /model-info`: model version, schema, and metrics.
- `GET /metrics`: Prometheus metrics.

## Repository layout

```text
src/gridpulse_ml/
  api.py          FastAPI serving layer
  config.py       paths, feature schema, model version
  data.py         reproducible synthetic EV charging data
  features.py     cleaning and feature engineering
  model.py        training, threshold tuning, metrics, artifact saving
  monitoring.py   drift detection and report generation
  prepare.py      raw-to-processed data preparation command
  service.py      model loading and prediction service
  validation.py   validation gates for deployable models
tests/            focused tests for training, monitoring, and data behavior
docs/             architecture notes
examples/         request payloads
deploy/           Kubernetes manifests
```

## Portfolio talking points

- How the training pipeline prevents schema drift by saving expected feature columns with the artifact.
- How feature engineering is shared by training and inference.
- How monitoring compares a training reference window against recent production traffic.
- How the API exposes operational recommendations, not just raw probabilities.
- How CI/CD proves the project can be rebuilt from source.
- How Docker Compose, Kubernetes manifests, and tagged container releases support deployment.

See `docs/portfolio_guide.md` for a five-minute demo script and interview narrative.
See `docs/deployment.md` for local, container, and Kubernetes deployment paths.
