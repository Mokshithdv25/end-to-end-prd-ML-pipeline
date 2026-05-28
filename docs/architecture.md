# Architecture Notes

GridPulse ML is intentionally compact, but it mirrors the parts of a real production ML system that hiring teams care about.

## Data Processing And Feature Engineering

The data preparation command generates or reads raw station events, cleans operational fields, adds derived features, and writes a processed training table.

```bash
python -m gridpulse_ml.prepare --rows 8000
```

Engineered features include peak-hour flags, demand pressure, port availability ratios, event and traffic interaction, price-to-carbon ratio, and weather stress.

## Training

The training command can consume the processed training table from `data/processed/`,
train a scikit-learn pipeline, tune a classification threshold, validate model quality,
and write all deployable assets into `artifacts/`.

```bash
python -m gridpulse_ml.train --rows 8000 --artifact-dir artifacts
```

The model artifact contains:

- preprocessing pipeline
- classifier
- tuned decision threshold
- feature schema
- validation metrics
- training timestamp
- model version

The validation gate requires minimum ROC AUC and F1 thresholds before a trained model is considered deployable.

## Monitoring

The monitor compares a reference training window against a recent production-like window. Numeric features use population stability index. Categorical features use total variation distance.

```bash
python -m gridpulse_ml.monitoring --artifact-dir artifacts --report-dir reports
```

The monitor emits a JSON report for automation and a Markdown report for humans. A high drift signal produces a `retrain` recommendation.

## Inference

The API loads `MODEL_PATH` or `artifacts/model.joblib`, validates requests with Pydantic, returns predictions, and exposes Prometheus counters.

```bash
uvicorn gridpulse_ml.api:app --host 0.0.0.0 --port 8000
```

The response includes an operational recommendation so the API looks like a product capability, not a bare model wrapper.

## Deployment

The API can run locally, in Docker Compose, or in Kubernetes. The Docker image trains a model artifact during image build so the container starts with a ready model and no external dependency.

## CI/CD

GitHub Actions keeps the project honest by rebuilding the train-monitor-test loop from scratch on every push and pull request. Docker build validation proves the API can be packaged. A separate release workflow publishes a tagged image to GitHub Container Registry.
