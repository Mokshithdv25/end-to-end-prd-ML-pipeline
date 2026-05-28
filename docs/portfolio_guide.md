# Portfolio Guide

Use this page as the short narrative when sharing the project with recruiters, hiring managers, or interviewers.

## One-line pitch

GridPulse ML is a production machine learning pipeline that predicts EV charging station surge risk and turns that prediction into an operational recommendation.

## Five-minute demo

```bash
python -m pip install -e ".[api,dev]"
make prepare
make train
make monitor
make api
```

Then call:

```bash
curl -X POST http://localhost:8000/predict \
  -H "content-type: application/json" \
  -d @examples/predict_payload.json
```

Show:

- processed features in `data/processed/training_features.csv`
- validation metrics in `artifacts/metrics.json`
- deploy gate status in `artifacts/validation_report.json`
- generated model card in `artifacts/model_card.md`
- drift result in `reports/drift_report.md`
- API docs at `http://localhost:8000/docs`

## Interview talking points

- **Data processing:** The repo has an explicit raw-to-processed preparation command and reusable feature engineering module.
- **Training:** The pipeline keeps model preprocessing and the classifier in one scikit-learn artifact so serving cannot drift away from training logic.
- **Thresholding:** The model tunes a decision threshold on validation data instead of assuming `0.5` is the right production cutoff.
- **Validation:** A trained model must clear ROC AUC and F1 gates before it is treated as deployable.
- **Monitoring:** The monitor checks numeric drift with population stability index and categorical drift with total variation distance.
- **CI/CD:** GitHub Actions rebuilds the whole loop: lint, tests, training, monitoring, Docker packaging, and tagged image release.
- **Product thinking:** The API returns an operational recommendation, not only a probability, which makes the model usable by dispatch or station operations teams.

## Upgrade ideas

- Replace the synthetic generator with real station telemetry.
- Add a feature store such as Feast.
- Push model artifacts to MLflow or S3.
- Add canary deployment checks around the FastAPI service.
- Send drift alerts to Slack or PagerDuty.
