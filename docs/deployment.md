# Deployment

GridPulse ML has three deployment paths: local API deployment, container deployment, and Kubernetes deployment.

## Local API

```bash
python -m pip install -e ".[api,dev]"
make train
make api
```

Verify:

```bash
curl http://127.0.0.1:8000/health
curl -X POST http://127.0.0.1:8000/predict \
  -H "content-type: application/json" \
  -d @examples/predict_payload.json
```

## Docker Compose

```bash
docker compose up --build
```

This builds the image, trains a model during the image build, starts the API, and exposes it on `http://localhost:8000`.

## Kubernetes

1. Push the image to a registry.
2. Replace `ghcr.io/your-github-username/gridpulse-ml:latest` in `deploy/kubernetes.yaml`.
3. Apply the manifest.

```bash
kubectl apply -f deploy/kubernetes.yaml
kubectl rollout status deployment/gridpulse-api
```

## Release workflow

The release workflow builds and pushes a GitHub Container Registry image when a tag beginning with `v` is pushed.

```bash
git tag v0.1.0
git push origin v0.1.0
```

The published image can then be used in Kubernetes, Render, Fly.io, ECS, Cloud Run, or any container platform.
