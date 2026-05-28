PYTHON ?= python3
PYTHONPATH ?= src
HOST ?= 127.0.0.1
PORT ?= 8000

.PHONY: install prepare train monitor api api-dev test lint docker clean

install:
	$(PYTHON) -m pip install -e ".[api,dev]"

prepare:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m gridpulse_ml.prepare --rows 8000

train: prepare
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m gridpulse_ml.train --processed-data-path data/processed/training_features.csv --artifact-dir artifacts

monitor:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m gridpulse_ml.monitoring --rows 3000 --artifact-dir artifacts --report-dir reports

api:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m uvicorn gridpulse_ml.api:app --host $(HOST) --port $(PORT)

api-dev:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m uvicorn gridpulse_ml.api:app --host $(HOST) --port $(PORT) --reload

test:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m pytest -q

lint:
	$(PYTHON) -m ruff check .

docker:
	docker build -t gridpulse-ml:latest .

clean:
	rm -rf artifacts/* reports/* data/raw/* data/processed/* .pytest_cache .ruff_cache
