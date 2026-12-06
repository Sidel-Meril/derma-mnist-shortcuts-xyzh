.PHONY: help install pull-data get-data engineer split train eval all lint fmt test dvc-repro dvc-push dvc-pull dashboard-pull dashboard-data dashboard

# DermaMNIST majority-class baseline DAG. Stage 01 loads the Zenodo npz. There is no database.
# The DVC remote is the local folder dvc-remote/, not a bucket.
# dvc-push reads .env so an s3:// remote can see AWS keys.
#
#   pull_dermamnist  Zenodo dermamnist_128.npz  -> .cache/dermamnist/dermamnist_128.npz, data/raw_images.*
#   01_get_data   Zenodo dermamnist_128.npz -> data/raw_images.parquet, data/raw_images.npy
#   02_engineer   normalize to NCHW         -> data/images.parquet, data/pixels.npy
#   03_split      train, val, and test stay separate -> data/split.json
#   05_train      DummyClassifier(most_frequent) -> models/checkpoints/derma_most_frequent.joblib
#   06_eval       scores, per-class metrics, confusion, ROC and precision-recall curves, typical errors

help:
	@echo "Targets: install pull-data get-data engineer split train eval all test lint dvc-repro dvc-push"

install:
	uv sync

pull-data:
	uv run python scripts/pull_dermamnist.py

colab:
	uv run python scripts/generate_colab_notebook_dvc.py

dvc-repro:
	uv run dvc repro --downstream --force engineer
	uv run python -m derma_mnist.tracking

dvc-push:
	uv run --env-file .env dvc push

dvc-pull:
	uv run --env-file .env dvc pull

# Experiments dashboard: pulls reports/ from every tested-hypothesis branch
# (dvc get --rev <branch>, the no-checkout equivalent of dvc-pull on that
# branch) into dashboard/data/<slug>/, folds the experiment-card spreadsheet
# in alongside it, and serves the result on localhost.
dashboard-pull:
	uv run --env-file .env python scripts/pull_dashboard_experiments.py

dashboard-data: dashboard-pull
	uv run --with openpyxl python scripts/build_dashboard_data.py

dashboard: dashboard-data
	uv run python -m http.server 8000 --directory dashboard

lint:
	uv run ruff check src tests

fmt:
	uv run ruff format src tests

test:
	uv run pytest
