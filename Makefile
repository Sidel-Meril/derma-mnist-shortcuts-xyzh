.PHONY: help install pull-data get-data engineer split train eval all lint fmt test dvc-repro dvc-push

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
	
lint:
	uv run ruff check src tests

fmt:
	uv run ruff format src tests

test:
	uv run pytest
