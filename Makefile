.PHONY: help install pull-data generate-benchmark benchmark get-data engineer split tune train eval eval-grad-cam all lint fmt test dvc-repro dvc-push

# DermaMNIST CNN demo DAG. Stage 01 loads the Zenodo npz. There is no database.
# The DVC remote is the local folder dvc-remote/, not a bucket.
# dvc-push reads .env so an s3:// remote can see AWS keys.
#
#   pull_dermamnist  Zenodo dermamnist_128.npz  -> .cache/dermamnist/dermamnist_128.npz, data/raw_images.*
#   generating_benchmark  test-split corruptions -> data/pull_benchmark/dermamnist/*.npz
#   01_get_data   Zenodo dermamnist_128.npz -> data/raw_images.parquet, data/raw_images.npy
#   02_engineer   normalize to NCHW         -> data/images.parquet, data/pixels.npy
#   03_split      train, val, and test stay separate -> data/split.json
#   04_tune       Optuna on train and test -> reports/best_params.json, reports/derma_mlp.db, tuning plots
#   05_train      PyTorch CNN               -> models/checkpoints/derma_mlp.pt, reports/plots/loss.png, accuracy.png, f1.png
#   06_eval       scores, per-class metrics, confusion, ROC and precision-recall curves, typical errors
#   06_eval_grad_cam  test-split Grad-CAM   -> reports/plots/grad_cam_correct.png, grad_cam_incorrect.png
#   07_benchmark  DermaMNIST-C flips        -> reports/plots/benchmark_typical_errors_*.png, reports/benchmark/flips_report.json

help:
	@echo "Targets: install pull-data generate-benchmark benchmark get-data engineer split tune train eval eval-grad-cam all test lint dvc-repro dvc-push"

install:
	uv sync

pull-data:
	uv run python scripts/pull_dermamnist.py

generate-benchmark:
	uv run python scripts/generating_benchmark.py

eval-grad-cam:
	uv run python src/derma_mnist/06_eval_grad_cam.py \
		--data data/images.parquet \
		--pixels data/pixels.npy \
		--split data/split.json \
		--model models/checkpoints/derma_mlp.pt \
		--correct reports/plots/grad_cam_correct.png \
		--incorrect reports/plots/grad_cam_incorrect.png

colab:
	uv run python scripts/generate_colab_notebook_dvc.py

benchmark:
	uv run python src/derma_mnist/07_benchmark.py \
		--model models/checkpoints/derma_mlp.pt \
		--benchmark data/pull_benchmark/dermamnist \
		--typical-errors-train reports/plots/benchmark_typical_errors_train.png \
		--typical-errors-test reports/plots/benchmark_typical_errors_test.png \
		--flips-report reports/benchmark/flips_report.json

dvc-repro:
	uv run dvc repro --downstream --force engineer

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
