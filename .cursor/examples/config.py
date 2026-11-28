"""Paths for the download stage.

Column names and dtypes live in ``data_contract.yaml``.
"""

from __future__ import annotations

from pathlib import Path

SRC = Path(__file__).resolve().parent


def project_root() -> Path:
    """Repository root in the source tree, otherwise the current directory."""
    candidate = SRC.parent
    if SRC.name == "src" and (candidate / "pyproject.toml").is_file():
        return candidate
    return Path.cwd()


ROOT = project_root()
DATA_DIR = ROOT / "data"
REPORT_DIR = ROOT / "reports"
PLOT_DIR = REPORT_DIR / "plots"
CACHE_DIR = ROOT / ".cache" / "dataverse"
RULES_DIR = ROOT / "rules"

PURCHASES_PARQUET = DATA_DIR / "amazon_purchases.parquet"
SURVEY_PARQUET = DATA_DIR / "survey.parquet"
FIELDS_CSV = DATA_DIR / "fields.csv"
CAPACITY_PARQUET = DATA_DIR / "national_generation_capacity_stacked.parquet"
CAPACITY_WORKBOOK = DATA_DIR / "national_generation_capacity.xlsx"
