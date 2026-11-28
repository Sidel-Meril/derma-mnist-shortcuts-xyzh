from __future__ import annotations

from pathlib import Path

PACKAGE = Path(__file__).resolve().parent


def project_root() -> Path:
    """Repository root in the source tree, otherwise the current directory."""
    candidate = PACKAGE.parent.parent
    if PACKAGE.parent.name == "src" and (candidate / "pyproject.toml").is_file():
        return candidate
    return Path.cwd()


ROOT = project_root()

MODELING_CONTRACT_PATH = PACKAGE / "model_contract.yaml"
DATA_CONTRACT_PATH = PACKAGE / "data_contract.yaml"

DATA_DIR = ROOT / "data"
CACHE = ROOT / ".cache" / "dermamnist"

# DermaMNIST index table and aligned uint8 NHWC images (stage 01).
RAW_PARQUET = DATA_DIR / "raw_images.parquet"
RAW_IMAGES_NPY = DATA_DIR / "raw_images.npy"
# Local copy of the user-supplied MedMNIST 28×28 archive.
DERMAMNIST_NPZ = DATA_DIR / "dermamnist.npz"

RAW_COLUMNS = ["image_id", "label", "derma_split"]

IMAGE_HWC = (28, 28, 3)
PIXEL_MEAN = 0.5
PIXEL_STD = 0.5
# Outer frame in notebooks/data_analysis.ipynb. A 28×28 image has a 24×24 center.
IMAGE_BORDER = 2
# Sample standard deviation of image brightness on the 0–255 scale (section 08).
BRIGHTNESS_STD = 19.959

RANDOM_SEED = 7
EARLY_STOPPING_PATIENCE = 5
