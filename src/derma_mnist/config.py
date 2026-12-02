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

CACHE = ROOT / ".cache" / "dermamnist"

RAW_COLUMNS = ["image_id", "label", "derma_split"]

# MedMNIST+ 128×128 (dermamnist_128.npz).
IMAGE_HWC = (128, 128, 3)
# Flattened model input, 3 × 128 × 128.
IN_FEATURES = IMAGE_HWC[0] * IMAGE_HWC[1] * IMAGE_HWC[2]
PIXEL_MEAN = 0.5
PIXEL_STD = 0.5
# Outer frame in notebooks/data_analysis.ipynb: 2 px of a 28×28 image, scaled to
# 128×128 (2 / 28 × 128 ≈ 9). A 128×128 image has a 110×110 center.
IMAGE_BORDER = 9
# Sample standard deviation of per-image luma on the 0–255 scale (section 08),
# all 10,015 images of dermamnist_128.npz. It was 19.959 at 28×28.
BRIGHTNESS_STD = 19.954

# Lesion map for DermaMNIST from Abhishek, Jain & Hamarneh, "Investigating the
# Quality of DermaMNIST and Fitzpatrick17k Dermatological Image Datasets",
# Scientific Data 12, 196 (2025). https://doi.org/10.1038/s41597-025-04382-5
# The npz has no image or lesion ids. dermamnist_split_info.csv maps each
# DermaMNIST row (split, index) to its HAM10000 ISIC id, and
# HAM10000_metadata.csv maps the ISIC id to its lesion id (HAM_xxxxxxx).
# Code: Apache-2.0. HAM10000 metadata: CC BY-NC 4.0.
LESION_MAP_BASE = (
    "https://raw.githubusercontent.com/kakumarabhishek/Corrected-Skin-Image-Datasets/"
    "ac655ac5a5b93264c57d69d6d520778d915bfc89/DermaMNIST/DermaMNIST_Analysis"
)
LESION_MAP_FILES = {
    "dermamnist_split_info.csv": "de620804ae7c2159c625a70351839fa9",
    "HAM10000_metadata.csv": "8f85fb1aa29d80a2797247e434deb79d",
}
# Images whose lesion the paper found duplicated under a second lesion id in a
# different split (manual review, Fig. 5). DermaMNIST-C moves them to train.
MISSED_DUPLICATES_TO_TRAIN = (
    "ISIC_0024736",
    "ISIC_0024770",
    "ISIC_0027820",
    "ISIC_0029625",
    "ISIC_0033417",
    "ISIC_0033481",
    "ISIC_0033556",
)

RANDOM_SEED = 7
EARLY_STOPPING_PATIENCE = 5
