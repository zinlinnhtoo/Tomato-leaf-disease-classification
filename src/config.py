"""Central configuration for the Plant Leaf Disease Detection project.

Every script and notebook should import settings from here instead of
hard-coding paths or numbers. That way, changing one value (for example the
image size) changes it everywhere, and all experiments stay comparable.

Example:
    from src.config import PROCESSED_DIR, RANDOM_SEED, get_device
"""

from pathlib import Path
from typing import TYPE_CHECKING

# torch is only needed by get_device(), so we import it there. This lets
# data-preparation scripts use config.py even before PyTorch is installed.
if TYPE_CHECKING:
    import torch

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
# PROJECT_ROOT is the folder that contains src/, data/, models/, ...
# Path(__file__) is this file (src/config.py); .parent is src/; .parent again is the root.
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DIR: Path = DATA_DIR / "raw"              # Kaggle download goes here
PROCESSED_DIR: Path = DATA_DIR / "processed"  # tomato-only images / features
SPLITS_DIR: Path = DATA_DIR / "splits"        # train/val/test file lists (CSV)
SPLITS_CSV: Path = DATA_DIR / "splits.csv"     # the ONE train/val/test split used by all models
CACHE_DIR: Path = DATA_DIR / "cache"          # cached NumPy arrays for scikit-learn

# Location of the "color" images inside the extracted Kaggle dataset.
# The Kaggle archive unpacks to: plantvillage dataset/color/<ClassName>/*.jpg
# NOTE: scripts should *search* for the "color" folder rather than trust this
# path, because the layout depends on how the zip was extracted.
PLANTVILLAGE_COLOR_DIR: Path = RAW_DIR / "plantvillage dataset" / "color"

# Tomato-only images with clean class names: data/tomato/<class_name>/*.jpg
TOMATO_DIR: Path = DATA_DIR / "tomato"
# Your own tomato leaf photos (phone / internet) for the field test in notebook 05c.
# The images themselves stay out of git; only the README is committed.
FIELD_TEST_DIR: Path = DATA_DIR / "field_test"

MODELS_DIR: Path = PROJECT_ROOT / "models"
RESULTS_DIR: Path = PROJECT_ROOT / "results"
FIGURES_DIR: Path = RESULTS_DIR / "figures"
TABLES_DIR: Path = RESULTS_DIR / "tables"
REPORT_DIR: Path = PROJECT_ROOT / "report"

# Kaggle dataset identifier (used with the `kaggle` command-line tool)
KAGGLE_DATASET: str = "abdallahalidev/plantvillage-dataset"

# We only use the tomato classes. Folder names in PlantVillage start with
# "Tomato___", so we can select them with this prefix.
CLASS_PREFIX: str = "Tomato___"
NUM_CLASSES: int = 10

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
RANDOM_SEED: int = 42

# ---------------------------------------------------------------------------
# Image sizes
# ---------------------------------------------------------------------------
# Small images for classical ML and the fully-connected DNN
# (64 x 64 x 3 = 12,288 input values, which is manageable).
IMG_SIZE_SMALL: int = 64
# Larger images for CNNs and transfer learning.
IMG_SIZE_CNN: int = 128
# ResNet18 was pretrained on ImageNet at 224 x 224, so its filters work best at that
# scale. Used for transfer learning when a GPU is available (128 on CPU).
IMG_SIZE_RESNET: int = 224

# ---------------------------------------------------------------------------
# Train / validation / test split (stratified by class)
# ---------------------------------------------------------------------------
TRAIN_RATIO: float = 0.70
VAL_RATIO: float = 0.15
TEST_RATIO: float = 0.15
assert abs(TRAIN_RATIO + VAL_RATIO + TEST_RATIO - 1.0) < 1e-9, "Split ratios must sum to 1."

# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
BATCH_SIZE: int = 32

# ImageNet channel statistics (R, G, B). Pretrained models such as ResNet18 were
# trained on images normalised with these values, so we use them for all models.
IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)

# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
FIGURE_DPI: int = 150


def get_device() -> "torch.device":
    """Return the best available PyTorch device.

    Checks, in order of preference:
        1. ``cuda`` - an NVIDIA GPU (Windows / Linux)
        2. ``mps``  - Apple Silicon GPU (macOS, M1/M2/M3/...)
        3. ``cpu``  - fallback that works everywhere

    Returns:
        torch.device: The device to move models and tensors to,
        e.g. ``model.to(get_device())``.
    """
    import torch  # imported here on purpose, see the note at the top of the file

    if torch.cuda.is_available():
        return torch.device("cuda")
    # torch.backends.mps only exists in newer PyTorch versions, so check safely.
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def ensure_dirs() -> None:
    """Create all output folders if they do not exist yet.

    Safe to call many times; existing folders are left untouched.
    """
    for folder in (RAW_DIR, TOMATO_DIR, CACHE_DIR, PROCESSED_DIR, SPLITS_DIR, MODELS_DIR, FIGURES_DIR, TABLES_DIR):
        folder.mkdir(parents=True, exist_ok=True)


if __name__ == "__main__":
    # Quick sanity check:  python -m src.config
    print(f"Project root : {PROJECT_ROOT}")
    print(f"Device       : {get_device()}")
