"""Small helper functions shared across the project."""

import os
import random
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch

from src.config import FIGURE_DPI, FIGURES_DIR, RANDOM_SEED

if TYPE_CHECKING:  # only for the type hint, so importing utils stays fast
    import matplotlib.figure


def set_seed(seed: int = RANDOM_SEED) -> None:
    """Seed every random number generator we use, so results are reproducible.

    Call this once at the very top of every script / notebook, before
    creating data splits, models, or DataLoaders.

    Args:
        seed: The seed value. Defaults to ``RANDOM_SEED`` (42) from config.

    Note:
        Even with fixed seeds, GPU training can differ very slightly between
        runs because some CUDA operations are non-deterministic. The settings
        below reduce that, at a small cost in speed.
    """
    # Python's built-in random module (used e.g. by random.shuffle)
    random.seed(seed)
    # Hash seed, so things like set ordering are stable across runs
    os.environ["PYTHONHASHSEED"] = str(seed)
    # NumPy (used by scikit-learn and our own array code)
    np.random.seed(seed)
    # PyTorch on CPU, and on all GPUs if present
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # Make cuDNN pick deterministic algorithms instead of the fastest ones
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def save_figure(fig: "matplotlib.figure.Figure", filename: str) -> Path:
    """Save a matplotlib figure to results/figures/ at the project's standard DPI.

    Args:
        fig: The figure to save (e.g. from ``fig, ax = plt.subplots()``).
        filename: File name such as ``"eda_class_distribution.png"``.

    Returns:
        The full path of the saved file.
    """
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURES_DIR / filename
    # bbox_inches="tight" trims empty white margins around the figure.
    fig.savefig(path, dpi=FIGURE_DPI, bbox_inches="tight")
    print(f"Saved figure: {path.relative_to(FIGURES_DIR.parent.parent)}")
    return path
