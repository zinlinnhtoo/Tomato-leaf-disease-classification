"""Data loading for the whole project: one split, PyTorch loaders, NumPy arrays.

Every model (classical ML, DNN, CNN, ResNet18) must use these functions,
so that they are all trained and evaluated on exactly the same images.

    make_splits()            -> DataFrame with columns path, label, label_name, split
    get_class_names()        -> sorted list of the 10 class names
    LeafDataset              -> PyTorch Dataset for one split
    get_transforms()         -> torchvision preprocessing / augmentation pipeline
    get_dataloaders()        -> train / val / test DataLoaders (PyTorch models)
    load_images_as_numpy()   -> X (N, H, W, 3) uint8 and y (scikit-learn models)

Quick check (from the project root):
    python -m src.data
"""

import os
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm import tqdm

from src.config import (
    BATCH_SIZE,
    CACHE_DIR,
    IMAGENET_MEAN,
    IMAGENET_STD,
    IMG_SIZE_CNN,
    PROJECT_ROOT,
    RANDOM_SEED,
    SPLITS_CSV,
    TEST_RATIO,
    TOMATO_DIR,
    TRAIN_RATIO,
    VAL_RATIO,
)

IMAGE_EXTENSIONS: set[str] = {".jpg", ".jpeg", ".png"}
SPLIT_NAMES: tuple[str, str, str] = ("train", "val", "test")


# ---------------------------------------------------------------------------
# 1. Class names and the train / val / test split
# ---------------------------------------------------------------------------
def get_class_names() -> list[str]:
    """Return the sorted list of class names (e.g. ``["bacterial_spot", ...]``).

    The position of a name in this list is its integer label, so label 0 is
    always the alphabetically first class. Sorting makes this mapping the same
    on every computer.

    Returns:
        Sorted class names, read from the folders in data/tomato/ or, if that
        folder is missing, from data/splits.csv.
    """
    if TOMATO_DIR.is_dir():
        return sorted(d.name for d in TOMATO_DIR.iterdir() if d.is_dir())
    if SPLITS_CSV.is_file():
        return sorted(pd.read_csv(SPLITS_CSV)["label_name"].unique())
    raise FileNotFoundError(f"{TOMATO_DIR} not found. Run:  python -m src.download_data")


def make_splits(force: bool = False) -> pd.DataFrame:
    """Create (or load) the stratified 70/15/15 train/val/test split.

    The split is made **once** and saved to data/splits.csv. Every later call
    simply loads that file, so all models in the project see the same images
    in the same split, even if the code changes or runs on another computer.

    How the split is made: ``train_test_split`` only splits into two parts,
    so we call it twice:
        1. all images  -> train (70%) + temp (30%)
        2. temp        -> val (15%)   + test (15%)
    Both calls use ``stratify=labels``, which keeps the class proportions
    (e.g. 29.5% yellow_leaf_curl_virus) the same in every split. This matters
    because our classes are imbalanced.

    Args:
        force: If True, ignore an existing splits.csv and build a new one.
            Only use this if you really want to change the split; any results
            computed on the old split are then no longer comparable.

    Returns:
        DataFrame with columns ``path`` (relative to the project root),
        ``label`` (int), ``label_name`` (str) and ``split`` (train/val/test).
    """
    if SPLITS_CSV.is_file() and not force:
        return pd.read_csv(SPLITS_CSV)

    class_names = get_class_names()

    # Collect every image path and its label.
    paths: list[str] = []
    labels: list[int] = []
    for label, class_name in enumerate(class_names):
        class_dir = TOMATO_DIR / class_name
        for file in sorted(class_dir.iterdir()):  # sorted -> same order on every OS
            if file.suffix.lower() in IMAGE_EXTENSIONS:
                # Store paths relative to the project root, with forward slashes,
                # so the CSV works on Windows, macOS and Linux.
                paths.append(file.relative_to(PROJECT_ROOT).as_posix())
                labels.append(label)

    # Step 1: train vs. the rest (val + test).
    train_paths, temp_paths, train_labels, temp_labels = train_test_split(
        paths,
        labels,
        test_size=VAL_RATIO + TEST_RATIO,  # 0.30
        stratify=labels,
        random_state=RANDOM_SEED,
    )
    # Step 2: split the rest in half -> val and test.
    # test_size is relative to the 30% that is left: 0.15 / 0.30 = 0.5
    val_paths, test_paths, val_labels, test_labels = train_test_split(
        temp_paths,
        temp_labels,
        test_size=TEST_RATIO / (VAL_RATIO + TEST_RATIO),
        stratify=temp_labels,
        random_state=RANDOM_SEED,
    )

    parts = []
    for split_name, split_paths, split_labels in [
        ("train", train_paths, train_labels),
        ("val", val_paths, val_labels),
        ("test", test_paths, test_labels),
    ]:
        parts.append(pd.DataFrame({"path": split_paths, "label": split_labels, "split": split_name}))
    df = pd.concat(parts, ignore_index=True)
    df["label_name"] = [class_names[label] for label in df["label"]]
    df = df[["path", "label", "label_name", "split"]]

    # Safety check: no image may appear in two splits (that would be data leakage).
    assert df["path"].is_unique, "An image appears in more than one split!"

    SPLITS_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(SPLITS_CSV, index=False)
    print(f"Saved new split to {SPLITS_CSV}  (train {TRAIN_RATIO:.0%} / val {VAL_RATIO:.0%} / test {TEST_RATIO:.0%})")
    return df


def get_split(split: str) -> pd.DataFrame:
    """Return the rows of splits.csv for one split ("train", "val" or "test")."""
    if split not in SPLIT_NAMES:
        raise ValueError(f"split must be one of {SPLIT_NAMES}, got {split!r}")
    df = make_splits()
    return df[df["split"] == split].reset_index(drop=True)


# ---------------------------------------------------------------------------
# 2. PyTorch Dataset and transforms
# ---------------------------------------------------------------------------
class LeafDataset(Dataset):
    """PyTorch Dataset that returns ``(image_tensor, label)`` for one split.

    Images are loaded from disk only when requested (in ``__getitem__``),
    so the whole dataset never has to fit in memory.

    Args:
        split: "train", "val" or "test".
        transform: torchvision transform applied to each PIL image
            (see ``get_transforms``). If None, the PIL image is returned.
    """

    def __init__(self, split: str, transform: transforms.Compose | None = None) -> None:
        """Read the image paths and labels of one split (see the class docstring for the arguments)."""
        df = get_split(split)
        self.paths: list[Path] = [PROJECT_ROOT / p for p in df["path"]]
        self.labels: list[int] = df["label"].tolist()
        self.transform = transform
        self.split = split

    def __len__(self) -> int:
        """Number of images in this split."""
        return len(self.paths)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        """Load image number ``index``, apply the transform, return it with its label."""
        # .convert("RGB") guarantees 3 channels even if a file is greyscale or has alpha.
        image = Image.open(self.paths[index]).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, self.labels[index]


def get_transforms(img_size: int, augment: bool = False) -> transforms.Compose:
    """Build the preprocessing pipeline for one image.

    Always: resize to ``img_size x img_size``, convert to a tensor with values
    in [0, 1], then normalise each colour channel with the ImageNet mean/std
    (so values are roughly centred around 0, which helps gradient descent).

    With ``augment=True`` (training set only) we also apply random changes
    that do not change the disease: flips, small rotations and small colour
    changes. The model sees a slightly different version of each image every
    epoch, which reduces overfitting.

    Args:
        img_size: Output height and width in pixels.
        augment: Whether to add random data augmentation.

    Returns:
        A ``transforms.Compose`` that maps a PIL image to a (3, H, W) tensor.
    """
    steps: list = [transforms.Resize((img_size, img_size))]

    if augment:
        steps += [
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            transforms.RandomRotation(degrees=20),
            # Small values: we want lighting variation, not different-looking leaves.
            # (Colour is an important clue for some diseases, so keep hue changes tiny.)
            transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.02),
        ]

    steps += [
        transforms.ToTensor(),  # PIL (H, W, 3) uint8 0-255  ->  tensor (3, H, W) float 0-1
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ]
    return transforms.Compose(steps)


# ---------------------------------------------------------------------------
# 3. DataLoaders
# ---------------------------------------------------------------------------
def default_num_workers() -> int:
    """Choose how many background processes load images for the DataLoader.

    More workers = images are decoded in parallel while the GPU trains.
    On Windows (and macOS) each worker is a fresh Python process, which
    takes a few seconds to start and requires that scripts use an
    ``if __name__ == "__main__":`` guard. Because our Dataset lives in an
    importable module (src/data.py), this also works from Jupyter notebooks.
    If you ever get errors about worker processes, pass ``num_workers=0``.
    """
    cpu_count = os.cpu_count() or 1
    return min(4, max(cpu_count - 1, 0))


def _seed_worker(worker_id: int) -> None:
    """Give every DataLoader worker its own reproducible seed.

    PyTorch already seeds torch in each worker; this also seeds ``random``
    and NumPy, which some augmentations may use.
    """
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def get_dataloaders(
    img_size: int = IMG_SIZE_CNN,
    batch_size: int = BATCH_SIZE,
    augment: bool = True,
    num_workers: int | None = None,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Create the train, validation and test DataLoaders.

    - Augmentation (if ``augment=True``) is applied to the **train** set only.
      Validation and test images are only resized and normalised, so we
      measure performance on the real images.
    - Only the train loader is shuffled. Val/test order does not affect the
      result, and a fixed order makes predictions easy to match to files.

    Args:
        img_size: Image height/width (64 for the DNN, 128 for CNN / ResNet18).
        batch_size: Number of images per batch.
        augment: Whether to use data augmentation on the training set.
        num_workers: Background loader processes; None picks a sensible default.

    Returns:
        ``(train_loader, val_loader, test_loader)``
    """
    if num_workers is None:
        num_workers = default_num_workers()

    train_set = LeafDataset("train", get_transforms(img_size, augment=augment))
    val_set = LeafDataset("val", get_transforms(img_size, augment=False))
    test_set = LeafDataset("test", get_transforms(img_size, augment=False))

    # A seeded generator makes the shuffle order reproducible.
    generator = torch.Generator()
    generator.manual_seed(RANDOM_SEED)

    common = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        # pin_memory speeds up copying batches to an NVIDIA GPU.
        "pin_memory": torch.cuda.is_available(),
        # Keep workers alive between epochs, so they are not restarted every epoch.
        "persistent_workers": num_workers > 0,
        "worker_init_fn": _seed_worker,
    }
    # drop_last=True: 12 712 = 397 * 32 + 8, so the last batch would contain only 8 images.
    # BatchNorm would then update its running mean/variance (used at evaluation time) from
    # those 8 images, which can make validation accuracy drop sharply for that epoch.
    # Dropping them costs nothing, since the shuffle picks different images each epoch.
    train_loader = DataLoader(train_set, shuffle=True, generator=generator, drop_last=True, **common)
    val_loader = DataLoader(val_set, shuffle=False, **common)
    test_loader = DataLoader(test_set, shuffle=False, **common)
    return train_loader, val_loader, test_loader


# ---------------------------------------------------------------------------
# 4. NumPy arrays for scikit-learn
# ---------------------------------------------------------------------------
def load_images_as_numpy(split: str, img_size: int) -> tuple[np.ndarray, np.ndarray]:
    """Load all images of one split as NumPy arrays, for scikit-learn models.

    The first call reads and resizes every image (takes a minute) and saves
    the result to ``data/cache/{split}_{img_size}.npz``. Later calls load that
    file in about a second. If splits.csv changes, the cache is rebuilt
    automatically.

    No normalisation is done here: feature extraction code decides how to
    scale the pixels (and must fit any scaler on the training set only).

    Args:
        split: "train", "val" or "test".
        img_size: Images are resized to ``img_size x img_size``.

    Returns:
        X: uint8 array of shape (N, img_size, img_size, 3), values 0-255.
        y: int64 array of shape (N,), class labels.
    """
    df = get_split(split)
    expected_paths = df["path"].to_numpy(dtype=str)
    cache_file = CACHE_DIR / f"{split}_{img_size}.npz"

    # Use the cache only if it was built from exactly the same list of images.
    if cache_file.is_file():
        cached = np.load(cache_file)
        if np.array_equal(cached["paths"], expected_paths):
            return cached["X"], cached["y"]
        print(f"Cache {cache_file.name} does not match splits.csv - rebuilding.")

    n_images = len(df)
    X = np.empty((n_images, img_size, img_size, 3), dtype=np.uint8)
    for i, rel_path in enumerate(tqdm(expected_paths, desc=f"Loading {split} @ {img_size}px")):
        image = Image.open(PROJECT_ROOT / rel_path).convert("RGB")
        # Bilinear is the same resizing method torchvision's Resize uses,
        # so classical ML and deep learning see equally resized images.
        image = image.resize((img_size, img_size), Image.Resampling.BILINEAR)
        X[i] = np.asarray(image)
    y = df["label"].to_numpy(dtype=np.int64)

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(cache_file, X=X, y=y, paths=expected_paths)
    return X, y


# ---------------------------------------------------------------------------
# Quick test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    # The guard above is required on Windows when num_workers > 0.
    from src.utils import set_seed

    set_seed()
    df = make_splits()
    class_names = get_class_names()

    print("\n=== Split sizes ===")
    sizes = df["split"].value_counts().reindex(SPLIT_NAMES)
    for name, n in sizes.items():
        print(f"{name:<6}{n:>7}  ({n / len(df):.1%})")
    print(f"{'total':<6}{len(df):>7}")

    print("\n=== Images per class and split ===")
    table = pd.crosstab(df["label_name"], df["split"])[list(SPLIT_NAMES)]
    table["train %"] = (table["train"] / table["train"].sum() * 100).round(1)
    table["test %"] = (table["test"] / table["test"].sum() * 100).round(1)
    print(table.to_string())

    print("\n=== One training batch (CNN size, with augmentation) ===")
    train_loader, val_loader, test_loader = get_dataloaders(IMG_SIZE_CNN, BATCH_SIZE, augment=True)
    images, labels = next(iter(train_loader))
    print(f"images: {tuple(images.shape)} {images.dtype}  (batch, channels, height, width)")
    print(f"labels: {tuple(labels.shape)} {labels.dtype}  e.g. {labels[:8].tolist()}")
    print(f"pixel range after normalisation: [{images.min():.2f}, {images.max():.2f}]")
    print(f"batches per epoch: train {len(train_loader)}, val {len(val_loader)}, test {len(test_loader)}")

    print("\n=== NumPy arrays for scikit-learn (val split, 64 px) ===")
    X_val, y_val = load_images_as_numpy("val", 64)
    print(f"X_val: {X_val.shape} {X_val.dtype}, y_val: {y_val.shape} {y_val.dtype}")
