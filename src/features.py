"""Hand-crafted feature extractors for the classical (scikit-learn) models.

A classical classifier such as an SVM cannot "look" at an image the way a CNN
does. Instead, we turn every image into a fixed-length vector of numbers
(a *feature vector*) that summarises what we think matters for the task:

    colour   -> diseases change the leaf colour (yellowing, browning, grey mould)
    texture  -> diseases add spots, lesions, speckles and mottling
    shape    -> lesions and curled leaves change edges and outlines (HOG)

Every extractor takes ONE image as a uint8 array of shape (H, W, 3) with
values 0-255 (as returned by ``src.data.load_images_as_numpy``) and returns
a 1D float32 vector.

Batch use with caching:
    X_train = load_features("train", "combined")   # (N, D) array, cached on disk

Quick test (from the project root):
    python -m src.features
"""

from collections.abc import Callable

import numpy as np
from scipy.stats import skew
from skimage.color import rgb2gray, rgb2hsv
from skimage.feature import graycomatrix, graycoprops, hog
from skimage.transform import resize
from tqdm import tqdm

from src.config import CACHE_DIR, IMG_SIZE_SMALL
from src.data import get_split, load_images_as_numpy

FEATURE_METHODS: tuple[str, ...] = ("color", "texture", "hog", "raw", "combined")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _to_float_rgb(img: np.ndarray) -> np.ndarray:
    """Convert a uint8 (H, W, 3) image with values 0-255 to float values in [0, 1]."""
    return img.astype(np.float32) / 255.0


def _resize(img: np.ndarray, size: int) -> np.ndarray:
    """Resize an image to ``size x size`` (float output in [0, 1]).

    ``anti_aliasing=True`` blurs slightly before shrinking, so fine details
    don't turn into random noise when pixels are thrown away.
    """
    if img.shape[0] == size and img.shape[1] == size:
        return _to_float_rgb(img) if img.dtype == np.uint8 else img
    return resize(_to_float_rgb(img), (size, size), anti_aliasing=True)


# ---------------------------------------------------------------------------
# 1. Colour histogram (HSV)
# ---------------------------------------------------------------------------
def color_histogram(img: np.ndarray, bins: int = 32) -> np.ndarray:
    """Per-channel colour histogram in HSV space.

    **What it captures:** how often each colour occurs in the image, ignoring
    *where* it occurs. We use HSV instead of RGB because it separates
        - H (hue):        *which* colour (green, yellow, brown, ...)
        - S (saturation): how strong / pure the colour is
        - V (value):      how bright the pixel is
    so a change in lighting mostly affects V, while the hue stays stable.

    **Why it helps detect disease:** many diseases change the leaf colour.
    Yellow leaf curl virus and mosaic virus cause yellowing (hue shifts from
    green towards yellow), blights produce brown/black lesions (low V, shifted
    hue), and leaf mould adds pale/grey patches (low S). The EDA notebook
    showed that classes differ more in their colour *distribution* than in
    their mean colour, which is exactly what a histogram describes.

    Args:
        img: uint8 RGB image, shape (H, W, 3).
        bins: Number of bins per channel.

    Returns:
        Vector of length ``3 * bins``. Each channel's histogram sums to 1, so
        the feature does not depend on the image size.
    """
    hsv = rgb2hsv(img)  # all three channels in [0, 1]
    parts = []
    for channel in range(3):
        counts, _ = np.histogram(hsv[..., channel], bins=bins, range=(0.0, 1.0))
        parts.append(counts / counts.sum())  # normalise: fractions instead of counts
    return np.concatenate(parts).astype(np.float32)


# ---------------------------------------------------------------------------
# 2. Colour moments (RGB + HSV)
# ---------------------------------------------------------------------------
def color_moments(img: np.ndarray) -> np.ndarray:
    """Mean, standard deviation and skewness of every RGB and HSV channel.

    **What it captures:** a very compact summary (18 numbers) of the colour
    distribution, using the first three statistical *moments*:
        - mean:     the average colour (e.g. overall greenness)
        - std:      how much the colour varies across the image
        - skewness: whether the distribution has a long tail on one side,
                    e.g. a mostly green leaf with a *few* very dark spots
                    gives a skewed brightness distribution.

    **Why it helps detect disease:** a healthy leaf is fairly uniform (low std).
    Spots and lesions add a minority of differently coloured pixels, which
    raises the std and changes the skewness, even when the mean barely moves.

    Note: hue is an angle (0 and 1 are both red), so its mean and skewness
    are only approximate. That is fine here because leaf hues lie far away
    from the 0/1 boundary.

    Args:
        img: uint8 RGB image, shape (H, W, 3).

    Returns:
        Vector of length 18: [mean, std, skew] for R, G, B, H, S, V.
    """
    rgb = _to_float_rgb(img)
    hsv = rgb2hsv(img)
    features = []
    for channels in (rgb, hsv):
        for c in range(3):
            values = channels[..., c].ravel()
            features += [values.mean(), values.std(), skew(values)]
    # skew() returns NaN for a perfectly constant channel (std = 0) -> use 0 instead.
    return np.nan_to_num(np.array(features, dtype=np.float32))


# ---------------------------------------------------------------------------
# 3. Texture (GLCM / Haralick)
# ---------------------------------------------------------------------------
GLCM_PROPERTIES: tuple[str, ...] = ("contrast", "dissimilarity", "homogeneity", "energy", "correlation")
GLCM_DISTANCES: tuple[int, ...] = (1, 3)                                  # pixel offsets
GLCM_ANGLES: tuple[float, ...] = (0, np.pi / 4, np.pi / 2, 3 * np.pi / 4)  # 0°, 45°, 90°, 135°
GLCM_LEVELS: int = 32                                                     # grey levels


def texture_features(img: np.ndarray) -> np.ndarray:
    """Haralick texture features from the grey-level co-occurrence matrix (GLCM).

    **How it works:** the image is converted to greyscale and reduced to
    ``GLCM_LEVELS`` grey levels. The GLCM counts how often a pixel with grey
    level *i* has a neighbour (at a given distance and angle) with grey
    level *j*. From this matrix we compute five classic statistics:
        - contrast:      large differences between neighbours (sharp edges)
        - dissimilarity: like contrast, but grows linearly instead of quadratically
        - homogeneity:   neighbours are similar (smooth surface)
        - energy:        a few grey-level pairs dominate (regular, uniform texture)
        - correlation:   how predictable a pixel is from its neighbour

    We use distances 1 and 3 pixels (fine and coarser texture) and average
    over the four angles, so the features don't change when a leaf is rotated.

    **Why it helps detect disease:** many diseases change the *texture* more
    than the colour. Septoria and bacterial spot add many small dark dots
    (high contrast, low homogeneity), spider mites cause fine speckling,
    and mosaic virus causes a mottled light/dark pattern. A healthy leaf
    surface is comparatively smooth and homogeneous.

    Args:
        img: uint8 RGB image, shape (H, W, 3).

    Returns:
        Vector of length 5 properties x 2 distances = 10.
    """
    gray = rgb2gray(img)  # float in [0, 1]
    # Quantise to GLCM_LEVELS levels (0 .. GLCM_LEVELS-1). Fewer levels -> a less
    # sparse matrix, more stable statistics and much faster computation than 256.
    gray_q = np.minimum((gray * GLCM_LEVELS).astype(np.uint8), GLCM_LEVELS - 1)

    glcm = graycomatrix(
        gray_q,
        distances=GLCM_DISTANCES,
        angles=GLCM_ANGLES,
        levels=GLCM_LEVELS,
        symmetric=True,  # count (i, j) and (j, i): direction left/right doesn't matter
        normed=True,     # turn counts into probabilities
    )
    features = []
    for prop in GLCM_PROPERTIES:
        values = graycoprops(glcm, prop)       # shape (n_distances, n_angles)
        features.extend(values.mean(axis=1))   # average over angles -> rotation invariant
    return np.nan_to_num(np.array(features, dtype=np.float32))


# ---------------------------------------------------------------------------
# 4. HOG (Histogram of Oriented Gradients)
# ---------------------------------------------------------------------------
HOG_SIZE: int = 64


def hog_features(img: np.ndarray) -> np.ndarray:
    """Histogram of Oriented Gradients on a 64x64 greyscale image.

    **How it works:** the image is divided into 8x8-pixel *cells*. In each
    cell we compute the gradient (direction and strength of the brightness
    change) at every pixel and build a histogram of 9 gradient directions.
    Neighbouring cells are grouped into 2x2 *blocks* and normalised, which
    makes the feature robust to lighting changes.

    **What it captures:** local edges and shapes: leaf outline, veins,
    lesion borders, curled edges. It is a hand-designed version of what the
    first layers of a CNN learn by themselves.

    **Why it helps detect disease:** lesions and spots create many small
    edges in all directions; leaf curl (yellow leaf curl virus) changes the
    leaf outline; healthy leaves show mainly smooth surfaces with regular
    vein patterns.

    Args:
        img: uint8 RGB image, shape (H, W, 3). Resized to 64x64 if needed.

    Returns:
        Vector of length 1764 (7 x 7 blocks x 2 x 2 cells x 9 orientations).
    """
    gray = rgb2gray(_resize(img, HOG_SIZE))
    return hog(
        gray,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        feature_vector=True,
    ).astype(np.float32)


# ---------------------------------------------------------------------------
# 5. Raw pixels (baseline)
# ---------------------------------------------------------------------------
def raw_pixels(img: np.ndarray, size: int = 32) -> np.ndarray:
    """The image itself, shrunk to ``size x size`` and flattened.

    **What it captures:** everything and nothing. It's all the information,
    but without any hint about what matters. Shifting the leaf by a few pixels
    changes almost every feature value.

    **Why we include it:** as a *baseline*. If hand-crafted features beat raw
    pixels with the same classifier, the features are doing useful work.
    It is also the input a fully connected DNN sees, so it links the
    classical and deep-learning parts of the project.

    Args:
        img: uint8 RGB image, shape (H, W, 3).
        size: Output height and width before flattening.

    Returns:
        Vector of length ``size * size * 3`` (3072 for size 32), values in [0, 1].
    """
    return _resize(img, size).ravel().astype(np.float32)


# ---------------------------------------------------------------------------
# 6. Combined + batch extraction
# ---------------------------------------------------------------------------
def combined_features(img: np.ndarray) -> np.ndarray:
    """Concatenate colour histogram + colour moments + texture + HOG.

    Length 96 + 18 + 10 + 1764 = 1888. HOG makes up most of the
    vector, and the parts have very different scales, so always put a
    ``StandardScaler`` (fitted on the training set only) in front of the
    classifier.
    """
    return np.concatenate([color_histogram(img), color_moments(img), texture_features(img), hog_features(img)])


# Maps the method name to the function that handles one image.
_EXTRACTORS: dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "color": color_histogram,
    "texture": texture_features,
    "hog": hog_features,
    "raw": raw_pixels,
    "combined": combined_features,
}


def extract_features(images: np.ndarray, method: str, show_progress: bool = True) -> np.ndarray:
    """Apply one feature extractor to every image in a batch.

    Args:
        images: uint8 array of shape (N, H, W, 3).
        method: One of "color", "texture", "hog", "raw", "combined".
        show_progress: Show a tqdm progress bar.

    Returns:
        float32 array of shape (N, D), one feature vector per row.
    """
    if method not in _EXTRACTORS:
        raise ValueError(f"method must be one of {FEATURE_METHODS}, got {method!r}")
    extractor = _EXTRACTORS[method]
    rows = [extractor(img) for img in tqdm(images, desc=f"features: {method}", disable=not show_progress)]
    return np.stack(rows).astype(np.float32)


def load_features(split: str, method: str, img_size: int = IMG_SIZE_SMALL) -> tuple[np.ndarray, np.ndarray]:
    """Return (X, y) feature matrix and labels for one split, using a disk cache.

    The first call extracts features from all images of the split and saves
    them to ``data/cache/features_{method}_{split}.npz``. Later calls just load
    that file. The cache is rebuilt automatically if splits.csv or the image
    size changed. If you change an extractor's code, delete the cache files
    in data/cache/ so they are recomputed.

    Args:
        split: "train", "val" or "test".
        method: One of "color", "texture", "hog", "raw", "combined".
        img_size: Size of the images the features are computed from.

    Returns:
        X: float32 array (N, D).
        y: int64 array (N,), class labels.
    """
    if method not in _EXTRACTORS:
        raise ValueError(f"method must be one of {FEATURE_METHODS}, got {method!r}")
    expected_paths = get_split(split)["path"].to_numpy(dtype=str)
    cache_file = CACHE_DIR / f"features_{method}_{split}.npz"

    if cache_file.is_file():
        cached = np.load(cache_file)
        if int(cached["img_size"]) == img_size and np.array_equal(cached["paths"], expected_paths):
            return cached["X"], cached["y"]
        print(f"Cache {cache_file.name} is outdated - recomputing.")

    images, y = load_images_as_numpy(split, img_size)
    X = extract_features(images, method)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(cache_file, X=X, y=y, paths=expected_paths, img_size=img_size)
    return X, y


# ---------------------------------------------------------------------------
# Quick test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import time

    images, labels = load_images_as_numpy("val", IMG_SIZE_SMALL)
    sample = images[:10]
    print(f"Testing on {len(sample)} images of shape {sample.shape[1:]} ({sample.dtype})\n")

    print(f"{'method':<10}{'length':>8}{'ms / image':>12}  {'min':>8}{'max':>8}  NaN?")
    print("-" * 56)
    single = {"moments": color_moments}  # not a separate method, but part of "combined"
    for name, fn in [*_EXTRACTORS.items(), *single.items()]:
        start = time.perf_counter()
        X = np.stack([fn(img) for img in sample])
        ms = (time.perf_counter() - start) / len(sample) * 1000
        print(f"{name:<10}{X.shape[1]:>8}{ms:>12.2f}  {X.min():>8.3f}{X.max():>8.3f}  {np.isnan(X).any()}")

    # extract_features (batch + progress bar) must give the same result as one-by-one
    X_batch = extract_features(sample, "combined", show_progress=False)
    assert X_batch.shape == (10, 1888), X_batch.shape
    assert np.allclose(X_batch[0], combined_features(sample[0]))
    print("\nextract_features('combined') ->", X_batch.shape, "OK")
