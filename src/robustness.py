"""Helpers for testing the models outside clean lab conditions.

Used by ``notebooks/05c_field_test.ipynb``.

    parse_label_from_filename - "early_blight_01.jpg" -> "early_blight"
    center_square_crop        - crop the central square of a (phone) photo
    leaf_mask                 - rough leaf / background segmentation for PlantVillage images
    add_gaussian_noise        - sensor noise
    gaussian_blur             - out-of-focus / motion blur
    change_brightness         - under- or over-exposure
    random_texture            - a random, smooth, coloured "surface" texture
    replace_background        - blend the background towards a new colour or texture

All image functions take and return uint8 RGB arrays of shape (H, W, 3).
"""

from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter
from scipy import ndimage
from skimage.color import rgb2hsv

# Short names that are accepted in field-test file names, mapped to the real class name
LABEL_ALIASES: dict[str, str] = {"spider_mites": "spider_mites_two_spotted_spider_mite"}


def parse_label_from_filename(path: str | Path, class_names: list[str]) -> str | None:
    """Read the class label from a file name: everything before the LAST underscore.

    ``early_blight_01.jpg`` -> ``early_blight``. Short forms from ``LABEL_ALIASES`` are
    accepted. Matching is case-insensitive.

    Args:
        path: Image file path.
        class_names: The valid class names.

    Returns:
        The class name, or None if the name has no underscore or the part
        before it is not a known class (the image can still be classified,
        just not scored).
    """
    stem = Path(path).stem.lower()
    if "_" not in stem:
        return None
    label = stem.rsplit("_", 1)[0]
    label = LABEL_ALIASES.get(label, label)
    return label if label in class_names else None


def center_square_crop(image: Image.Image) -> Image.Image:
    """Crop the largest centred square from an image.

    PlantVillage images are square. Phone photos are usually 4:3 or 16:9, and
    simply resizing them to a square would squash the leaf, so we crop instead.

    Args:
        image: PIL image of any size.

    Returns:
        The square centre crop.
    """
    width, height = image.size
    side = min(width, height)
    left = (width - side) // 2
    top = (height - side) // 2
    return image.crop((left, top, left + side, top + side))


def leaf_mask(img: np.ndarray, soft_sigma: float = 0.0) -> np.ndarray:
    """Rough leaf/background segmentation for PlantVillage images.

    The grey or black backgrounds are unsaturated, the leaf is saturated. We keep
    saturated, not-too-dark pixels, remove specks, keep the largest connected
    region (the leaf) and fill holes inside it (lesions belong to the leaf).

    Args:
        img: uint8 RGB image.
        soft_sigma: If > 0, blur the mask edge with this Gaussian sigma (in pixels)
            and return a float "alpha" mask in [0, 1]. A soft edge avoids the
            jagged, cut-out look when the background is replaced.

    Returns:
        Boolean mask (True = leaf), or a float alpha mask if ``soft_sigma > 0``.
    """
    hsv = rgb2hsv(img)
    mask = (hsv[..., 1] > 0.18) & (hsv[..., 2] > 0.12)
    mask = ndimage.binary_opening(mask, iterations=1)
    labelled, n_regions = ndimage.label(mask)
    if n_regions > 0:
        region_sizes = ndimage.sum(mask, labelled, range(1, n_regions + 1))
        mask = labelled == (np.argmax(region_sizes) + 1)
        mask = ndimage.binary_fill_holes(mask)
    if soft_sigma > 0:
        return np.clip(ndimage.gaussian_filter(mask.astype(np.float32), sigma=soft_sigma), 0, 1)
    return mask


def add_gaussian_noise(img: np.ndarray, sigma: float, rng: np.random.Generator) -> np.ndarray:
    """Add independent Gaussian noise N(0, sigma²) to every pixel and channel.

    Args:
        img: uint8 RGB image.
        sigma: Noise standard deviation in pixel units (0-255 scale).
        rng: NumPy random generator (for reproducibility).

    Returns:
        Noisy uint8 image (values clipped to 0-255).
    """
    noisy = img.astype(np.float32) + rng.normal(0.0, sigma, size=img.shape)
    return np.clip(noisy, 0, 255).astype(np.uint8)


def gaussian_blur(img: np.ndarray, radius: float) -> np.ndarray:
    """Blur with a Gaussian kernel of the given radius (standard deviation, in pixels)."""
    if radius <= 0:
        return img
    return np.asarray(Image.fromarray(img).filter(ImageFilter.GaussianBlur(radius=radius)))


def change_brightness(img: np.ndarray, factor: float) -> np.ndarray:
    """Multiply all pixel values by ``factor`` (< 1 darker, > 1 brighter), clipped to 0-255."""
    return np.clip(img.astype(np.float32) * factor, 0, 255).astype(np.uint8)


def random_texture(size: int, rng: np.random.Generator) -> np.ndarray:
    """A random coloured surface texture (like soil, wood, cloth or a garden background).

    It is built from smooth random colour blobs (low-resolution noise, enlarged)
    plus fine-grained noise for "grain".

    Args:
        size: Height and width of the texture.
        rng: NumPy random generator.

    Returns:
        uint8 RGB texture of shape (size, size, 3).
    """
    base_colour = rng.uniform(30, 220, size=3)
    blobs = rng.normal(0, 45, size=(6, 6, 3))
    blobs = np.stack([ndimage.zoom(blobs[..., c], size / 6, order=3) for c in range(3)], axis=-1)[:size, :size]
    grain = rng.normal(0, 18, size=(size, size, 3))
    return np.clip(base_colour + blobs + grain, 0, 255).astype(np.uint8)


def replace_background(img: np.ndarray, alpha_mask: np.ndarray, new_background: np.ndarray,
                       strength: float) -> np.ndarray:
    """Blend the background towards a new background, leaving the leaf unchanged.

    ``strength`` = 0 keeps the original background, 1 replaces it completely.

        new_bg_pixels = (1 - strength) * old + strength * new
        output        = leaf_alpha * img + (1 - leaf_alpha) * new_bg_pixels

    Args:
        img: uint8 RGB image.
        alpha_mask: Float leaf mask in [0, 1] (1 = leaf), e.g. ``leaf_mask(img, soft_sigma=1.5)``.
        new_background: uint8 RGB image of the same size, or a single colour of shape (3,).
        strength: Blend strength in [0, 1].

    Returns:
        uint8 image with the modified background.
    """
    image = img.astype(np.float32)
    background = (1 - strength) * image + strength * np.broadcast_to(new_background, img.shape).astype(np.float32)
    alpha = alpha_mask[..., None]
    return np.clip(alpha * image + (1 - alpha) * background, 0, 255).astype(np.uint8)
