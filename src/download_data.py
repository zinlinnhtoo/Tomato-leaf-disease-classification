"""Download PlantVillage and extract the tomato classes into data/tomato/.

Steps:
    1. Make sure the dataset is available locally. In order of preference:
         a) an already-extracted "color" folder anywhere under data/  -> use it
         b) a downloaded zip file in data/raw/                        -> unzip it
         c) otherwise, download it with the Kaggle API into data/raw/
    2. Search for the "color" folder (the zip layout can vary, so we don't
       hard-code its location).
    3. Copy only the Tomato___* class folders to data/tomato/<clean_name>/.
    4. Print a table of class names and image counts.

The script is safe to run many times: every step is skipped if it was already
done, and partially copied folders are completed rather than duplicated.

Run from the project root:
    python -m src.download_data
"""

import os
import re
import shutil
import sys
import zipfile
from pathlib import Path

from src.config import CLASS_PREFIX, DATA_DIR, KAGGLE_DATASET, RAW_DIR, TOMATO_DIR

# File extensions we count as images (compared in lower case).
IMAGE_EXTENSIONS: set[str] = {".jpg", ".jpeg", ".png"}

KAGGLE_SETUP_HELP = f"""
==========================================================================
 Kaggle API is not configured
==========================================================================
Option A - set up the Kaggle API (recommended)
  1. Log in at https://www.kaggle.com and open Settings
     (click your profile picture -> Settings).
  2. In the "API" section click "Create New Token".
     This downloads a file called kaggle.json.
  3. Move kaggle.json to:
       Windows      : C:\\Users\\<your-username>\\.kaggle\\kaggle.json
       macOS / Linux: ~/.kaggle/kaggle.json
     On macOS / Linux also restrict its permissions:
       chmod 600 ~/.kaggle/kaggle.json
  4. Make sure the kaggle package is installed (pip install kaggle),
     then run this script again.

Option B - download the zip manually
  1. Open https://www.kaggle.com/datasets/{KAGGLE_DATASET}
  2. Click "Download" (you must be logged in). The zip is about 2 GB.
  3. Put the .zip file in:  {RAW_DIR}
     (you can also extract it anywhere inside {DATA_DIR})
  4. Run this script again - it will find and unzip it automatically.

Never commit kaggle.json to git: it is your personal API key.
==========================================================================
"""


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def count_images(folder: Path) -> int:
    """Count the image files directly inside ``folder`` (not recursive)."""
    return sum(1 for f in folder.iterdir() if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS)


def clean_class_name(folder_name: str) -> str:
    """Turn a PlantVillage folder name into a short, clean class name.

    Examples:
        "Tomato___Early_blight"                         -> "early_blight"
        "Tomato___healthy"                              -> "healthy"
        "Tomato___Tomato_Yellow_Leaf_Curl_Virus"        -> "yellow_leaf_curl_virus"
        "Tomato___Spider_mites Two-spotted_spider_mite" -> "spider_mites_two_spotted_spider_mite"

    Args:
        folder_name: Original folder name, starting with "Tomato".

    Returns:
        Lower-case name using only letters, digits and underscores.
    """
    name = folder_name.lower()
    # Remove the leading "tomato" plus any underscores after it (e.g. "tomato___").
    name = re.sub(r"^tomato_*", "", name)
    # Some classes repeat the word: "Tomato___Tomato_mosaic_virus" -> remove it again.
    name = re.sub(r"^tomato_*", "", name)
    # Replace spaces, hyphens and any other odd characters with underscores.
    name = re.sub(r"[^a-z0-9]+", "_", name)
    # Remove leading/trailing underscores left over from the replacements.
    return name.strip("_")


def kaggle_credentials_exist() -> bool:
    """Check whether Kaggle credentials can be found, without reading them.

    The Kaggle API looks for either the environment variables
    KAGGLE_USERNAME + KAGGLE_KEY, or a kaggle.json file in the folder given by
    KAGGLE_CONFIG_DIR (default: ~/.kaggle).
    """
    if os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"):
        return True
    config_dir = Path(os.environ.get("KAGGLE_CONFIG_DIR", Path.home() / ".kaggle"))
    return (config_dir / "kaggle.json").is_file()


# ---------------------------------------------------------------------------
# Step 1: make sure the raw dataset is on disk
# ---------------------------------------------------------------------------
def find_color_dir(search_root: Path) -> Path | None:
    """Search ``search_root`` for the PlantVillage "color" folder.

    A folder counts as the right one if it is named "color" and contains at
    least one class folder starting with "Tomato". If several match (e.g. the
    zip was extracted twice), we take the one with the shortest path.

    Args:
        search_root: Folder to search recursively.

    Returns:
        Path to the "color" folder, or None if it was not found.
    """
    candidates = []
    for path in search_root.rglob("color"):
        # Skip our own output folder, and anything that is not a directory.
        if not path.is_dir() or TOMATO_DIR in path.parents:
            continue
        has_tomato = any(child.is_dir() and child.name.startswith("Tomato") for child in path.iterdir())
        if has_tomato:
            candidates.append(path)

    if not candidates:
        return None
    candidates.sort(key=lambda p: len(p.parts))
    return candidates[0]


def unzip_local_archives() -> bool:
    """Extract any .zip files found in data/raw/.

    Returns:
        True if at least one zip was extracted.
    """
    zips = sorted(RAW_DIR.glob("*.zip"))
    for zip_path in zips:
        print(f"Extracting {zip_path.name} (this can take a few minutes)...")
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(RAW_DIR)
    return len(zips) > 0


def download_with_kaggle() -> None:
    """Download and unzip the dataset into data/raw/ using the Kaggle API.

    Exits the program with setup instructions if the API is not configured.
    """
    if not kaggle_credentials_exist():
        print(KAGGLE_SETUP_HELP)
        sys.exit(1)

    try:
        # Imported here (not at the top) because importing kaggle immediately
        # tries to log in, and fails if there are no credentials.
        from kaggle.api.kaggle_api_extended import KaggleApi
    except ImportError:
        print("The 'kaggle' package is not installed. Run:  pip install kaggle")
        print(KAGGLE_SETUP_HELP)
        sys.exit(1)

    api = KaggleApi()
    try:
        api.authenticate()
    except Exception as error:  # the library raises different errors across versions
        print(f"Kaggle authentication failed: {error}")
        print(KAGGLE_SETUP_HELP)
        sys.exit(1)

    print(f"Downloading {KAGGLE_DATASET} to {RAW_DIR} (about 2 GB)...")
    api.dataset_download_files(KAGGLE_DATASET, path=str(RAW_DIR), unzip=True, quiet=False)


def get_color_dir() -> Path:
    """Return the "color" folder, downloading/extracting the dataset if needed."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    # a) Already extracted somewhere under data/?
    color_dir = find_color_dir(DATA_DIR)
    if color_dir is not None:
        print(f"[skip] Dataset already present: {color_dir}")
        return color_dir

    # b) A manually downloaded zip in data/raw/?  c) Otherwise use the Kaggle API.
    if not unzip_local_archives():
        download_with_kaggle()

    color_dir = find_color_dir(DATA_DIR)
    if color_dir is None:
        print(f"Could not find a 'color' folder with Tomato classes under {DATA_DIR}.")
        print("Check that the download/extraction finished correctly.")
        sys.exit(1)
    return color_dir


# ---------------------------------------------------------------------------
# Step 2: copy the tomato classes
# ---------------------------------------------------------------------------
def copy_tomato_classes(color_dir: Path) -> dict[str, int]:
    """Copy every Tomato class folder to data/tomato/<clean_name>/.

    Files that already exist in the destination with the same size are
    skipped, so an interrupted copy can simply be restarted.

    Args:
        color_dir: The PlantVillage "color" folder.

    Returns:
        Dictionary mapping clean class name -> number of images copied there.
    """
    TOMATO_DIR.mkdir(parents=True, exist_ok=True)
    source_folders = sorted(d for d in color_dir.iterdir() if d.is_dir() and d.name.startswith("Tomato"))

    counts: dict[str, int] = {}
    for source in source_folders:
        class_name = clean_class_name(source.name)
        target = TOMATO_DIR / class_name
        target.mkdir(exist_ok=True)

        n_source = count_images(source)
        if count_images(target) == n_source:
            print(f"[skip] {class_name:<40} already copied")
        else:
            print(f"[copy] {source.name}  ->  tomato/{class_name}")
            for file in source.iterdir():
                if not file.is_file() or file.suffix.lower() not in IMAGE_EXTENSIONS:
                    continue
                destination = target / file.name
                # Skip files that were already copied completely.
                if destination.exists() and destination.stat().st_size == file.stat().st_size:
                    continue
                shutil.copy2(file, destination)

        counts[class_name] = count_images(target)

    # Sanity check: two different folders must never map to the same clean name.
    if len(counts) != len(source_folders):
        print("WARNING: some class names collided after cleaning - check clean_class_name().")
    return counts


# ---------------------------------------------------------------------------
# Step 3: summary
# ---------------------------------------------------------------------------
def print_summary(counts: dict[str, int]) -> None:
    """Print a table of class names, image counts and percentages."""
    total = sum(counts.values())
    print()
    print(f"{'Class':<40}{'Images':>8}{'Share':>9}")
    print("-" * 57)
    # Sort from largest to smallest class, so class imbalance is easy to see.
    for name, n in sorted(counts.items(), key=lambda item: item[1], reverse=True):
        print(f"{name:<40}{n:>8}{n / total:>9.1%}")
    print("-" * 57)
    print(f"{'TOTAL (' + str(len(counts)) + ' classes)':<40}{total:>8}{1:>9.0%}")
    print(f"\nImages are in: {TOMATO_DIR}")


def main() -> None:
    """Run all steps: get data, copy tomato classes, print summary."""
    color_dir = get_color_dir()
    counts = copy_tomato_classes(color_dir)
    if not counts:
        print(f"No folders starting with '{CLASS_PREFIX}' found in {color_dir}.")
        sys.exit(1)
    print_summary(counts)


if __name__ == "__main__":
    main()
