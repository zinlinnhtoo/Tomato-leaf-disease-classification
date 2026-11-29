"""Run the whole project from start to finish.

Steps, in order:
    1. create the output folders                       (src/config.py: ensure_dirs)
    2. get the data: Kaggle download / unzip / copy     (src/download_data.py; safe to run twice)
    3. create the train/val/test split                  (src/data.py: make_splits; an existing split is REUSED)
    4. execute every notebook in order, top to bottom   (all models are trained here, and all figures/tables saved)

The notebooks are executed "in place": their outputs are replaced by the new results, but the written
discussions (markdown cells) stay as they are. If numbers change between runs, the discussions may need updating.

Usage (from the project root):
    venv\\Scripts\\python.exe run_all.py                       everything
    venv\\Scripts\\python.exe run_all.py --skip-data           notebooks only (data and split already exist)
    venv\\Scripts\\python.exe run_all.py --start 04            start at notebook 04_... (skip the earlier ones)
    venv\\Scripts\\python.exe run_all.py --only 05 05b         run only these notebooks
    venv\\Scripts\\python.exe run_all.py --list                show the notebooks and exit

Runtime with a GPU: about 1.5 hours (notebook 02 alone takes about 35 minutes on the CPU).
Without a GPU, the deep-learning notebooks automatically use smaller subsets, but still take much longer.
"""

import argparse
import sys
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbclient.exceptions import CellExecutionError

from src.config import PROJECT_ROOT, ensure_dirs

NOTEBOOK_DIR = PROJECT_ROOT / "notebooks"

# The order matters: later notebooks load models and tables written by earlier ones.
NOTEBOOKS: list[str] = [
    "01_eda.ipynb",                   # exploratory data analysis
    "02_baseline_sklearn.ipynb",      # classical ML (saves models/best_sklearn.joblib)
    "02b_clustering.ipynb",           # K-Means
    "03_dnn_pytorch.ipynb",           # DNN (saves models/dnn.pt)
    "03b_optimizers.ipynb",           # optimiser comparison
    "04_cnn_pytorch.ipynb",           # LeafCNN with / without augmentation (models/cnn_*.pt)
    "04b_transfer_learning.ipynb",    # ResNet18 (models/resnet18.pt)
    "05_evaluation.ipynb",            # the single test-set evaluation of all final models
    "05b_error_analysis.ipynb",       # error analysis, Grad-CAM
    "05c_field_test.ipynb",           # field test + robustness
]


def prepare_data() -> None:
    """Steps 1-3: folders, data download / extraction, and the fixed split."""
    from src.data import make_splits
    from src.download_data import main as download_main

    print("=" * 70 + "\n[1/3] Creating output folders")
    ensure_dirs()
    print("=" * 70 + "\n[2/3] Getting the data (skips work that is already done)")
    download_main()
    print("=" * 70 + "\n[3/3] Train / validation / test split (reused if data/splits.csv exists)")
    splits = make_splits(force=False)
    print(splits["split"].value_counts().to_string())


def run_notebook(name: str, timeout_s: int | None = None) -> float:
    """Execute one notebook from a fresh kernel and save it with its new outputs.

    Args:
        name: File name inside ``notebooks/``.
        timeout_s: Maximum time per cell in seconds (None = no limit).

    Returns:
        Run time in minutes.

    Raises:
        CellExecutionError: If a cell fails. The notebook is still saved, so the
            error message can be inspected in it.
    """
    path = NOTEBOOK_DIR / name
    notebook = nbformat.read(path, as_version=4)
    # A new kernel per notebook ("clean kernel"); the working directory is notebooks/,
    # exactly as when the notebook is opened in Jupyter or PyCharm.
    client = NotebookClient(notebook, timeout=timeout_s, kernel_name="python3",
                            resources={"metadata": {"path": str(NOTEBOOK_DIR)}})
    start = time.perf_counter()
    try:
        client.execute()
    finally:
        nbformat.write(notebook, path)          # save outputs even if a cell failed
    return (time.perf_counter() - start) / 60


def main() -> None:
    """Parse the command-line options and run the selected steps."""
    parser = argparse.ArgumentParser(description="Run the whole plant-disease project in order.")
    parser.add_argument("--skip-data", action="store_true", help="skip download and split (steps 1-3)")
    parser.add_argument("--start", help="start at the notebook whose name begins with this, e.g. 04")
    parser.add_argument("--only", nargs="+", help="run only the notebooks whose names begin with these")
    parser.add_argument("--list", action="store_true", help="list the notebooks in order and exit")
    args = parser.parse_args()

    if args.list:
        for i, name in enumerate(NOTEBOOKS, start=1):
            print(f"{i:>2}. {name}")
        return

    selected = NOTEBOOKS
    if args.start:
        starts = [i for i, n in enumerate(NOTEBOOKS) if n.startswith(args.start)]
        if not starts:
            sys.exit(f"No notebook starts with '{args.start}'. Use --list to see the names.")
        selected = NOTEBOOKS[starts[0]:]
    if args.only:
        selected = [n for n in NOTEBOOKS if any(n.startswith(prefix) for prefix in args.only)]

    total_start = time.perf_counter()
    if not args.skip_data:
        prepare_data()

    timings = []
    for k, name in enumerate(selected, start=1):
        print("=" * 70 + f"\nNotebook {k}/{len(selected)}: {name}", flush=True)
        try:
            minutes = run_notebook(name)
        except CellExecutionError as error:
            print(f"\nFAILED in {name}. The notebook was saved with the error output.\n{error}")
            sys.exit(1)
        timings.append((name, minutes))
        print(f"done in {minutes:.1f} min", flush=True)

    print("=" * 70 + "\nSummary")
    for name, minutes in timings:
        print(f"  {name:<32} {minutes:6.1f} min")
    print(f"Total: {(time.perf_counter() - total_start) / 60:.1f} min")


if __name__ == "__main__":
    main()
