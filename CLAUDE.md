# CLAUDE.md

## Project

**Plant Leaf Disease Detection: Comparing Classical Machine Learning and Deep Learning** — a university term project.

- **Dataset:** PlantVillage (Kaggle: `abdallahalidev/plantvillage-dataset`), **"color"** version, **tomato classes only** (10 classes, ~18k images). Folder names start with `Tomato___`.
- **Goal:** compare, on the *same* stratified train/val/test split (70/15/15, seed 42):
  1. Classical ML on hand-crafted features (e.g. color histograms, HOG, LBP, texture stats): Logistic Regression, SVM, Random Forest, KNN (scikit-learn)
  2. A fully-connected DNN (PyTorch)
  3. A CNN trained from scratch (PyTorch)
  4. Transfer learning with ResNet18 (torchvision)
- **Extras:** Grad-CAM visualisations (`grad-cam`), a Gradio demo in `app.py`.
- **Course topics** the project should demonstrate: Python, calculus, linear algebra, optimization, probability/statistics, scikit-learn classification/clustering, PyTorch DNN/CNN.

## The user is a student

Write code that is **clear and well commented rather than clever**. Prefer explicit loops and named intermediate variables over dense one-liners. Explain *why* in comments, especially for ML concepts (e.g. why we normalise, why we stratify). Avoid unnecessary abstractions, frameworks, or heavy class hierarchies.

## Folder structure

```
data/              # gitignored - raw Kaggle download, processed images, split CSVs
notebooks/         # Jupyter notebooks (EDA, experiments, analysis)
src/               # reusable Python modules
  config.py        # ALL paths, seeds, image sizes, split ratios, batch size, get_device()
  utils.py         # set_seed() and other helpers
models/            # gitignored - saved model weights (.pt) and sklearn models (.joblib)
results/figures/   # all plots (PNG, dpi=150)
results/tables/    # all metrics (CSV)
report/            # final written report
app.py             # Gradio demo
```

## Coding conventions

- **Type hints** on all function signatures.
- **Docstrings** (Google style) on every module and function.
- **Import settings from `src/config.py`** — never hard-code paths, seeds, image sizes, or ratios.
- **Fixed seed everywhere:** call `set_seed()` from `src/utils.py` at the start of every script/notebook; also pass `random_state=RANDOM_SEED` to scikit-learn and seed DataLoader generators.
- **Figures:** save every figure to `results/figures/` with `dpi=150` (`config.FIGURE_DPI`), using descriptive filenames.
- **Metrics:** save to `results/tables/` as CSV (e.g. accuracy, macro-F1, per-class precision/recall).
- **Device:** use `get_device()` (cuda → mps → cpu), never assume a GPU.
- **Run from the project root**, importing as `from src.config import ...`.

## Evaluation rules (important)

- **Never use the test set for tuning** — not for hyperparameters, early stopping, feature selection, or model selection. Use the validation set (or cross-validation on train) for all of that.
- The test set is evaluated **once per final model**, at the end.
- All models must use the **same split** (saved once to `data/splits/`, then reused).
- Fit scalers / PCA / feature normalisation on **train only**, then apply to val/test.
