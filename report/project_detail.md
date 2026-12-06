# Plant Leaf Disease Detection — Project Detail Report

A file-by-file and function-level walkthrough of the project: what each file does, which functions matter most, and
which files have the most impact on the final results. For installation and how to run the project, see the
[README](../README.md).

---

## 1. Project overview

LeafCNN with augmentation is the pre-registered best model (highest validation macro-F1, 98.77%) and scores 99.05%
test accuracy. ResNet18 scores highest on test (99.30%, 19 errors in 2,724 images), but McNemar's test finds no
significant difference between the CNNs and ResNet18. Classical SVM on colour features reaches 96.22%; the
fully-connected DNN trails at 88.40%.

The project compares classical machine learning with deep learning for tomato leaf disease classification. Every
model is trained and tested on one shared, stratified split, so the comparison is fair.

| Item | Value |
| --- | --- |
| Dataset | PlantVillage (Kaggle `abdallahalidev/plantvillage-dataset`), "color" version |
| Scope | 10 tomato classes (9 diseases + healthy), 18,160 images |
| Largest / smallest class | yellow_leaf_curl_virus 29.5% / mosaic_virus 2.1% |
| Split | 70 / 15 / 15 stratified, seed 42: 12,712 train, 2,724 val, 2,724 test |
| Saved split | `data/splits.csv`, reused by every model |
| Language and libraries | Python, NumPy, pandas, scikit-learn, scikit-image, PyTorch, torchvision, grad-cam, Gradio |

The four model families compared:

1. **Classical ML** on hand-crafted features (colour, texture, HOG, raw pixels): Logistic Regression, SVM-RBF,
   Random Forest, KNN.
2. **Fully-connected DNN** on flattened 64x64 pixels (PyTorch).
3. **LeafCNN**, a 4-block CNN trained from scratch on 128x128 images, with and without augmentation.
4. **ResNet18** pretrained on ImageNet and fine-tuned at 224x224.

Extras: K-Means clustering, an optimiser comparison, Grad-CAM explanations, robustness tests, a field test on real
photos, and a Gradio web demo (`app.py`).

---

## 2. Folder structure and pipeline

The project runs as one pipeline: data is downloaded and split once, two model branches train on that split, and a
single evaluation notebook scores every model on the test set.

```
 PlantVillage dataset         src/download_data.py            make_splits()  (src/data.py)
 Kaggle, color version  ───►  copies Tomato___* folders  ───►  stratified 70/15/15, seed 42
 data/raw/                    to data/tomato/, 10 classes      saved to data/splits.csv
                                                                      │
                                     same images for every model      │
                     ┌────────────────────────────────────────────────┴───────────┐
                     ▼                                                            ▼
 Classical ML branch                                       Deep learning branch
 src/features.py: colour, texture, HOG, raw pixels         src/models.py: DNN, LeafCNN, ResNet18
 notebooks 02, 02b                                         src/train.py fit(): early stop on validation
 LogReg, SVM, Random Forest, KNN, K-Means                  notebooks 03, 03b, 04, 04b
                     │                                                            │
                     └──────────────────────────┬─────────────────────────────────┘
                                                ▼
                          05_evaluation.ipynb + src/evaluate.py
                          best model fixed on validation first
                          test set used once: metrics, confidence intervals, McNemar
                                                │  trained weights in models/
                     ┌──────────────────────────┼─────────────────────────────┐
                     ▼                          ▼                             ▼
             05b_error_analysis          05c_field_test                  app.py
             misclassified images,       own photos, noise, blur         Gradio demo: top-3 classes,
             Grad-CAM, background swap   uses src/robustness.py          Grad-CAM heatmap, advice

 Used by every step: src/config.py (paths, seed, sizes, get_device) and src/utils.py (set_seed, save_figure)
```

Outputs land in fixed folders: `data/` (images, `splits.csv`, feature caches), `models/` (`.pt` and `.joblib`
weights), `results/figures/` (PNG, 150 dpi) and `results/tables/` (CSV). `run_all.py` runs the whole chain in this
order.

---

## 3. File-by-file description

The code splits into reusable modules in `src/` (about 2,100 lines), ten notebooks that run the experiments in order,
and two top-level scripts. Notebooks import from `src/` and never repeat its logic.

### Source modules (`src/`)

| File | Lines | What it does |
| --- | --- | --- |
| `src/config.py` | 134 | Single source of every path, seed (42), image size (64 / 128 / 224), split ratio, batch size (32), ImageNet mean/std and figure DPI. Provides `get_device()` and `ensure_dirs()`. |
| `src/utils.py` | 60 | `set_seed()` seeds Python, NumPy and PyTorch; `save_figure()` saves plots to `results/figures/` at 150 dpi. |
| `src/download_data.py` | 279 | Gets PlantVillage (existing folder, local zip, or Kaggle API), finds the `color` folder, copies only the `Tomato___*` classes to `data/tomato/<clean_name>/`. Safe to re-run. |
| `src/data.py` | 393 | Builds and saves the one stratified 70/15/15 split; PyTorch `LeafDataset`, transforms and augmentation; seeded DataLoaders; cached NumPy arrays for scikit-learn. |
| `src/features.py` | 355 | Hand-crafted features: HSV colour histogram (96), colour moments (18), GLCM texture (10), HOG (1,764), raw 32x32 pixels (3,072), and the combined vector (1,888). Caches results on disk. |
| `src/models.py` | 215 | `DNN` (MLP, 6.4M params), `LeafCNN` (4 conv blocks, 391k params), `build_resnet18()` (11.2M params), freeze/unfreeze helper, parameter counter. |
| `src/train.py` | 277 | One training loop for all PyTorch models: `train_one_epoch`, `evaluate`, `fit` (best-model saving + early stopping on validation), `plot_history`. |
| `src/evaluate.py` | 252 | Test-time predictions, accuracy and macro P/R/F1, inference timing, Wilson and bootstrap confidence intervals, McNemar's test. |
| `src/robustness.py` | 167 | Field-test helpers: filename labels, centre crop, leaf mask, noise, blur, brightness, random textures and background replacement. |

### Notebooks (`notebooks/`, run in this order)

| Notebook | Purpose | Main outputs |
| --- | --- | --- |
| `01_eda.ipynb` | Class counts, sample images, colour statistics, PCA "eigenleaves" (train split only) | `eda_*.png`, `eda_class_counts.csv` |
| `02_baseline_sklearn.ipynb` | 4 classifiers x 5 feature sets, grid search with CV on train, chosen on val, one test run of the winner | `sklearn_val_results.csv`, `models/best_sklearn.joblib` |
| `02b_clustering.ipynb` | K-Means on colour features; ARI/NMI against true labels; elbow and silhouette | `clustering_*.csv/png` |
| `03_dnn_pytorch.ipynb` | Maths of forward pass, softmax, cross-entropy, backprop; trains the DNN | `models/dnn.pt`, `dnn_*` |
| `03b_optimizers.ipynb` | SGD vs momentum vs RMSprop vs Adam, learning-rate sweep, Rosenbrock paths | `optimizer_comparison.csv`, `opt_*.png` |
| `04_cnn_pytorch.ipynb` | Convolution by hand, LeafCNN with and without augmentation, filters and feature maps | `models/cnn_noaug.pt`, `models/cnn_aug.pt` |
| `04b_transfer_learning.ipynb` | ResNet18: stage 1 frozen backbone, stage 2 full fine-tuning | `models/resnet18.pt`, `transfer_vs_cnn.csv` |
| `05_evaluation.ipynb` | The single test evaluation of every final model; best model fixed from validation first | `final_comparison.csv`, `final_mcnemar_pairs.csv`, `final_accuracy_ci.csv` |
| `05b_error_analysis.ipynb` | Misclassified images, confused pairs, calibration, Grad-CAM, background-swap test | `errors_*`, `gradcam_*` |
| `05c_field_test.ipynb` | Own phone photos plus simulated noise, blur, brightness and background changes | `robustness_results.csv`, `robustness_*.png` |

### Top-level files

| File | What it does |
| --- | --- |
| `run_all.py` | Reproduces the whole project: folders, data, split, then runs every notebook in a clean kernel. Options `--skip-data`, `--start`, `--only`, `--list`. |
| `app.py` | Gradio web demo: upload a leaf photo, get top-3 classes, a Grad-CAM heatmap, a disease description, and a warning below 50% confidence. Loads ResNet18, or LeafCNN if missing. |
| `requirements.txt` | Python dependencies (NumPy, scikit-learn, scikit-image, PyTorch, torchvision, grad-cam, Gradio, Kaggle and others). |
| `README.md` | Setup, how to run, and project summary. |
| `CLAUDE.md` | Coding conventions and evaluation rules for the project. |
| `data/field_test/README.md` | How to name and add your own photos for the field test. |

Generated folders (not in git): `data/` (images, `splits.csv`, caches) and `models/` (`.pt` and `.joblib` weights).
Committed results: 43 figures in `results/figures/` and 34 CSV tables in `results/tables/`.

---

## 4. Most important functions

A small set of functions carries the project: `make_splits` guarantees a fair comparison, the loader and feature
functions build every input, `fit` trains all three networks, and the evaluation functions turn predictions into
conclusions that hold up statistically.

### Data and fairness

| Function | File | Input → output | Why it matters |
| --- | --- | --- | --- |
| `make_splits()` | `src/data.py` | image folders → `data/splits.csv` (path, label, split) | Calls `train_test_split` twice with `stratify=labels` and seed 42 to get 70/15/15. Saved once and reloaded, so every model sees identical images. Asserts no image is in two splits (no leakage). |
| `set_seed()` | `src/utils.py` | seed → seeded RNGs | Seeds `random`, NumPy, PyTorch CPU/GPU and makes cuDNN deterministic, so results reproduce. |
| `get_transforms()` | `src/data.py` | image size, augment flag → torchvision pipeline | Resize, tensor, ImageNet normalisation. With `augment=True` (train only): flips, ±20° rotation, small colour jitter to reduce overfitting. |
| `get_dataloaders()` | `src/data.py` | size, batch → train/val/test loaders | Augmentation on train only, seeded shuffle, `drop_last=True` so a tiny last batch does not distort BatchNorm statistics. |
| `load_images_as_numpy()` | `src/data.py` | split, size → `X (N,H,W,3)`, `y` | Gives scikit-learn the same images as PyTorch, with bilinear resizing and an `.npz` cache checked against `splits.csv`. |

### Features for classical ML

| Function | File | Output length | Why it matters |
| --- | --- | --- | --- |
| `color_histogram()` | `src/features.py` | 96 | 32-bin HSV histogram per channel. The single most useful hand-crafted feature: SVM on it reaches 96.3% validation accuracy. |
| `texture_features()` | `src/features.py` | 10 | GLCM contrast, dissimilarity, homogeneity, energy, correlation at distances 1 and 3, averaged over 4 angles. |
| `hog_features()` | `src/features.py` | 1,764 | Histogram of oriented gradients on 64x64 greyscale: edges and shapes. |
| `load_features()` | `src/features.py` | `(X, y)` | Extracts any feature set for a split and caches it, so the 20 model/feature grid runs fast. |

### Models and training

| Function / class | File | Why it matters |
| --- | --- | --- |
| `LeafCNN` | `src/models.py` | Four Conv3x3 → BatchNorm → ReLU → MaxPool blocks (32→256 channels), global average pooling, dropout, linear. 391k parameters and the pre-registered best model. |
| `DNN` | `src/models.py` | Flatten → (Linear, BatchNorm, ReLU, Dropout) x2 → Linear. 6.4M parameters; shows why ignoring spatial structure fails (88.4%). |
| `build_resnet18()` + `set_backbone_trainable()` | `src/models.py` | Loads ImageNet ResNet18, swaps `fc` for a 10-class layer; freezes the backbone for stage 1, unfreezes it for fine-tuning. |
| `fit()` | `src/train.py` | The shared training loop for all three networks: trains each epoch, evaluates on validation, keeps the best weights, early-stops, writes `.pt` and `.json` history. Uses validation only, never test. |

### Evaluation and explanation

| Function | File | Why it matters |
| --- | --- | --- |
| `classification_metrics()` | `src/evaluate.py` | Accuracy plus macro precision, recall and F1, so the small mosaic_virus class (2.1%) counts as much as the large ones. |
| `wilson_interval()` / `bootstrap_interval()` | `src/evaluate.py` | 95% confidence intervals for test accuracy; show that the top three models overlap. |
| `mcnemar_test()` | `src/evaluate.py` | Paired test on images where two models disagree. Confirms deep models beat SVM and DNN, and that CNN vs ResNet18 is not significant (p = 0.34–0.41). |
| `predict()` | `app.py` | Centre-crops the upload, runs the model, returns top-3 probabilities, a Grad-CAM overlay, disease advice and a low-confidence warning. |
| `replace_background()` + `leaf_mask()` | `src/robustness.py` | Swap the background while keeping the leaf. Exposed that the CNN partly relies on the background (most classes drop sharply on a black background). |

---

## 5. Files with the most impact

`src/data.py` has the most impact: if its split were wrong or leaked, every number in the project would be invalid.
The ranking below orders files by how much of the final result depends on them.

| Rank | File | Impact on the project |
| --- | --- | --- |
| 1 | `src/data.py` | Defines the one stratified split and all inputs. All 5 final models and 20 classical combinations depend on it; the no-overlap assertion protects against leakage. |
| 2 | `src/train.py` | `fit()` trains the DNN, both LeafCNNs and ResNet18. Its validation-only early stopping and best-weight restore decide which weights reach the test set. |
| 3 | `src/models.py` | Holds the winning architecture. LeafCNN reaches 99.05% with 391k parameters, 28x fewer than ResNet18 (11.2M). |
| 4 | `notebooks/05_evaluation.ipynb` | The only place the deep models touch the test set. Fixes the best model from validation first, then produces `final_comparison.csv`, confidence intervals and McNemar tests: the headline results of the report. |
| 5 | `src/features.py` | Makes classical ML competitive: colour histograms lift SVM from 88.5% (raw pixels) to 96.3% validation accuracy. Carries the classical half of the comparison. |
| 6 | `src/evaluate.py` | Turns accuracy differences into statistical claims (Wilson, bootstrap, McNemar), which separate "higher" from "significantly higher". |
| 7 | `notebooks/05b_error_analysis.ipynb` + `src/robustness.py` | The most important critical finding: Grad-CAM and background swaps show the model partly uses the background, and noise or blur drops accuracy sharply. This sets the limits of the 99% result. |
| 8 | `src/config.py` + `src/utils.py` | Keep every experiment consistent and reproducible: one seed, one set of paths and sizes, one device rule. |
| 9 | `run_all.py` | Re-creates every model, figure and table from scratch in about 1.5 hours on a GPU. |
| 10 | `app.py` | Shows the work in a usable form: prediction, Grad-CAM heatmap and advice in a browser. |

---

## 6. Results and how to reproduce

![Test accuracy with 95% confidence intervals for the five final models](../results/figures/final_accuracy_ci.png)

| Model | Input | Test accuracy | 95% Wilson CI | Test errors | Parameters |
| --- | --- | ---: | --- | ---: | ---: |
| ResNet18 | 224x224 image | 99.30% | 98.91–99.55% | 19 | 11.2M |
| LeafCNN (no aug) | 128x128 image | 99.08% | 98.65–99.38% | 25 | 391k |
| **LeafCNN (aug)**, best on validation | 128x128 image | **99.05%** | 98.61–99.35% | 26 | 391k |
| SVM-RBF + colour | 96 colour features | 96.22% | 95.43–96.87% | 103 | – |
| DNN | raw 64x64 pixels | 88.40% | 87.14–89.55% | 316 | 6.4M |

Source: `results/tables/final_comparison.csv` and `results/tables/final_accuracy_ci.csv` (test set, 2,724 images).

The three deep image models overlap within their 95% intervals; McNemar's test confirms they are not significantly
different (p = 0.34–1.0), while all three beat the SVM and DNN (p < 0.005 after Bonferroni correction). Other key
findings:

- **Features matter most for classical ML.** On validation, colour histograms beat combined features (96.3% vs 90.9%)
  and raw pixels (88.5%) with SVM.
- **Augmentation did not help on clean test images** (99.05% vs 99.08%), but the augmented CNN was far more robust to
  noise than ResNet18 (92.3% vs 42.4% at noise σ = 20).
- **The model partly relies on the background.** With a black background, test accuracy for most classes collapses
  (healthy 99.6% → 0.8%) and predictions shift to late_blight.
- **K-Means does not rediscover the diseases** (ARI 0.19 with k = 10 on colour features).
- **Training cost:** LeafCNN trains in 6.2 min and predicts in 0.86 ms per image on GPU; ResNet18 takes 8.5 min and
  3.4 ms.

### Reproducing the project

1. Create a virtual environment and install `requirements.txt` (install the CUDA build of PyTorch for a GPU).
2. Set up the Kaggle API token, or place the PlantVillage zip in `data/raw/`.
3. From the project root run `python run_all.py`. It downloads the data, creates or reuses `data/splits.csv`, and
   executes all ten notebooks in order (about 1.5 hours on a GPU).
4. Use `python run_all.py --skip-data --start 04` to rerun from a given notebook.
5. Start the demo with `python app.py` and open http://127.0.0.1:7860.

---

## AI use

This walkthrough was drafted with Claude (Anthropic), an AI assistant, from the project's code and result tables, and
then reviewed by me. See the "AI use" section of the [README](../README.md) for how AI was used in the project as a
whole.
