# Plant Leaf Disease Detection: Comparing Classical Machine Learning and Deep Learning

University term project. We classify **tomato leaf images into 10 classes** (9 diseases + healthy) and compare four
families of models on the **same** data split: classical machine learning on hand-crafted features, a fully connected
neural network, a CNN trained from scratch, and transfer learning with ResNet18. We then look beyond test accuracy:
statistical significance, Grad-CAM explanations, a shortcut found in the data, and robustness to real-world conditions.

**Course topics covered:** Python · linear algebra (PCA, convolution as a dot product) · calculus (backpropagation,
Grad-CAM) · optimisation (SGD, momentum, RMSprop, Adam, learning rates, Rosenbrock) · probability and statistics
(cross-entropy as likelihood, confidence intervals, McNemar's test, calibration) · scikit-learn classification and
clustering · PyTorch DNN / CNN.

**Detailed walkthrough:** see [report/project_detail.md](report/project_detail.md) for a file-by-file description,
the most important functions, and which files have the most impact on the results.

---

## Results

### Test set (2 724 images, evaluated once per final model)

All numbers come from `results/tables/final_comparison.csv` (notebook 05). The 95% confidence intervals are Wilson
intervals; train times are on an RTX 4050 Laptop GPU (SVM: CPU); inference is batch size 1 on the laptop CPU.

| Model | Input | Test accuracy [95% CI] | Test macro-F1 | Errors (of 2 724) | Parameters | Train time | CPU ms / image |
|---|---|---|---:|---:|---:|---:|---:|
| **ResNet18** (ImageNet, fine-tuned) | 224×224 image | **0.993** [0.989, 0.996] | **0.990** | **19** | 11.2 M | 8.5 min | 14.8 |
| LeafCNN, no augmentation | 128×128 image | 0.991 [0.986, 0.994] | 0.989 | 25 | 0.39 M | 4.7 min | 2.9 |
| LeafCNN, with augmentation ¹ | 128×128 image | 0.990 [0.986, 0.993] | 0.987 | 26 | 0.39 M | 6.2 min | 3.0 |
| SVM (RBF) + colour histogram ² | 96 colour features | 0.962 [0.954, 0.969] | 0.956 | 103 | — | 6 s | 1.7 |
| DNN (512-256) | 64×64 pixels | 0.884 [0.871, 0.895] | 0.850 | 316 | 6.4 M | 2.1 min | 1.0 |

¹ Our **pre-registered best model**, chosen on the validation set before the test set was used.
² Best of 20 classical combinations (4 classifiers × 5 feature sets), chosen on the validation set.

![Test accuracy and macro-F1](results/figures/final_test_accuracy_f1.png)

**Main findings:**

1. **Convolutional networks win clearly: ≈ 99% vs. 96% for the best classical model.** The CNN makes 4× fewer errors than
   the SVM (McNemar's exact test: p = 2.2 × 10⁻¹⁴). A fully connected network on raw pixels is the weakest model (88%).
2. **The three CNNs are statistically tied.** ResNet18 has the highest score, but LeafCNN vs. ResNet18 gives p = 0.34.
   LeafCNN reaches the same accuracy with 28× fewer parameters and is 5× faster on a CPU.
3. **Colour is the most useful hand-crafted feature.** A 96-number HSV histogram beats HOG, texture, raw pixels and even all
   features combined. Combining features hurt SVM and KNN, because 1 764 weak HOG features drown out the colour signal.
4. **Optimisation:** momentum, RMSprop and Adam all train the network faster than plain SGD, and the learning rate matters
   more than the choice between them (notebook 03b).
5. **The models learned a shortcut.** Grad-CAM shows the CNN looking at the lesions for most diseases, but for the
   late-blight photos taken on black cloth it looks at the background. Painting the background of other leaves black turns
   **73%** of them into "late blight" (notebook 05b).
6. **99% does not transfer to the real world.** Replacing the grey background with random colours drops LeafCNN to 19% and
   ResNet18 to 52%. Dim light, blur and noise also hurt a lot. The pretrained ResNet18 is clearly the more robust model,
   and it is the model the demo app uses (notebook 05c).

![Background swap](results/figures/gradcam_background_swap.png)

![Robustness curves](results/figures/robustness_curves.png)

---

## Dataset

[PlantVillage](https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset) (Kaggle), **"color"** version,
**tomato classes only**: 18 160 images of single leaves photographed in a lab, 256×256 RGB.

| Class | Train | Val | Test | Total | Share |
|---|---:|---:|---:|---:|---:|
| yellow leaf curl virus | 3 750 | 804 | 803 | 5 357 | 29.5% |
| bacterial spot | 1 489 | 319 | 319 | 2 127 | 11.7% |
| late blight | 1 336 | 287 | 286 | 1 909 | 10.5% |
| septoria leaf spot | 1 240 | 265 | 266 | 1 771 | 9.8% |
| spider mites (two-spotted) | 1 173 | 251 | 252 | 1 676 | 9.2% |
| healthy | 1 114 | 239 | 238 | 1 591 | 8.8% |
| target spot | 983 | 210 | 211 | 1 404 | 7.7% |
| early blight | 700 | 150 | 150 | 1 000 | 5.5% |
| leaf mold | 666 | 143 | 143 | 952 | 5.2% |
| mosaic virus | 261 | 56 | 56 | 373 | 2.1% |

- **Split:** stratified 70 / 15 / 15 (seed 42), created once and saved to `data/splits.csv`. Every model uses it.
- **Imbalance:** the largest class is 14× the smallest, so we report **macro-F1** alongside accuracy.
- **Evaluation rules:** tuning, early stopping and model selection use the **validation** set only. The test set is
  used once per final model, in notebook 05.

## Methods

| # | Family | Models | Input |
|---|---|---|---|
| 1 | Classical ML | Logistic Regression, SVM (RBF), Random Forest, KNN, each tuned with `GridSearchCV` | 5 hand-crafted feature sets from 64×64 images (HSV colour histogram, colour moments, GLCM texture, HOG, raw pixels, and all of them combined) |
| 2 | Deep neural network | Fully connected 12288 → 512 → 256 → 10 (BatchNorm, Dropout), 6.4M parameters | flattened 64×64 pixels |
| 3 | CNN from scratch | `LeafCNN`: 4 × (Conv3×3 → BN → ReLU → MaxPool), global average pooling, 0.39M parameters; with and without augmentation | 128×128 |
| 4 | Transfer learning | ResNet18 (ImageNet weights): frozen feature extraction, then full fine-tuning | 224×224 |

Also: K-Means clustering of the colour features (unsupervised), an optimiser comparison, Grad-CAM, error analysis,
calibration, a background-swap experiment and robustness stress tests.

---

## Installation

Tested with Python 3.13 on Windows 11 with an NVIDIA RTX 4050 Laptop GPU. Versions used: torch 2.15.0 (CUDA 13.2),
torchvision 0.29.1, scikit-learn 1.9.1, scikit-image 0.26.0, grad-cam 1.5.7, gradio 6.32.0.

**1. Virtual environment**

```powershell
# Windows (PowerShell)
py -3.13 -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```
```bash
# macOS / Linux
python3 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip
```

**2. PyTorch with GPU support (NVIDIA, Windows/Linux).** Install the CUDA build *before* the other packages, otherwise pip
installs the CPU-only version. Check [pytorch.org/get-started](https://pytorch.org/get-started/locally/) for the command
that matches your driver, for example:

```bash
pip install torch==2.15.0 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu132
```

On macOS or without a GPU, skip this step. Apple Silicon GPUs are used automatically through `mps`.

**3. Everything else**

```bash
pip install -r requirements.txt
```

**4. Check the setup**

```bash
python -m src.config        # prints the paths and the device (cuda / mps / cpu)
```

## Getting the data

1. Create a Kaggle API token (Kaggle → Settings → *Create New Token*) and save `kaggle.json` to `~/.kaggle/kaggle.json`
   (Windows: `C:\Users\<you>\.kaggle\kaggle.json`).
2. Run:

   ```bash
   python -m src.download_data
   ```

   This downloads PlantVillage (about 2 GB), finds the "color" version, and copies the 10 tomato classes to
   `data/tomato/<class_name>/`. It is safe to run again. Without a token it prints step-by-step instructions, and you can
   instead place the downloaded zip in `data/raw/` yourself.

## Running the project

**Everything in one go** (data, split, and all notebooks in order; about 1.5 hours with a GPU):

```bash
python run_all.py               # everything
python run_all.py --skip-data   # notebooks only
python run_all.py --start 04    # from notebook 04 onwards
python run_all.py --list        # show the order
```

**Or run the notebooks yourself, in this order.** Later notebooks load models and tables from earlier ones.

| # | Notebook | Content | Runtime (GPU) |
|---|---|---|---|
| 1 | `01_eda.ipynb` | class balance, image statistics, colour analysis, black-background quirk, PCA / eigenleaves | ~1 min |
| 2 | `02_baseline_sklearn.ipynb` | 4 classifiers × 5 feature sets, GridSearchCV, best model on the test set | ~35 min (CPU) |
| 3 | `02b_clustering.ipynb` | K-Means, elbow / silhouette, ARI / NMI, PCA and t-SNE | ~1 min |
| 4 | `03_dnn_pytorch.ipynb` | backpropagation maths, fully connected network | ~2 min |
| 5 | `03b_optimizers.ipynb` | SGD vs. momentum vs. RMSprop vs. Adam, learning rates, Rosenbrock | ~4 min |
| 6 | `04_cnn_pytorch.ipynb` | convolution maths, LeafCNN with and without augmentation, filters, feature maps | ~12 min |
| 7 | `04b_transfer_learning.ipynb` | ResNet18: frozen features, then fine-tuning | ~9 min |
| 8 | `05_evaluation.ipynb` | **the test-set evaluation**: comparison table, confusion matrix, CIs, McNemar's test | ~2 min |
| 9 | `05b_error_analysis.ipynb` | misclassified images, calibration, Grad-CAM, background-swap test | ~3 min |
| 10 | `05c_field_test.ipynb` | your own photos (see `data/field_test/README.md`), robustness curves, limitations | ~13 min |

Without a GPU the deep-learning notebooks still run, but notebooks 03b and 05c switch to smaller subsets automatically
(and print a note). Training is much slower.

## The demo app

```bash
python app.py
```

Then open http://127.0.0.1:7860. Upload a photo of a tomato leaf, or use the webcam. The app shows:
- the top-3 predictions with their confidence;
- a Grad-CAM heatmap of the regions the model used;
- a short description of the disease and a basic suggested action;
- a warning when the confidence is below 0.5.

It uses ResNet18 if `models/resnet18.pt` exists, otherwise LeafCNN. Stop it with Ctrl+C.

> ⚠️ The app is a student project, **not agricultural advice**. See the limitations below. In particular, it only
> knows tomato leaves and will confidently give a tomato diagnosis for any other image.

## Project structure

```
Plant/
├── app.py                  Gradio demo
├── run_all.py              runs data download, split and all notebooks in order
├── requirements.txt
├── CLAUDE.md               project conventions
├── src/
│   ├── config.py           all paths, seed, image sizes, split ratios, get_device()
│   ├── utils.py            set_seed(), save_figure()
│   ├── download_data.py    Kaggle download -> data/tomato/
│   ├── data.py             fixed split, Dataset, transforms, DataLoaders, cached arrays
│   ├── features.py         hand-crafted features (colour, texture, HOG, raw pixels)
│   ├── models.py           DNN, LeafCNN, ResNet18 builder
│   ├── train.py            training loop, early stopping, training curves
│   ├── evaluate.py         test metrics, timing, confidence intervals, McNemar's test
│   └── robustness.py       perturbations, leaf mask, field-test helpers
├── notebooks/              01 ... 05c (see the table above)
├── results/
│   ├── figures/            all plots (PNG, 150 dpi)
│   └── tables/             all metrics (CSV); final_comparison.csv is the master table
├── data/                   not in git: Kaggle download, data/tomato/, splits.csv, cache
│   └── field_test/         put your own photos here (only the README is in git)
├── models/                 not in git: trained weights (.pt, .joblib) + training histories (.json)
└── report/                 written report
```

---

## Limitations

- **Lab photos only.** All images, including the test set, are PlantVillage lab photos: one detached leaf, centred, on a
  uniform background, with even lighting. The 99% means "99% on PlantVillage-style photos", **not** "99% in the field".
  Published studies report much lower accuracy for PlantVillage-trained models on field photos.
- **Background shortcut.** The models partly rely on the background (black cloth → late blight; grey paper in general).
  Accuracy drops sharply when the background changes (notebooks 05b and 05c).
- **No real field test yet.** The robustness results come from *simulated* changes (noise, blur, brightness, background
  swaps). `05c_field_test.ipynb` is ready for real photos in `data/field_test/`, but none have been added yet.
- **Overconfident on unknown inputs.** The models only know 10 tomato classes and always answer with one of them. On 1 120
  leaves of 13 *other* PlantVillage plants (apple, grape, potato, …), ResNet18 still gave a tomato diagnosis with confidence
  ≥ 0.5 for 94% of the images and ≥ 0.9 for 56%. The app's low-confidence warning therefore catches only a few of them.
- **One training run per model.** The confidence intervals cover test-set sampling only, not the variation between training
  runs with different seeds, which may be as large as the differences between the three CNNs.
- **Not perfectly equal comparisons.** The models use different input sizes (64, 128, 224 px), and the classical grids and
  the number of epochs were kept small to fit on a laptop.
- **Labels are taken as given.** Some misclassified images look ambiguous (for example, very late-stage blight) and may be
  mislabelled, which limits the reachable accuracy.

## Possible improvements

- **Field data:** fine-tune and, above all, *test* on real field photos, e.g. the
  [PlantDoc](https://github.com/pratikkayal/PlantDoc-Dataset) dataset or your own photos (`data/field_test/`).
- **Remove the background shortcut:** segment the leaf, or paste it onto random backgrounds during training.
- **Stronger augmentation:** wider brightness and contrast ranges, blur, noise, JPEG compression, random crops, shadows.
- **Reject unknown inputs:** an extra "not a tomato leaf" class (the other 28 PlantVillage classes are available), or
  out-of-distribution detection, instead of a plain confidence threshold.
- **More robust estimates:** train each model with several seeds to measure the variation between runs.

## Acknowledgements

- Dataset: Hughes & Salathé, *An open access repository of images on plant health to enable the development of mobile
  disease diagnostics*, arXiv:1511.08060 (PlantVillage), via Kaggle.
- Grad-CAM: Selvaraju et al., ICCV 2017, using the [`pytorch-grad-cam`](https://github.com/jacobgil/pytorch-grad-cam) library.
- ResNet: He et al., CVPR 2016; ImageNet weights from torchvision.

## AI use

I used **Claude (Anthropic)**, an AI coding assistant, during this project:

- **Code:** it helped write and document the Python modules in `src/`, the notebooks, `run_all.py` and `app.py`.
  Commits it contributed to are marked `Co-Authored-By: Claude` in the git history.
- **Documentation:** it helped write this README and the walkthrough in `report/project_detail.md`.
- **My part:** I set the project goal, the dataset, the models to compare and the evaluation rules (fixed stratified
  split, no tuning on the test set, scalers fitted on train only). These are written down in `CLAUDE.md`, the
  instruction file I gave the assistant. I ran the experiments, checked the results and wrote the conclusions.

All results in `results/` come from actually running the code in this repository.
