# Plant Leaf Disease Detection: Comparing Classical Machine Learning and Deep Learning

University term project. We classify tomato leaf images into 10 classes (9 diseases + healthy) and compare classical machine learning on hand-crafted features against deep learning.

## Dataset

[PlantVillage](https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset), "color" version, tomato classes only (~18k images, 10 classes).

| Class | # Images |
|-------|---------:|
| _TODO_ | |

## Methods

| Family | Models | Input |
|--------|--------|-------|
| Classical ML | Logistic Regression, SVM, Random Forest, KNN | Hand-crafted features (64×64) |
| Deep learning | Fully-connected DNN | Flattened pixels (64×64) |
| Deep learning | CNN from scratch | Images (128×128) |
| Transfer learning | ResNet18 (ImageNet pretrained) | Images (128×128) |

All models use the same stratified 70 / 15 / 15 train / validation / test split (seed 42). The test set is used only for the final evaluation.

## Results

_TODO: accuracy / macro-F1 table, confusion matrices, Grad-CAM examples._

## Project structure

```
data/              raw and processed data (not in git)
notebooks/         Jupyter notebooks
src/               reusable code (config, utils, ...)
models/            trained models (not in git)
results/figures/   plots
results/tables/    metrics as CSV
report/            final report
app.py             Gradio demo
```

## Setup

### 1. Virtual environment

**Windows (PowerShell)**
```powershell
py -3.13 -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

**macOS / Linux**
```bash
python3 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip
```

### 2. PyTorch

- **NVIDIA GPU (Windows/Linux):** install the CUDA build first, e.g.
  `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128`
  (check [pytorch.org/get-started](https://pytorch.org/get-started/locally/) for the current command).
- **macOS / CPU only:** skip this step; the default `torch` from `requirements.txt` works (Apple Silicon GPUs are used through `mps`).

### 3. Everything else

```bash
pip install -r requirements.txt
```

### 4. Check the device

```bash
python -m src.config
```

### 5. Download the data

Put your Kaggle API token in `~/.kaggle/kaggle.json` (Windows: `C:\Users\<you>\.kaggle\kaggle.json`), then:

```bash
kaggle datasets download -d abdallahalidev/plantvillage-dataset -p data/raw --unzip
```

## Usage

_TODO: order in which to run the notebooks / scripts._

```bash
python app.py   # launch the demo
```

## Author

_TODO_
