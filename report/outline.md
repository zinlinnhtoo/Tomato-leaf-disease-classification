# Report outline

A skeleton for writing the report yourself. For each section: the key points to cover, and the **figures** (`results/figures/`)
and **tables** (`results/tables/`) that belong there. All numbers are in `report/results_summary.md`; the notebook that
produced each item is given in brackets.

**Suggested length:** 12–20 pages. Rough split: Introduction 1, Dataset 1.5, Theory 3–4, Methods 2–3, Results 3–4,
Discussion 2, Limitations 1, Conclusion 0.5.

**Tip:** don't use every figure. The ★ items are the essential ones (about 10–12 figures in total); the rest can go in
an appendix or be left out.

---

## 1. Introduction

**Key points**
- Motivation: plant diseases cause large crop losses; early, cheap diagnosis from a phone photo would help farmers.
- Prior work: Mohanty et al. (2016) reported ≈ 99% on PlantVillage with deep CNNs, but much lower accuracy on images
  from other sources. This gap is a theme of the whole report.
- **Research question:** on the *same* data and split, how do classical ML on hand-crafted features, a fully connected
  network, a CNN from scratch and transfer learning compare in accuracy, cost and robustness?
- Secondary questions: *What* do the models look at (Grad-CAM)? Are the differences statistically significant? How far does
  lab accuracy carry over to real-world conditions?
- Contributions in one list: the four-family comparison; significance testing; discovery of a background shortcut;
  robustness stress tests; a demo app.
- Short roadmap of the report.

**Figures / tables:** none needed. Optionally `eda_sample_images.png` as a teaser figure.

---

## 2. Dataset

**Key points**
- PlantVillage (Hughes & Salathé, 2015): lab photos of single detached leaves. "Color" version, 10 tomato classes
  (9 diseases + healthy), **18,160 images**, 256×256 RGB.
- Class imbalance (14.4×, 29.5% vs. 2.1%) → why you report **macro-F1** next to accuracy.
- **Split:** stratified 70/15/15, seed 42, created once and reused by every model (12,712 / 2,724 / 2,724). Explain *why*
  stratify (keep class proportions in every split, especially for mosaic virus with only 56 test images).
- **Evaluation protocol:** tuning, early stopping and model selection on validation only; the test set is used once per final
  model. State this clearly: it makes the results trustworthy.
- EDA findings that shaped the modelling:
  - colour distributions differ between diseases → colour histograms as features;
  - **7.9% of late-blight images have a black background**, other classes (almost) never → possible shortcut (followed up
    in Section 6);
  - uniform lab conditions → field performance is a known risk.

**Figures**
- ★ `eda_sample_images.png`: one example per class.
- ★ `eda_class_distribution.png`: class imbalance.
- `eda_black_background_examples.png`: the black-background images (or show it in Discussion instead).
- `eda_rgb_histograms.png` or `eda_mean_rgb_per_class.png`: colour differences between classes (pick one).

**Tables**
- `eda_class_counts.csv`: class counts per split (a compact version in the text).
- `eda_black_background_counts.csv`: black backgrounds per class (one sentence is enough).

---

## 3. Theoretical background

Keep each subsection to the maths you actually *used*. Each should end with one sentence on where it appears in the project.

### 3.1 Calculus: gradients and backpropagation [notebook 03; Grad-CAM in 05b]
- A network as a composition of functions; loss $\mathcal{L}(\boldsymbol\theta)$; the gradient $\nabla\mathcal{L}$ points uphill.
- **Chain rule → backpropagation:** for a layer $\mathbf{z} = W\mathbf{a} + \mathbf{b}$,
  $\partial\mathcal{L}/\partial W = \boldsymbol\delta\,\mathbf{a}^\top$ with $\boldsymbol\delta = \partial\mathcal{L}/\partial\mathbf{z}$, passed backwards layer by layer.
- **Softmax + cross-entropy:** the neat gradient $\partial\mathcal{L}/\partial\mathbf{z} = \hat{\mathbf{p}} - \mathbf{y}$.
- ReLU derivative (0 or 1) and why it helps against vanishing gradients.
- **Grad-CAM** uses the same gradients: the gradient of the class score with respect to the last conv feature maps gives
  per-channel weights, $\alpha_k = \frac{1}{Z}\sum_{i,j}\partial y^c/\partial A^k_{ij}$, then $\mathrm{ReLU}(\sum_k \alpha_k A^k)$.
- Sanity check you can mention: notebook 03 verifies that PyTorch's autograd gradient equals $\mathbf{p} - \mathbf{y}$.

### 3.2 Linear algebra: PCA and convolution [notebooks 01, 04]
- Images as vectors in $\mathbb{R}^{12288}$; data matrix $X$.
- **PCA:** centre, covariance $C = \frac{1}{n-1}X_c^\top X_c$, eigenvectors = principal directions, eigenvalues = variance;
  computed via the SVD in practice. Explained variance ratio. "Eigenleaves".
- **Convolution as a dot product:** each output value is $\langle \text{kernel}, \text{image patch}\rangle$; weight sharing and
  local connectivity → far fewer parameters than a dense layer (391k for LeafCNN vs. 6.4M for the DNN, on 4× more pixels).
- Example: a Sobel kernel as a hand-designed edge detector vs. learned kernels.

**Figures:** ★ `eda_pca_eigenleaves.png` (or `eda_pca_explained_variance.png`); ★ `cnn_convolution_example.png`.

### 3.3 Optimisation: GD, SGD, momentum, RMSprop, Adam [notebook 03b]
- Gradient descent update; first-order Taylor argument for why it decreases the loss.
- SGD: the mini-batch gradient is an **unbiased but noisy** estimate of the full gradient.
- Momentum (velocity, effective step ≈ η/(1−β)), RMSprop (per-parameter step size), Adam (both + bias correction).
- Learning rate: too high → oscillation/divergence; too low → slow. Ill-conditioning (Rosenbrock's narrow valley).
- Learning-rate scheduling (ReduceLROnPlateau) and early stopping as used in training.

**Figures:** ★ `opt_rosenbrock_paths.png` (theory illustration). The training-curve comparisons go in Results.

### 3.4 Probability and statistics: metrics and confidence intervals [notebooks 05, 05b]
- Cross-entropy loss as the **negative log-likelihood** of a categorical distribution (training = maximum likelihood).
- Metrics: accuracy, precision, recall, F1; **macro** vs. weighted averaging and why macro suits imbalanced classes.
- **Confidence intervals** for accuracy: Wilson score interval (and the bootstrap as a check). Why the normal approximation is
  poor near 99%.
- **McNemar's test** for two classifiers on the same test set: only the discordant pairs matter; exact binomial version;
  Bonferroni correction for 10 comparisons.
- **Calibration:** reliability diagram and Expected Calibration Error (ECE).
- (Optional) Clustering metrics: ARI, NMI, silhouette, if you include the clustering experiment.

---

## 4. Methods

**Key points**
- **Pipeline overview** (consider a simple diagram): data → split → four model families → validation-based selection →
  single test evaluation → analysis (Grad-CAM, robustness).
- **4.1 Classical ML** [02]: 5 feature sets (HSV colour histogram, colour moments, GLCM texture, HOG, raw 32×32 pixels,
  combined); 4 classifiers; `StandardScaler` inside a `Pipeline` (no leakage across CV folds); GridSearchCV, 3-fold CV,
  scoring macro-F1; the small grids.
- **4.2 Unsupervised** [02b]: K-Means on colour features, k sweep, ARI/NMI against the true labels.
- **4.3 DNN** [03]: 12,288 → 512 → 256 → 10, BatchNorm, ReLU, Dropout 0.3; Adam, lr 1e-3.
- **4.4 Optimiser experiment** [03b]: same DNN, same initial weights and batch order; only the optimiser / learning rate varies.
- **4.5 LeafCNN** [04]: 4 × (Conv3×3 → BN → ReLU → MaxPool), global average pooling, 391k parameters, 128×128 input;
  with and without augmentation (flips, ±20° rotation, colour jitter); ReduceLROnPlateau; early stopping (patience 5).
- **4.6 Transfer learning** [04b]: ResNet18 (ImageNet); stage 1 frozen backbone (5 epochs, only `fc`), stage 2 full
  fine-tuning (lr 1e-4); 224×224 input.
- **4.7 Training details shared by all networks:** batch size 32, `drop_last=True` (the BatchNorm issue), fixed seeds,
  ImageNet normalisation, hardware (RTX 4050 Laptop GPU).
- **4.8 Evaluation and analysis** [05, 05b, 05c]: test metrics, Wilson CIs, McNemar; Grad-CAM; background-swap test (leaf
  mask, then black / grey background); robustness perturbations (noise, blur, brightness, background colour / texture).
- Reproducibility: `run_all.py` re-runs everything; a full re-run gave identical results.

**Tables:** a model-overview table (family, input, parameters, training setup): you write it; numbers from `final_comparison.csv`.

**Figures:** optional `cnn_augmentation_comparison.png` (what augmentation does to an image).

---

## 5. Results

### 5.1 Main comparison (test set) [05]
- Ranking and headline numbers: ResNet18 0.993, LeafCNN ≈ 0.991, SVM 0.962, DNN 0.884.
- Validation and test agree (no overfitting to the validation set).
- **Significance:** CNNs vs. SVM p = 2.2×10⁻¹⁴; LeafCNN vs. ResNet18 p = 0.34 → statistically tied.
- Cost: parameters, training time, inference time.

**Figures:** ★ `final_test_accuracy_f1.png`; ★ `final_accuracy_ci.png`.
**Tables:** ★ `final_comparison.csv` (main results table); `final_mcnemar_pairs.csv` (the key rows in the text, the full
table in an appendix); `final_accuracy_ci.csv`.

### 5.2 Classical ML [02]
- Colour histogram is the best feature set for SVM, RF and KNN; SVM-RBF wins (val 0.963, test 0.962).
- Combining features *hurt* SVM and KNN.

**Figures:** ★ `sklearn_val_accuracy_heatmap.png`; `sklearn_rf_feature_importance.png`; `sklearn_test_best_confusion_matrix.png` (optional).
**Tables:** `sklearn_val_results.csv`, `sklearn_test_best.csv`, `sklearn_rf_importance_by_group.csv`.

### 5.3 Clustering [02b] (short, or in an appendix)
- ARI ≈ 0.19, NMI ≈ 0.36: some structure, but the diseases aren't the natural groups.

**Figures:** `clustering_elbow_silhouette.png`, `clustering_2d_pca_tsne.png`. **Tables:** `clustering_metrics.csv`.

### 5.4 Neural networks: training behaviour [03, 03b, 04, 04b]
- DNN overfits (≈ 95% train vs 89% validation); CNN barely overfits → weight sharing and pooling.
- Optimisers: SGD slowest; momentum / RMSprop / Adam within noise; learning rate matters most.
- ResNet18: stage 1 0.890, one fine-tuning epoch → 0.967; reaches 0.98 in 7 epochs vs 18 for LeafCNN.

**Figures:** `dnn_training_curves.png`; ★ `opt_val_accuracy.png` (or `opt_train_loss.png`); ★ `opt_learning_rate.png`;
`cnn_aug_training_curves.png`; ★ `resnet18_vs_cnn.png`; `resnet18_training_curves.png` (optional).
**Tables:** `optimizer_comparison.csv`, `dnn_val_results.csv`, `cnn_val_results.csv`, `transfer_vs_cnn.csv`.

### 5.5 Per-class results and errors [05, 05b]
- Early blight is the hardest class for 4 of 5 models; confusions between brown-lesion diseases.
- The best model's 26 errors: mostly mild/early symptoms; median confidence of errors 0.66.

**Figures:** ★ `final_confusion_matrix_best.png`; `final_per_class_f1.png`; `errors_misclassified_grid.png`; `errors_confused_pairs.png`.
**Tables:** `final_per_class_f1.csv`, `final_best_model_classification_report.csv`, `errors_confused_pairs.csv`.

### 5.6 Calibration [05b]
- ECE 0.010 on lab images; the 0.9 threshold answers 94.7% of images with 99.92% accuracy.

**Figures:** `errors_reliability_diagram.png`; `errors_confidence_histogram.png`. **Tables:** `errors_reliability.csv`.

### 5.7 What the CNN looks at: Grad-CAM and the background swap [05b]
- Heat on lesions for spot diseases; on the background for black-background late blight.
- Background → black: accuracy 0.99 → 0.22, 72.8% become "late blight" (vs. 28.2% with a grey control).

**Figures:** ★ `gradcam_correct_per_class.png`; `gradcam_black_background.png`; ★ `gradcam_background_swap.png`;
`gradcam_leaf_attention.png`; `gradcam_misclassified.png` (optional).
**Tables:** `gradcam_background_swap.csv`, `gradcam_leaf_attention.csv` (summarise; it has one row per image), `gradcam_background_colour.csv`.

### 5.8 Robustness [05c]
- Background replacement: LeafCNN → 0.19, ResNet18 → 0.52. Brightness 0.3×: 0.15 vs 0.78. Blur hurts both.

**Figures:** ★ `robustness_curves.png`; `robustness_examples.png` (shows what the perturbations look like).
**Tables:** `robustness_results.csv`.

---

## 6. Discussion

**Key points** (interpret, don't repeat numbers)
- **Why CNNs win:** they learn local, translation-invariant features (lesions, textures); the DNN has no notion of
  neighbouring pixels and too many parameters; hand-crafted features capture colour well but not fine lesion structure.
- **Why colour is such a strong hand-crafted feature**, and why "more features" made distance-based models worse (scaling,
  curse of dimensionality).
- **Why transfer learning did not clearly win here:** large, uniform dataset; a small CNN is enough. But ResNet18 is much
  more robust to lighting and backgrounds → pretraining matters for the real world, even if the clean test set can't show it.
- **High accuracy ≠ right reasons:** the black-background shortcut; spurious correlations; connect to "shortcut learning"
  (Geirhos et al., 2020).
- **Accuracy vs. efficiency:** LeafCNN 28× smaller and 5× faster for the same accuracy; what you would deploy and why.
- **Statistics in practice:** differences of a few test images are not meaningful; the value of CIs and McNemar.
- Connect back to Mohanty et al.: your stress tests reproduce, in a controlled way, the drop they reported.

**Figures:** optionally repeat `gradcam_background_swap.png` here instead of in Results.

---

## 7. Limitations

**Key points**
- Lab photos only; test set from the same distribution → 99% is "99% on PlantVillage-style photos".
- Background shortcut; the leaf mask used for the swap tests is a simple colour threshold.
- No real field test yet (simulated perturbations only).
- Overconfident on non-tomato images (no "unknown" class). ⚠️ Re-create the other-plants test inside the project before citing it.
- One training run per model (seed variation not measured).
- Unequal setups: input sizes 64 / 128 / 224 px; small grids; ResNet18 without an LR schedule and with fewer epochs.
- Possible label noise in ambiguous images.

**Figures / tables:** none new; refer back to 5.7 and 5.8.

---

## 8. Conclusion

**Key points**
- Answer the research question in 3–4 sentences: CNNs ≈ 99% > colour SVM 96% > DNN 88%; CNNs statistically tied;
  LeafCNN is the most efficient; ResNet18 is the most robust.
- The most important lesson: lab accuracy overstates real-world performance; check *what* the model learned.
- Future work: field data (PlantDoc, own photos), background randomisation, stronger augmentation, an "unknown" class or OOD
  detection, multiple seeds.
- One line on the demo app as a practical outcome.

---

## Appendix (optional)
- Full McNemar table, full per-class tables, hyperparameter grids.
- Extra figures: `eda_pca_scatter.png`, `eda_pca_explained_variance.png`, `cnn_first_layer_filters.png`,
  `cnn_feature_maps.png`, `cnn_noaug_training_curves.png`, `clustering_contingency_heatmap.png`, `clustering_cluster_samples.png`.
- How to reproduce: `python run_all.py` (see README).
