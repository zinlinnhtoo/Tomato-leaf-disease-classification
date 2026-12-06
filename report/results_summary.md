# Results summary: every key number in one place

All numbers are copied from `results/tables/` (final re-run, commit `9f4f021`). The **source file** is given for each
block so you can check a number before you cite it. Accuracies are given to 4 decimals here; in the text, 3 decimals or
one decimal in percent is enough (0.9905 → 0.991 or 99.1%).

> **Rule to state in the report:** every test-set number comes from a **single** evaluation per final model. All tuning,
> early stopping and model selection used the validation set only.

---

## 1. Dataset (`eda_class_counts.csv`, `eda_black_background_counts.csv`)

| | Value |
|---|---|
| Source | PlantVillage, "color" version, 10 tomato classes |
| Images | **18,160**, all 256×256 RGB JPEG lab photos |
| Split (stratified 70/15/15, seed 42) | **12,712 / 2,724 / 2,724** (train / val / test) |
| Largest class | yellow leaf curl virus: 5,357 images (29.5%) |
| Smallest class | mosaic virus: 373 images (2.1%) |
| Imbalance ratio | **14.4×** |
| Majority-class baseline accuracy | 29.5% (always predicting yellow leaf curl virus) |
| Black-background images (train) | **105 of 1,336 late blight (7.9%)**, 3 of 700 early blight (0.4%), 0 in all other classes |
| Black-background images (test) | 25: 23 late blight, 2 early blight |

| Class | Train | Val | Test | Total | Share |
|---|---:|---:|---:|---:|---:|
| yellow leaf curl virus | 3,750 | 804 | 803 | 5,357 | 29.5% |
| bacterial spot | 1,489 | 319 | 319 | 2,127 | 11.7% |
| late blight | 1,336 | 287 | 286 | 1,909 | 10.5% |
| septoria leaf spot | 1,240 | 265 | 266 | 1,771 | 9.8% |
| spider mites | 1,173 | 251 | 252 | 1,676 | 9.2% |
| healthy | 1,114 | 239 | 238 | 1,591 | 8.8% |
| target spot | 983 | 210 | 211 | 1,404 | 7.7% |
| early blight | 700 | 150 | 150 | 1,000 | 5.5% |
| leaf mold | 666 | 143 | 143 | 952 | 5.2% |
| mosaic virus | 261 | 56 | 56 | 373 | 2.1% |

**PCA on 64×64 pixels (notebook 01 text, not in a CSV):** PC1 + PC2 explain 28% of the variance; **180 of 12,288
components keep 90%** (373 keep 95%). The top components capture lighting, background and leaf placement, not disease.

---

## 2. Final test results (`final_comparison.csv`, `final_accuracy_ci.csv`)

| Model | Input | Test acc. | 95% Wilson CI | Bootstrap CI | Macro-F1 | Errors | Params | Train time | CPU ms/img | GPU ms/img |
|---|---|---:|---|---|---:|---:|---:|---:|---:|---:|
| ResNet18 (fine-tuned) | 224×224 | **0.9930** | [0.9891, 0.9955] | [0.9901, 0.9960] | **0.9903** | **19** | 11,181,642 | 8.5 min (GPU) | 14.8 | 3.4 |
| LeafCNN, no aug | 128×128 | 0.9908 | [0.9865, 0.9938] | [0.9872, 0.9941] | 0.9886 | 25 | 391,466 | 4.7 min (GPU) | 2.9 | 0.7 |
| **LeafCNN + aug** ¹ | 128×128 | 0.9905 | [0.9861, 0.9935] | [0.9864, 0.9938] | 0.9875 | 26 | 391,466 | 6.2 min (GPU) | 3.0 | 0.9 |
| SVM-RBF + colour histogram | 96 features | 0.9622 | [0.9543, 0.9687] | [0.9552, 0.9695] | 0.9556 | 103 | — | 6 s (CPU) | 1.7 | — |
| DNN (512-256) | 64×64 pixels | 0.8840 | [0.8714, 0.8955] | [0.8730, 0.8957] | 0.8501 | 316 | 6,427,402 | 2.1 min (GPU) | 1.0 | 0.4 |

¹ **Pre-registered best model** (highest validation macro-F1, fixed before the test set was used).

- Test set size: **2,724 images** for every model, same images in the same order.
- CI widths: about ±0.4 points for the CNNs, ±0.7 for the SVM, ±1.2 for the DNN.
- **Timings vary by a few percent between runs** (hardware: RTX 4050 Laptop GPU). Cite them as approximate.
- Validation vs. test accuracy: SVM 0.9629 → 0.9622; DNN 0.8950 → 0.8840; LeafCNN + aug 0.9894 → 0.9905;
  LeafCNN no aug 0.9875 → 0.9908; ResNet18 0.9905 → 0.9930.

### Precision / recall (macro, test)
| Model | Precision | Recall | F1 |
|---|---:|---:|---:|
| ResNet18 | 0.9908 | 0.9900 | 0.9903 |
| LeafCNN, no aug | 0.9899 | 0.9876 | 0.9886 |
| LeafCNN + aug | 0.9885 | 0.9867 | 0.9875 |
| SVM + colour | 0.9562 | 0.9551 | 0.9556 |
| DNN | 0.8522 | 0.8483 | 0.8501 |

---

## 3. Statistical comparison: McNemar's exact test (`final_mcnemar_pairs.csv`)

"Only A right" = images that model A classifies correctly and model B does not. Bonferroni threshold for 10 pairs: p < 0.005.

| Model A | Model B | Only A right | Only B right | p (exact) | Significant (Bonferroni) |
|---|---|---:|---:|---:|:---:|
| SVM + colour | DNN | 276 | 63 | 6.3 × 10⁻³³ | yes |
| SVM + colour | LeafCNN, no aug | 16 | 94 | 1.3 × 10⁻¹⁴ | yes |
| SVM + colour | **LeafCNN + aug** | 16 | 93 | **2.2 × 10⁻¹⁴** | yes |
| SVM + colour | ResNet18 | 17 | 101 | 1.0 × 10⁻¹⁵ | yes |
| DNN | LeafCNN, no aug | 13 | 304 | 3.2 × 10⁻⁷³ | yes |
| DNN | LeafCNN + aug | 9 | 299 | 2.4 × 10⁻⁷⁶ | yes |
| DNN | ResNet18 | 13 | 310 | 6.4 × 10⁻⁷⁵ | yes |
| LeafCNN, no aug | LeafCNN + aug | 17 | 16 | 1.00 | no |
| LeafCNN, no aug | ResNet18 | 15 | 21 | 0.41 | no |
| **LeafCNN + aug** | **ResNet18** | 16 | 23 | **0.34** | no |

**Summary sentence:** CNNs > SVM > DNN, all significant; the three CNNs are statistically tied.

---

## 4. Per-class test F1 (`final_per_class_f1.csv`)

| Class | SVM | DNN | LeafCNN no aug | LeafCNN + aug | ResNet18 |
|---|---:|---:|---:|---:|---:|
| bacterial spot | 0.964 | 0.922 | 0.994 | 0.998 | 0.992 |
| early blight | **0.920** | **0.655** | 0.980 | **0.962** | **0.966** |
| healthy | 0.987 | 0.942 | 1.000 | 0.998 | 1.000 |
| late blight | 0.928 | 0.824 | 0.982 | 0.990 | 0.984 |
| leaf mold | 0.968 | 0.817 | 0.997 | 0.993 | 0.990 |
| mosaic virus | 0.938 | 0.844 | 0.991 | 0.991 | 0.991 |
| septoria leaf spot | 0.978 | 0.879 | 0.993 | 0.989 | 0.998 |
| spider mites | 0.947 | 0.867 | 0.981 | 0.982 | 0.994 |
| target spot | 0.947 | 0.790 | **0.971** | 0.974 | 0.988 |
| yellow leaf curl virus | 0.978 | 0.961 | 0.999 | 0.998 | 0.999 |

Bold = hardest class for that model. **Early blight is the hardest class for 4 of the 5 models.**

Best model (LeafCNN + aug), `final_best_model_classification_report.csv`: early blight recall **0.933** (140 of 150),
precision 0.993. All other classes have recall ≥ 0.97.

---

## 5. Classical ML (`sklearn_val_results.csv`, `sklearn_test_best.csv`, `sklearn_rf_importance_by_group.csv`)

Validation accuracy, 4 classifiers × 5 feature sets (GridSearchCV, 3-fold CV on train, scoring macro-F1):

| Features (dims) | LogReg | SVM-RBF | Random Forest | KNN |
|---|---:|---:|---:|---:|
| colour histogram (96) | 0.874 | **0.963** | 0.934 | 0.934 |
| texture, GLCM (10) | 0.585 | 0.667 | 0.611 | 0.575 |
| HOG (1,764) | 0.638 | 0.738 | 0.562 | 0.660 |
| raw pixels 32×32 (3,072) | 0.785 | 0.885 | 0.773 | 0.683 |
| combined (1,888) | 0.891 | 0.909 | 0.908 | 0.761 |

- **Winner:** SVM-RBF, C = 10, on colour features. Validation acc 0.9629 / macro-F1 0.9560 → **test acc 0.9622 / macro-F1 0.9556**.
- SVM fit time: 5.6 s on colour vs. 370–445 s on HOG, raw and combined.
- **Combining features hurt** SVM (0.963 → 0.909) and KNN (0.934 → 0.761): HOG is 1,764 of 1,888 features (93%).
- **Random Forest importance (combined features):**

| Group | Features | Total importance | Per feature |
|---|---:|---:|---:|
| colour histogram | 96 | 40.0% | 0.0042 |
| colour moments | 18 | 11.8% | 0.0066 |
| texture (GLCM) | 10 | 5.6% | 0.0056 |
| HOG | 1,764 | 42.6% | 0.0002 |

---

## 6. Clustering (`clustering_metrics.csv`, `clustering_k_sweep.csv`)

K-Means with k = 10 on the colour features (no labels used):

| Representation | ARI | NMI | Silhouette |
|---|---:|---:|---:|
| colour, full (96 dims) | 0.190 | 0.359 | 0.099 |
| colour, PCA-50 | 0.198 | 0.360 | 0.109 |
| random baseline | 0.000 | 0.001 | — |

Clusters capture some class structure (well above random), but far less than supervised models. No clear elbow; silhouette is
low everywhere and highest at k = 2 (0.187 full, 0.194 PCA-50). The same features give 96% accuracy *with* labels.

---

## 7. DNN (`dnn_val_results.csv`)

- Architecture 12,288 → 512 → 256 → 10, **6,427,402 parameters** (98% in the first layer).
- Validation acc **0.895**, macro-F1 0.867; best epoch 20, stopped at 25; 2.1 min on the GPU.
- Overfits from about epoch 7 (≈ 95% train vs. 89% validation).

## 8. Optimisers (`optimizer_comparison.csv`)

Same DNN, same initial weights and batches, 15 epochs, full training set (GPU).

| Run | Best val acc | Val acc after 3 epochs | Final train loss | Time / epoch |
|---|---:|---:|---:|---:|
| SGD, lr 0.01 | 0.874 | 0.828 | 0.233 | 1.2 s |
| SGD + momentum 0.9, lr 0.01 | 0.887 | 0.850 | 0.216 | 1.6 s |
| RMSprop, lr 1e-3 | **0.890** | 0.843 | **0.203** | 1.9 s |
| Adam, lr 1e-3 | 0.887 | **0.856** | 0.219 | 2.2 s |
| Adam, lr 1e-1 | 0.802 | 0.702 | 0.949 | 2.3 s |
| Adam, lr 1e-2 | 0.877 | 0.841 | 0.341 | 2.2 s |
| Adam, lr 1e-4 | 0.876 | 0.828 | 0.216 | 2.2 s |
| Adam, lr 1e-5 | 0.846 | 0.754 | 0.456 | 2.2 s |

**Rosenbrock** (2,000 steps from (−1.5, 2), notebook 03b output): SGD lr 1e-3 ends at (0.559, 0.310), f = 0.195;
momentum lr 1e-3 reaches (1, 1), f = 1.4 × 10⁻⁸; Adam lr 0.05 reaches (1, 1), f = 1.7 × 10⁻¹².

## 9. CNN vs. transfer learning, validation (`cnn_val_results.csv`, `resnet18_val_results.csv`, `transfer_vs_cnn.csv`)

| Model | Val acc | Val macro-F1 | Val errors | Best epoch / run | Train time | s / epoch |
|---|---:|---:|---:|---|---:|---:|
| ResNet18 (pretrained, fine-tuned) | **0.9905** | 0.9871 | **26** | 15 / 15 | 8.5 min | 34.0 |
| LeafCNN + aug | 0.9894 | **0.9877** | 29 | 27 / 30 | 6.2 min | 12.4 |
| LeafCNN, no aug | 0.9875 | 0.9847 | 34 | 20 / 25 | 4.7 min | 11.3 |

- LeafCNN train-vs-val gap at the best epoch: no aug 0.988 vs 0.988; with aug 0.977 vs 0.989 (augmented training is harder).
- **ResNet18 stage 1** (frozen backbone, only `fc` trained = 5,130 parameters): val acc 0.828 → **0.890** in 5 epochs.
- **Stage 2** (fine-tuning everything, lr 1e-4): **one epoch → 0.967**, best 0.9905 at the last epoch.
- ResNet18 reaches 0.98 after 7 epochs, LeafCNN + aug after 18.
- LeafCNN is **28× smaller** (0.39 M vs 11.2 M parameters; 1.6 MB vs 45 MB on disk).

---

## 10. Error analysis, calibration and Grad-CAM (best model, notebook 05b)

### Errors (`errors_confused_pairs.csv`, `errors_misclassified.csv`)
- **26 errors** of 2,724. Top confused pairs: spider mites ↔ target spot (4), early blight → septoria (3),
  early blight → target spot (3), early blight ↔ late blight (3).
- Median confidence: **1.00 for correct** predictions, **0.66 for wrong** ones; only **2 of 26** errors have confidence > 0.9.
- None of the 25 black-background test images is misclassified.

### Calibration (`errors_reliability.csv`)
- **ECE = 0.010** (notebook 05b text).
- 2,579 of 2,724 images (95%) have confidence > 0.9: average confidence 0.995, accuracy 0.999.
- Rule "only answer if confidence ≥ 0.9": answers **94.7%** of images with **99.92%** accuracy (catches 24 of the 26 errors).

| Confidence bin | Images | Avg. confidence | Accuracy |
|---|---:|---:|---:|
| 0.4–0.5 | 6 | 0.46 | 0.17 |
| 0.5–0.6 | 19 | 0.55 | 0.84 |
| 0.6–0.7 | 20 | 0.65 | 0.70 |
| 0.7–0.8 | 30 | 0.76 | 0.87 |
| 0.8–0.9 | 70 | 0.86 | 0.91 |
| 0.9–1.0 | 2,579 | 0.99 | 0.999 |

### Grad-CAM leaf attention (`gradcam_leaf_attention.csv`, `gradcam_background_colour.csv`)
- Spot diseases: **65–74%** of the Grad-CAM heat is on a leaf that covers 39–48% of the image (≈ 1.6× concentration).
- Black-background late blight: only **27%** of the heat is on the leaf (leaf = 33% of the image): attention is *away* from the leaf.
- Least leaf-focused classes: mosaic virus (31%) and healthy (44%).

### Background-swap test (`gradcam_background_swap.csv`)
| Test | Result |
|---|---|
| A: black-bg late blight → grey background | still late blight in **22 of 23** (96%) |
| B: all grey-bg images → **black** background | accuracy **0.990 → 0.223**; **1,773 of 2,436 (72.8%)** non-late-blight images become "late blight" |
| Control: same mask → uniform **grey** | accuracy 0.622; 688 of 2,436 (28.2%) become "late blight" |

Healthy leaves on black: 97.1% predicted late blight. Black causes **2.6×** as many late-blight predictions as grey.

---

## 11. Robustness stress tests (`robustness_results.csv`, notebook 05c)

Test accuracy on perturbed test images (clean: LeafCNN + aug 0.9905, ResNet18 0.9930):

| Perturbation | Strength | LeafCNN + aug | ResNet18 |
|---|---|---:|---:|
| Gaussian noise (σ, pixel values 0–255) | 10 / 20 / 30 / 60 | 0.98 / 0.92 / 0.55 / 0.11 | 0.93 / 0.42 / 0.12 / 0.10 |
| Blur (radius, px) | 1 / 2 / 6 | 0.87 / 0.59 / 0.32 | 0.93 / 0.59 / 0.40 |
| Brightness (factor) | 0.3 / 0.5 / 1.6 / 2.0 | 0.15 / 0.60 / 0.75 / 0.50 | 0.78 / 0.96 / 0.94 / 0.72 |
| Background → random colour | 0.25 / 0.5 / 1.0 | 0.48 / 0.30 / **0.19** | 0.83 / 0.70 / **0.52** |
| Background → random texture | 0.25 / 0.5 / 1.0 | 0.57 / 0.28 / **0.15** | 0.82 / 0.70 / **0.55** |

- Chance level = 0.10 (10 classes).
- Under strong background replacement LeafCNN predicts mostly **leaf mold**; under blur mostly **late blight** (78% at radius 6).
- The noise advantage of LeafCNN is partly an artefact: its 256 → 128 resize roughly halves the noise σ.

---

## 12. Other plants (out-of-distribution quick test)

⚠️ **Not saved in `results/tables/`**: this came from a one-off script (see progress report 3.12). Re-create it (e.g. as a
section in notebook 05c) before citing it in the final report.

1,120 PlantVillage images of **13 other plants** (apple, corn, grape, potato, …):

| Model | Median confidence | Confidence ≥ 0.5 | Confidence ≥ 0.9 |
|---|---:|---:|---:|
| LeafCNN + aug | 0.86 | 91% | 44% |
| ResNet18 | 0.93 | 94% | 56% |

Every image gets a tomato-disease label; the app's 0.5 warning would catch only 6–9% of them.

---

## 13. Field test

No field photos yet. `data/field_test/` and notebook 05c section 1 are ready. **Don't report a field accuracy.**
