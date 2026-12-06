# Slides outline: 10-minute talk, 12 slides

Timing guide: about 50 seconds per slide, so **one message per slide**. Figures are in `results/figures/`; numbers are
in `report/results_summary.md`. Keep text to 3 short bullets per slide and let the figure carry the slide.

---

### 1. Title (0:00–0:20)
- Plant Leaf Disease Detection: Comparing Classical Machine Learning and Deep Learning
- Your name, course, date
- **Figure:** a strip of 3–4 leaves cropped from `eda_sample_images.png` (optional)

### 2. Problem and question (0:20–1:10)
- Plant diseases → crop losses; a phone photo could give a quick diagnosis
- Published models report ≈ 99% on lab photos (Mohanty et al., 2016), much less on other images
- **Question:** on the same data, how do classical ML, a DNN, a CNN and transfer learning compare, and can we trust 99%?
- **Figure:** none, or one healthy vs. one diseased leaf

### 3. Data (1:10–2:00)
- PlantVillage, tomato: 18,160 lab photos, 10 classes (9 diseases + healthy)
- Imbalanced (29.5% vs. 2.1%) → macro-F1; stratified 70/15/15 split, the test set used once
- **Figure:** `eda_sample_images.png` (or `eda_class_distribution.png` as a small inset)

### 4. Four model families (2:00–2:50)
- Classical: SVM / RF / LogReg / KNN on hand-crafted features (colour, texture, HOG)
- DNN on raw pixels (6.4 M parameters) → LeafCNN from scratch (0.39 M) → ResNet18 pretrained (11.2 M)
- Same split, model selection on validation only
- **Figure:** a simple diagram you draw (four boxes: input → features/network → 10 classes); optionally
  `cnn_convolution_example.png` to show "convolution = sliding dot product"

### 5. The maths behind it, in one slide (2:50–3:40)
- Backpropagation = chain rule; softmax + cross-entropy gradient = **p − y**
- PCA (eigenvectors of the covariance) and convolution as a dot product
- Optimisers: SGD vs. momentum vs. Adam
- **Figure:** `opt_rosenbrock_paths.png` (visually the most striking maths figure)

### 6. Classical ML: colour wins (3:40–4:20)
- Best: SVM-RBF on a 96-number colour histogram, test accuracy **96.2%**
- Adding HOG features *hurt* (93% of the features drowned out the colour signal)
- **Figure:** `sklearn_val_accuracy_heatmap.png`

### 7. Training neural networks (4:20–5:00)
- DNN overfits (95% train vs. 89% val); CNN barely overfits (weight sharing)
- Optimisers: plain SGD slowest; learning rate matters more than the optimiser
- Transfer learning: one fine-tuning epoch 0.89 → 0.97
- **Figure:** `resnet18_vs_cnn.png` (or `opt_val_accuracy.png` if you want to stress optimisation)

### 8. Main result (5:00–6:00) ★ key slide
- ResNet18 **99.3%**, LeafCNN **99.1%**, SVM 96.2%, DNN 88.4% (test set, used once)
- CNNs vs. SVM: p = 2×10⁻¹⁴ → significant. LeafCNN vs. ResNet18: p = 0.34 → **tie**
- LeafCNN: same accuracy, 28× smaller, 5× faster on a CPU
- **Figure:** `final_accuracy_ci.png` (shows the CIs and the tie) or `final_test_accuracy_f1.png`

### 9. Where the model looks: Grad-CAM (6:00–6:50)
- For most diseases the heat is on the lesions ✓
- For black-background late blight: on the **background** ✗
- **Figure:** `gradcam_correct_per_class.png` (or a 2-panel crop of it plus `gradcam_black_background.png`)

### 10. The shortcut test (6:50–7:40) ★ key slide
- Paint the background black → accuracy 99% → **22%**; 73% become "late blight"
- Grey control: 62%, 28% late blight → black itself is the shortcut
- **Figure:** `gradcam_background_swap.png`

### 11. Is 99% real-world? Robustness (7:40–8:40)
- Random background: LeafCNN → 19%, ResNet18 → 52%; dim light (0.3×): 15% vs. 78%
- Pretraining makes the model much more robust, even though the clean test set shows a tie
- Also: confident tomato diagnoses for apple, grape and potato leaves (no "unknown" class)
- **Figure:** `robustness_curves.png` (optionally `robustness_examples.png` small, to show what the edits look like)

### 12. Conclusions and future work (8:40–9:40)
- CNNs ≈ 99% ≫ colour SVM 96% ≫ DNN 88%; the CNNs are tied
- **High lab accuracy ≠ real-world accuracy**: check *what* the model learned
- Next: field photos (PlantDoc / own photos), background randomisation, stronger augmentation, an "unknown" class
- **Figure:** none, or a screenshot of the Gradio demo (`python app.py`)

*(9:40–10:00: thank you / questions.)*

---

## Backup slides (only if asked)
- `final_confusion_matrix_best.png`: which classes get confused
- `final_per_class_f1.png`: early blight is hardest
- `errors_reliability_diagram.png`: calibration (ECE 0.010)
- `opt_learning_rate.png`: the learning-rate experiment
- `eda_pca_eigenleaves.png`: PCA / eigenleaves
- `clustering_2d_pca_tsne.png`: what K-Means finds without labels
- Full McNemar table (`final_mcnemar_pairs.csv`)

## Tips
- Rehearse slides 8, 10 and 11: they carry the story ("which model wins" → "but for the right reasons?" → "and in the real world?").
- A live demo is risky in 10 minutes; a screenshot of the app is safer. Keep the demo for questions if there's time.
- Figures are 150 dpi PNGs. For the slides, crop the multi-panel figures rather than shrinking them.
