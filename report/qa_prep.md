# Likely questions and short answers

Answers are short so you can say them in about 30 seconds. Numbers are from `report/results_summary.md`.

---

**1. 99% accuracy sounds too good. Why should I believe it?**
The test set was used only once per final model, after all choices were made on the validation set, and validation and
test accuracy agree within about 1 point. So 99% is an honest estimate *for PlantVillage-style lab photos*. It is not an
estimate for field photos: the background-swap and robustness tests show accuracy can fall to 20–50% when the conditions
change. That limitation is a main result of the project.

**2. Is ResNet18 better than your own CNN?**
Not on this test set. ResNet18 makes 19 errors against 26, but McNemar's test only looks at images where the two models
disagree (16 vs. 23), and p = 0.34, so that difference could easily be chance. ResNet18 is, however, clearly more robust
to lighting and background changes, so I'd prefer it for real-world use, and LeafCNN if size or speed matters (28× smaller, 5× faster on a CPU).

**3. Why McNemar's test and not just comparing the confidence intervals?**
Both models are tested on the *same* images, so their results are paired, not independent. Overlapping intervals don't
prove that there is no difference, and non-overlapping ones ignore the pairing. McNemar uses only the discordant images,
which is the right test for paired classifiers (Dietterich, 1998). I used the exact binomial version and a Bonferroni
correction for the 10 comparisons.

**4. Why macro-F1 instead of accuracy?**
The classes are imbalanced (14×). A model could do well on accuracy while being poor on mosaic virus (2% of the data).
Macro-F1 averages F1 over classes with equal weight, so every disease counts the same. In our results both metrics give
the same ranking.

**5. Why does a CNN beat the fully connected network so clearly (99% vs. 88%)?**
The DNN flattens the image, so it doesn't know which pixels are neighbours, and a lesion shifted by a few pixels looks
completely different. It also has 6.4 M parameters (98% in the first layer) and overfits. A CNN shares small 3×3 filters
across the whole image: local patterns, translation invariance and 16× fewer parameters, on 4× more pixels.

**6. Why was the colour histogram the best hand-crafted feature, and why did combining features make it worse?**
The diseases change the *distribution* of colours (yellowing, brown lesions), which a histogram captures regardless of
position and rotation. In the combined set, HOG is 1,764 of 1,888 features. After standardisation every feature counts
equally in distances, so the weak HOG part dominates the SVM kernel and KNN distances. Random Forest, which picks features,
suffers much less.

**7. How do you know the model uses the background as a shortcut?**
Three methods agree. The EDA showed that black backgrounds appear almost only with late blight. Grad-CAM puts the heat on
the black background for those images. In the swap test, painting the background of other leaves black turned 73% of them
into "late blight", against 28% for a grey control with the same mask. That last test is causal: only the background was
changed.

**8. What does Adam do differently from SGD, and did it matter here?**
SGD steps in the direction of the negative mini-batch gradient. Momentum adds a running average of past gradients, and Adam
additionally scales each parameter's step by a running estimate of its squared gradient (with bias correction). In our
experiment plain SGD was slowest, while momentum, RMSprop and Adam ended within noise of each other (0.887–0.890). The
learning rate mattered much more than the choice of adaptive optimiser.

**9. How did you make sure there was no data leakage?**
One fixed stratified split, created once and used by every model. Scalers are fitted inside a `Pipeline`, so in
cross-validation they only see the training folds. Hyperparameters, early stopping and the "best model" choice all used
validation data. The best model was fixed before any test number was computed. A full re-run from clean kernels reproduced
every number exactly.

**10. What would you do next to make this usable in a real field?**
First, collect and **test on** real field photos (PlantDoc or our own photos; the field-test notebook is ready). Then train
with randomised backgrounds and much stronger augmentation (lighting, blur, noise), and fine-tune on field images. Also add
a way to say "I don't know": an extra "not a tomato leaf" class or out-of-distribution detection, because the current model
confidently labels apple and grape leaves as tomato diseases.

---

## Quick follow-ups worth having ready
- **"What is a Wilson interval?"** A confidence interval for a proportion that, unlike the normal approximation, stays
  inside [0, 1] and works near 99%. Ours: ±0.4 points for the CNNs.
- **"Why `drop_last=True`?"** A final batch of only 8 images made BatchNorm's running statistics noisy, which caused 10-point
  drops in validation accuracy. Dropping the incomplete batch fixed it.
- **"Is the model calibrated?"** On lab photos yes (ECE 0.010), and a 0.9 threshold gives 99.92% accuracy on 94.7% of images.
  On unfamiliar images the confidence is not trustworthy.
- **"Why didn't transfer learning clearly win?"** 12,712 uniform lab images are enough for a small CNN. Pretraining helps
  most with little data or varied conditions, which is what the robustness tests show.
- **"How much does the seed matter?"** Not measured: each model was trained once. That is a limitation; the variation between
  seeds could be as large as the differences between the CNNs.
