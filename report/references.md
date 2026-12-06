# References to cite

Ten core references, in the order they are likely to appear in the report, followed by optional extras.
**Confidence:** ✅ = I'm confident the reference exists with these details. ⚠️ = it exists, but double-check the marked detail
(pages, author list or a specific number) before submitting. Check every entry against Google Scholar anyway, and format
them in your course's citation style.

## Core references

1. ✅ **Hughes, D. P., & Salathé, M. (2015).** An open access repository of images on plant health to enable the development of
   mobile disease diagnostics. *arXiv preprint* arXiv:1511.08060.
   → the PlantVillage dataset (Dataset section).

2. ✅ **Mohanty, S. P., Hughes, D. P., & Salathé, M. (2016).** Using deep learning for image-based plant disease detection.
   *Frontiers in Plant Science*, 7, 1419. https://doi.org/10.3389/fpls.2016.01419
   → ≈ 99% on PlantVillage with AlexNet/GoogLeNet, and a large drop on images from other sources.
   ⚠️ If you quote the exact drop (about 31% accuracy), check the number in the paper first.

3. ✅ **He, K., Zhang, X., Ren, S., & Sun, J. (2016).** Deep residual learning for image recognition. *Proceedings of the IEEE
   Conference on Computer Vision and Pattern Recognition (CVPR)*, 770–778.
   → ResNet18.

4. ✅ **Kingma, D. P., & Ba, J. (2015).** Adam: A method for stochastic optimization. *International Conference on Learning
   Representations (ICLR)*. arXiv:1412.6980.
   → Adam optimiser.

5. ✅ **Selvaraju, R. R., Cogswell, M., Das, A., Vedantam, R., Parikh, D., & Batra, D. (2017).** Grad-CAM: Visual explanations
   from deep networks via gradient-based localization. *Proceedings of the IEEE International Conference on Computer Vision
   (ICCV)*, 618–626.
   → Grad-CAM.

6. ✅ **Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., … Duchesnay, É. (2011).** Scikit-learn:
   Machine learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830.
   → all classical models, GridSearchCV, metrics.

7. ✅ **Paszke, A., Gross, S., Massa, F., Lerer, A., Bradbury, J., Chanan, G., … Chintala, S. (2019).** PyTorch: An imperative
   style, high-performance deep learning library. *Advances in Neural Information Processing Systems (NeurIPS)*, 32.
   ⚠️ Page numbers (8024–8035 in the proceedings) — check them if your style requires pages.
   → DNN, CNN, training.

8. ✅ **Ioffe, S., & Szegedy, C. (2015).** Batch normalization: Accelerating deep network training by reducing internal covariate
   shift. *Proceedings of the 32nd International Conference on Machine Learning (ICML)*, PMLR 37, 448–456.
   → BatchNorm (and your `drop_last` finding).

9. ✅ **McNemar, Q. (1947).** Note on the sampling error of the difference between correlated proportions or percentages.
   *Psychometrika*, 12(2), 153–157.
   → McNemar's test. Pair it with Dietterich (1998) below, which recommends it for comparing classifiers.

10. ✅ **Geirhos, R., Jacobsen, J.-H., Michaelis, C., Zemel, R., Brendel, W., Bethge, M., & Wichmann, F. A. (2020).** Shortcut
    learning in deep neural networks. *Nature Machine Intelligence*, 2, 665–673.
    → the black-background shortcut (Discussion).

## Optional extras (pick what you actually use)

- ✅ **Dietterich, T. G. (1998).** Approximate statistical tests for comparing supervised classification learning algorithms.
  *Neural Computation*, 10(7), 1895–1923. → why McNemar's test is appropriate.
- ✅ **Wilson, E. B. (1927).** Probable inference, the law of succession, and statistical inference. *Journal of the American
  Statistical Association*, 22(158), 209–212. → Wilson confidence interval.
- ✅ **Rumelhart, D. E., Hinton, G. E., & Williams, R. J. (1986).** Learning representations by back-propagating errors. *Nature*,
  323, 533–536. → backpropagation.
- ✅ **Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017).** On calibration of modern neural networks. *Proceedings of the
  34th International Conference on Machine Learning (ICML)*, PMLR 70, 1321–1330. → ECE, reliability diagrams.
- ✅ **Dalal, N., & Triggs, B. (2005).** Histograms of oriented gradients for human detection. *CVPR 2005*, 886–893. → HOG features.
- ✅ **Haralick, R. M., Shanmugam, K., & Dinstein, I. (1973).** Textural features for image classification. *IEEE Transactions on
  Systems, Man, and Cybernetics*, SMC-3(6), 610–621. → GLCM texture features.
- ⚠️ **Singh, D., Jain, N., Jain, P., Kayal, P., Kumawat, S., & Batra, N. (2020).** PlantDoc: A dataset for visual plant disease
  detection. *Proceedings of the 7th ACM IKDD CoDS and 25th COMAD*, 249–253. → field dataset for future work.
  Double-check the author list and pages.
- ⚠️ **Ferentinos, K. P. (2018).** Deep learning models for plant disease detection and diagnosis. *Computers and Electronics in
  Agriculture*, 145, 311–318. → another study showing the lab-to-field gap. Double-check volume and pages.
- ✅ **Hendrycks, D., & Gimpel, K. (2017).** A baseline for detecting misclassified and out-of-distribution examples in neural
  networks. *ICLR 2017*. → why softmax confidence fails on other plants; OOD detection as future work.
- ✅ **jacobgil/pytorch-grad-cam** (software): Gildenblat, J., & contributors. *PyTorch library for CAM methods.*
  https://github.com/jacobgil/pytorch-grad-cam → cite as software, with the version you used (1.5.7).

**Lecture notes:** RMSprop has no formal paper. It is usually cited as Tieleman, T., & Hinton, G. (2012), *Lecture 6.5 –
RMSprop*, COURSERA: Neural Networks for Machine Learning. Check whether your course prefers citing a textbook instead
(e.g. Goodfellow, Bengio & Courville, *Deep Learning*, MIT Press, 2016, which also covers backprop, SGD, momentum and Adam).
