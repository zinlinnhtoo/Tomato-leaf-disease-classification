"""Final evaluation helpers: predictions, metrics, timing and statistical tests.

Used by ``notebooks/05_evaluation.ipynb`` (the single test evaluation of the
deep models) and ``notebooks/05b_error_analysis.ipynb`` (which only studies
the mistakes of that same final model; nothing is retrained or tuned).

    predict_torch            - predictions of a PyTorch model on a DataLoader
    predict_proba_torch      - softmax probabilities of a PyTorch model on a DataLoader
    classification_metrics   - accuracy and macro precision / recall / F1
    time_per_image_ms        - average inference time per image (batch size 1)
    training_time_minutes    - total training time from saved fit() histories
    wilson_interval          - 95% confidence interval for an accuracy (closed form)
    bootstrap_interval       - 95% confidence interval for an accuracy (resampling)
    mcnemar_test             - do two classifiers have different error rates?
"""

import json
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
from scipy import stats
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from torch import nn
from torch.utils.data import DataLoader

from src.config import RANDOM_SEED


@torch.no_grad()
def predict_torch(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    """Predict every image in a DataLoader.

    Args:
        model: Trained network (switched to eval mode here).
        loader: DataLoader that is NOT shuffled, so predictions line up with the split order.
        device: cuda / mps / cpu.

    Returns:
        ``(y_true, y_pred)`` as integer NumPy arrays.
    """
    model.to(device)
    model.eval()   # BatchNorm uses its running statistics, Dropout is switched off
    all_true, all_pred = [], []
    for images, labels in loader:
        logits = model(images.to(device))
        all_pred.append(logits.argmax(dim=1).cpu().numpy())
        all_true.append(labels.numpy())
    return np.concatenate(all_true), np.concatenate(all_pred)


@torch.no_grad()
def predict_proba_torch(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    """Softmax class probabilities of a PyTorch model for every image in a DataLoader.

    Args:
        model: Trained network (switched to eval mode here).
        loader: DataLoader that is NOT shuffled.
        device: cuda / mps / cpu.

    Returns:
        ``(y_true, probs)`` where ``probs`` has shape (n_images, n_classes) and each row sums to 1.
    """
    model.to(device)
    model.eval()
    all_true, all_probs = [], []
    for images, labels in loader:
        logits = model(images.to(device))
        all_probs.append(torch.softmax(logits, dim=1).cpu().numpy())
        all_true.append(labels.numpy())
    return np.concatenate(all_true), np.concatenate(all_probs)


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Accuracy plus macro-averaged precision, recall and F1.

    "Macro" means: compute the metric for each class separately, then take the
    plain average. Every class counts equally, however many images it has,
    which is what we want with our imbalanced classes.

    Args:
        y_true: True class labels.
        y_pred: Predicted class labels.

    Returns:
        Dict with keys ``accuracy``, ``precision_macro``, ``recall_macro``, ``f1_macro``.
    """
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision),
        "recall_macro": float(recall),
        "f1_macro": float(f1),
    }


def time_per_image_ms(predict_one: Callable[[int], object], n_images: int, n_warmup: int = 10,
                      synchronize_cuda: bool = False) -> float:
    """Average wall-clock time to classify ONE image, in milliseconds.

    ``predict_one(i)`` must run the full prediction for image number ``i``.
    The first ``n_warmup`` calls are not timed: the first calls are slower
    (memory allocation, GPU kernel loading) and don't represent normal use.

    Args:
        predict_one: Function that classifies image ``i``.
        n_images: Number of timed images.
        n_warmup: Number of untimed warm-up calls.
        synchronize_cuda: Wait for the GPU to finish before reading the clock.
            GPU calls are asynchronous, so without this we would only measure
            how long it takes to *queue* the work.

    Returns:
        Mean time per image in milliseconds.
    """
    for i in range(n_warmup):
        predict_one(i)
    if synchronize_cuda:
        torch.cuda.synchronize()

    start = time.perf_counter()
    for i in range(n_images):
        predict_one(i)
    if synchronize_cuda:
        torch.cuda.synchronize()
    return (time.perf_counter() - start) / n_images * 1000


def training_time_minutes(history_paths: list[Path]) -> float | None:
    """Sum the ``total_time_s`` of one or more fit() history JSON files.

    Args:
        history_paths: JSON files written by ``src.train.fit`` (e.g. both ResNet18 stages).

    Returns:
        Total training time in minutes, or None if a file is missing.
    """
    total_seconds = 0.0
    for path in history_paths:
        if not Path(path).exists():
            return None
        total_seconds += json.loads(Path(path).read_text())["total_time_s"]
    return total_seconds / 60


def wilson_interval(n_correct: int, n_total: int, confidence: float = 0.95) -> tuple[float, float]:
    """Wilson score confidence interval for a proportion (here: accuracy).

    Each test image is treated as an independent yes/no trial (correct or not),
    so the number of correct predictions follows a Binomial(n, p) distribution.
    The Wilson interval is the set of values p that are not rejected by a
    normal-approximation test. Unlike the simple "p ± 1.96·SE" interval, it
    stays inside [0, 1] and is accurate even when p is close to 1, as it is here.

        centre = (p + z²/2n) / (1 + z²/n)
        half   = z / (1 + z²/n) · sqrt( p(1-p)/n + z²/4n² )

    Args:
        n_correct: Number of correct predictions.
        n_total: Number of test images.
        confidence: Confidence level, 0.95 for a 95% interval.

    Returns:
        ``(lower, upper)``
    """
    p = n_correct / n_total
    z = stats.norm.ppf(1 - (1 - confidence) / 2)        # 1.96 for 95%
    denominator = 1 + z**2 / n_total
    centre = (p + z**2 / (2 * n_total)) / denominator
    half_width = z / denominator * np.sqrt(p * (1 - p) / n_total + z**2 / (4 * n_total**2))
    return float(centre - half_width), float(centre + half_width)


def bootstrap_interval(correct: np.ndarray, n_resamples: int = 1000, confidence: float = 0.95,
                       seed: int = RANDOM_SEED) -> tuple[float, float]:
    """Percentile-bootstrap confidence interval for accuracy.

    Idea: pretend the test set is the whole population. Draw ``n_resamples``
    new "test sets" of the same size *with replacement*, compute the accuracy
    of each, and take the middle 95% of those accuracies. This shows how much
    the accuracy would vary if we had drawn a different test set.

    Args:
        correct: Boolean array, True where the prediction was correct.
        n_resamples: Number of bootstrap samples.
        confidence: Confidence level.
        seed: Random seed (reproducible intervals).

    Returns:
        ``(lower, upper)``
    """
    rng = np.random.default_rng(seed)
    n = len(correct)
    accuracies = np.empty(n_resamples)
    for b in range(n_resamples):
        sample_idx = rng.integers(0, n, size=n)          # n indices drawn with replacement
        accuracies[b] = correct[sample_idx].mean()
    alpha = 1 - confidence
    lower, upper = np.quantile(accuracies, [alpha / 2, 1 - alpha / 2])
    return float(lower), float(upper)


def mcnemar_test(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> dict[str, float]:
    """McNemar's test: do two classifiers have the same error rate on the same test set?

    Only the images where the two models *disagree* about correctness matter:

        b = A correct, B wrong
        c = A wrong,   B correct

    Images both get right (or both get wrong) say nothing about which model
    is better. Under the null hypothesis "both models are equally good",
    each disagreement is equally likely to go either way, like a fair coin:
    b ~ Binomial(b + c, 0.5).

    - **Exact p-value:** two-sided binomial test of b against Binomial(b + c, 0.5).
    - **Chi-square version** (classic textbook form, with continuity correction):
      chi² = (|b - c| - 1)² / (b + c), compared with a chi² distribution with 1 df.

    Args:
        y_true: True labels.
        pred_a: Predictions of model A.
        pred_b: Predictions of model B.

    Returns:
        Dict with the 2x2 counts (``both_correct``, ``a_only``, ``b_only``,
        ``both_wrong``), ``chi2``, ``p_value_chi2`` and ``p_value_exact``.
    """
    a_correct = pred_a == y_true
    b_correct = pred_b == y_true
    a_only = int(np.sum(a_correct & ~b_correct))   # b in the formula above
    b_only = int(np.sum(~a_correct & b_correct))   # c in the formula above
    n_discordant = a_only + b_only

    if n_discordant == 0:          # identical correctness on every image: no evidence of a difference
        chi2, p_chi2, p_exact = 0.0, 1.0, 1.0
    else:
        chi2 = (abs(a_only - b_only) - 1) ** 2 / n_discordant
        p_chi2 = float(stats.chi2.sf(chi2, df=1))
        p_exact = float(stats.binomtest(a_only, n_discordant, p=0.5, alternative="two-sided").pvalue)

    return {
        "both_correct": int(np.sum(a_correct & b_correct)),
        "a_only": a_only,
        "b_only": b_only,
        "both_wrong": int(np.sum(~a_correct & ~b_correct)),
        "chi2": float(chi2),
        "p_value_chi2": float(p_chi2),
        "p_value_exact": float(p_exact),
    }
