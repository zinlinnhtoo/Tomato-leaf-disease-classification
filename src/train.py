"""Reusable PyTorch training loop, used for the DNN, the CNN and ResNet18.

    train_one_epoch() - one pass over the training data, updating the weights
    evaluate()        - loss, accuracy and predictions on a dataset (no updates)
    fit()             - full training with best-model saving and early stopping
    plot_history()    - loss / accuracy curves for train vs. validation

Early stopping and model selection use the VALIDATION set only.
The test set is never passed to these functions during development.
"""

import copy
import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.config import FIGURE_DPI
from src.utils import save_figure

TRAIN_COLOR = "#257de0"  # blue
VAL_COLOR = "#f47230"    # orange


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    loss_fn: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    """Train the model for one epoch (one pass over all training batches).

    For every batch: forward pass -> loss -> backward pass (gradients via the
    chain rule) -> optimizer step (update the weights).

    Args:
        model: The network to train.
        loader: DataLoader for the training set.
        optimizer: e.g. ``torch.optim.Adam(model.parameters(), lr=1e-3)``.
        loss_fn: e.g. ``nn.CrossEntropyLoss()``.
        device: Where to run (cuda / mps / cpu).

    Returns:
        (mean training loss, training accuracy) over the epoch.
    """
    model.train()  # enables Dropout and makes BatchNorm use batch statistics
    total_loss, correct, seen = 0.0, 0, 0

    for images, labels in tqdm(loader, desc="  train", leave=False, mininterval=1.0):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad()            # gradients add up in PyTorch, so reset them first
        logits = model(images)           # forward pass
        loss = loss_fn(logits, labels)   # mean loss over the batch
        loss.backward()                  # backward pass: compute dLoss/dWeight for every weight
        optimizer.step()                 # update: w <- w - lr * (adapted) gradient

        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size   # undo the batch mean, so we can average correctly
        correct += (logits.argmax(dim=1) == labels).sum().item()
        seen += batch_size

    return total_loss / seen, correct / seen


@torch.no_grad()  # no gradients needed: faster and uses less memory
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    loss_fn: nn.Module,
    device: torch.device,
) -> tuple[float, float, np.ndarray, np.ndarray]:
    """Evaluate the model on a dataset without changing its weights.

    Args:
        model: The network to evaluate.
        loader: DataLoader (validation or, at the very end, test).
        loss_fn: Loss function used for reporting.
        device: Where to run.

    Returns:
        (mean loss, accuracy, all predicted labels, all true labels).
        The label arrays are NumPy arrays, ready for scikit-learn metrics.
    """
    model.eval()  # disables Dropout; BatchNorm uses its running statistics
    total_loss, seen = 0.0, 0
    all_preds, all_labels = [], []

    for images, labels in tqdm(loader, desc="  eval ", leave=False, mininterval=1.0):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        logits = model(images)
        total_loss += loss_fn(logits, labels).item() * labels.size(0)
        seen += labels.size(0)
        all_preds.append(logits.argmax(dim=1).cpu())
        all_labels.append(labels.cpu())

    preds = torch.cat(all_preds).numpy()
    true = torch.cat(all_labels).numpy()
    return total_loss / seen, float((preds == true).mean()), preds, true


def fit(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    epochs: int,
    device: torch.device,
    scheduler: object | None = None,
    early_stopping_patience: int | None = 5,
    save_path: str | Path | None = None,
    loss_fn: nn.Module | None = None,
) -> dict:
    """Train a model with validation monitoring, best-model saving and early stopping.

    After every epoch the model is evaluated on the validation set:
    - If validation accuracy improved, the weights are kept as the new
      "best" (and written to ``save_path``).
    - If it has not improved for ``early_stopping_patience`` epochs in a
      row, training stops early. More epochs would most likely only
      overfit the training data.

    At the end, the **best** weights (not the last ones) are loaded back
    into ``model``.

    Args:
        model: The network (moved to ``device`` here).
        train_loader: Training data.
        val_loader: Validation data (used for model selection only).
        optimizer: Optimizer over ``model.parameters()``.
        epochs: Maximum number of epochs.
        device: cuda / mps / cpu.
        scheduler: Optional learning-rate scheduler. ``ReduceLROnPlateau`` is
            stepped with the validation loss, all others once per epoch.
        early_stopping_patience: Epochs without improvement before stopping
            (None = never stop early).
        save_path: Where to save the best ``state_dict`` (e.g. models/dnn.pt).
            The history is saved next to it as JSON (models/dnn.json).
        loss_fn: Loss function; defaults to ``nn.CrossEntropyLoss()``.

    Returns:
        History dict with per-epoch lists ``train_loss``, ``train_acc``,
        ``val_loss``, ``val_acc``, ``lr``, ``epoch_time_s`` plus
        ``best_epoch`` (1-based), ``best_val_acc``, ``stopped_early`` and
        ``total_time_s``.
    """
    loss_fn = loss_fn or nn.CrossEntropyLoss()
    model.to(device)
    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)

    history: dict = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": [],
                     "lr": [], "epoch_time_s": []}
    best_val_acc, best_epoch, best_state = -1.0, 0, None
    epochs_without_improvement = 0
    stopped_early = False
    start_all = time.perf_counter()

    for epoch in range(1, epochs + 1):
        start = time.perf_counter()
        current_lr = optimizer.param_groups[0]["lr"]
        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, loss_fn, device)
        val_loss, val_acc, _, _ = evaluate(model, val_loader, loss_fn, device)
        epoch_time = time.perf_counter() - start

        for key, value in [("train_loss", train_loss), ("train_acc", train_acc), ("val_loss", val_loss),
                           ("val_acc", val_acc), ("lr", current_lr), ("epoch_time_s", epoch_time)]:
            history[key].append(float(value))

        improved = val_acc > best_val_acc
        if improved:
            best_val_acc, best_epoch = val_acc, epoch
            # deepcopy: otherwise best_state would keep changing as training continues
            best_state = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
            if save_path is not None:
                torch.save(best_state, save_path)
        else:
            epochs_without_improvement += 1

        print(f"Epoch {epoch:>3}/{epochs}  "
              f"train loss {train_loss:.4f} acc {train_acc:.4f} | "
              f"val loss {val_loss:.4f} acc {val_acc:.4f} | "
              f"lr {current_lr:.1e} | {epoch_time:5.1f}s" + ("  * best" if improved else ""))

        if scheduler is not None:
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(val_loss)
            else:
                scheduler.step()

        if early_stopping_patience is not None and epochs_without_improvement >= early_stopping_patience:
            print(f"Early stopping: no improvement in validation accuracy for {early_stopping_patience} epochs.")
            stopped_early = True
            break

    # Restore the best weights, so the returned model is the one we selected.
    if best_state is not None:
        model.load_state_dict(best_state)

    history.update({
        "best_epoch": best_epoch,
        "best_val_acc": float(best_val_acc),
        "stopped_early": stopped_early,
        "total_time_s": float(time.perf_counter() - start_all),
    })
    print(f"Best validation accuracy {best_val_acc:.4f} at epoch {best_epoch} "
          f"(total {history['total_time_s'] / 60:.1f} min)")

    if save_path is not None:
        json_path = save_path.with_suffix(".json")
        json_path.write_text(json.dumps(history, indent=2))
        print(f"Saved best model to {save_path} and history to {json_path}")
    return history


def plot_history(history: dict, title: str, save_path: str | Path | None = None) -> plt.Figure:
    """Plot loss and accuracy per epoch for training vs. validation.

    The best epoch (highest validation accuracy) is marked with a dashed line.
    A growing gap between the training and validation curves is the classic
    sign of overfitting.

    Args:
        history: Dict returned by ``fit``.
        title: Figure title.
        save_path: File name (saved in results/figures/) or full path. None = don't save.

    Returns:
        The matplotlib figure.
    """
    epochs = np.arange(1, len(history["train_loss"]) + 1)
    best_epoch = history.get("best_epoch")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, metric, label in [(axes[0], "loss", "Cross-entropy loss"), (axes[1], "acc", "Accuracy")]:
        ax.plot(epochs, history[f"train_{metric}"], "-o", color=TRAIN_COLOR, linewidth=2,
                markersize=4, label="train")
        ax.plot(epochs, history[f"val_{metric}"], "-o", color=VAL_COLOR, linewidth=2,
                markersize=4, label="validation")
        if best_epoch:
            ax.axvline(best_epoch, color="#555555", linestyle="--", linewidth=1)
        ax.set_xlabel("Epoch")
        ax.set_ylabel(label)
        ax.grid(color="#e6e6e6")
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False)
    if best_epoch:
        # Text in the empty lower-right corner of the accuracy panel (axes coordinates),
        # so it never sits on top of the curves.
        axes[1].text(0.97, 0.05, f"best epoch {best_epoch} (dashed line)\nval acc {history['best_val_acc']:.3f}",
                     transform=axes[1].transAxes, ha="right", va="bottom", fontsize=9, color="#555555",
                     bbox={"facecolor": "white", "edgecolor": "none", "pad": 2})
    axes[0].set_title("Loss")
    axes[1].set_title("Accuracy")
    fig.suptitle(title, fontweight="bold", y=1.02)
    fig.tight_layout()

    if save_path is not None:
        save_path = Path(save_path)
        if save_path.parent == Path("."):           # just a file name -> results/figures/
            save_figure(fig, save_path.name)
        else:
            save_path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(save_path, dpi=FIGURE_DPI, bbox_inches="tight")
    return fig

