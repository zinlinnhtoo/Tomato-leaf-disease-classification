"""Neural network architectures for the project.

    DNN              - fully connected network on flattened pixels
    count_parameters - number of trainable weights in a model

(The CNN and the ResNet18 transfer-learning model will be added here later.)
"""

from collections.abc import Sequence

import torch
from torch import nn

from src.config import IMG_SIZE_SMALL, NUM_CLASSES


class DNN(nn.Module):
    """Fully connected deep neural network (multi-layer perceptron) on raw pixels.

    The image (3 x 64 x 64) is flattened into one long vector of
    12 288 numbers, then passed through a stack of hidden layers:

        Flatten -> [Linear -> BatchNorm -> ReLU -> Dropout] x len(hidden_sizes) -> Linear

    - **Linear**: ``z = W h + b``, every input connected to every output.
    - **BatchNorm1d**: rescales each unit to mean 0 / std 1 over the batch,
      which keeps activations in a good range and makes training faster
      and more stable.
    - **ReLU**: ``max(0, z)``, the non-linearity. Without it, stacked linear
      layers would collapse into a single linear layer.
    - **Dropout(p)**: during training, randomly sets a fraction p of the
      units to 0, so the network can't rely on any single unit
      (regularisation against overfitting). Switched off in ``model.eval()``.

    The last layer outputs 10 raw scores (*logits*), one per class. We don't
    apply softmax here because ``nn.CrossEntropyLoss`` does that internally
    (in a numerically more stable way).

    Args:
        img_size: Height/width of the input images.
        hidden_sizes: Number of units in each hidden layer, e.g. (512, 256).
        num_classes: Number of output classes.
        dropout: Dropout probability after each hidden layer.
    """

    def __init__(
        self,
        img_size: int = IMG_SIZE_SMALL,
        hidden_sizes: Sequence[int] = (512, 256),
        num_classes: int = NUM_CLASSES,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        input_size = 3 * img_size * img_size

        layers: list[nn.Module] = [nn.Flatten()]
        previous = input_size
        for hidden in hidden_sizes:
            layers += [
                nn.Linear(previous, hidden),
                nn.BatchNorm1d(hidden),
                nn.ReLU(),
                nn.Dropout(dropout),
            ]
            previous = hidden
        layers.append(nn.Linear(previous, num_classes))  # output layer: logits

        # nn.Sequential runs the layers one after another in forward()
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map a batch of images (B, 3, H, W) to class logits (B, num_classes)."""
        return self.network(x)


def count_parameters(model: nn.Module) -> int:
    """Return the number of trainable parameters (weights + biases) of a model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
