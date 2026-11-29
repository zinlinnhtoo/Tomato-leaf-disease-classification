"""Neural network architectures for the project.

    DNN              - fully connected network on flattened pixels
    LeafCNN          - convolutional network trained from scratch
    build_resnet18   - ImageNet-pretrained ResNet18 with a new 10-class output layer
    set_backbone_trainable - freeze / unfreeze everything except the output layer
    count_parameters - number of trainable weights in a model
"""

from collections.abc import Sequence

import torch
from torch import nn
from torchvision import models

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
        """Build the layers (see the class docstring for the arguments)."""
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


def conv_block(in_channels: int, out_channels: int) -> nn.Sequential:
    """One CNN building block: Conv3x3 -> BatchNorm -> ReLU -> MaxPool(2).

    - **Conv2d(3x3, padding=1)**: slides ``out_channels`` small 3x3 filters over
      the image. Each output value is a dot product between a filter and a
      3x3 patch (over all input channels). padding=1 keeps height/width the same.
      ``bias=False`` because the BatchNorm right after it has its own shift (beta),
      so a conv bias would be redundant.
    - **BatchNorm2d**: normalises each channel over the batch and all positions.
    - **ReLU**: non-linearity.
    - **MaxPool2d(2)**: keeps the largest value in each 2x2 window, so height and
      width are halved. This makes the features a bit tolerant to small shifts
      and lets later filters "see" a larger part of the image.

    Args:
        in_channels: Number of input feature maps.
        out_channels: Number of filters (= output feature maps).

    Returns:
        The block as an ``nn.Sequential``.
    """
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(),
        nn.MaxPool2d(kernel_size=2),
    )


class LeafCNN(nn.Module):
    """Convolutional neural network trained from scratch (input 3 x 128 x 128).

    Four conv blocks double the number of channels while halving the size:

        input   3 x 128 x 128
        block1  32 x 64 x 64
        block2  64 x 32 x 32
        block3 128 x 16 x 16
        block4 256 x  8 x  8
        AdaptiveAvgPool -> 256 numbers (average of each feature map)
        Dropout(0.3) -> Linear(256, 10) -> logits

    Compared with the DNN, a CNN uses **local** filters (each output only looks at
    a 3x3 neighbourhood) and **weight sharing** (the same filter is used at every
    position). That is why it needs far fewer parameters, and why it can detect a
    lesion wherever it appears on the leaf.

    The blocks are stored as separate attributes (``block1`` ... ``block4``) so we
    can look at the intermediate feature maps in the notebook.

    Args:
        num_classes: Number of output classes.
        channels: Number of filters in each of the four blocks.
        dropout: Dropout probability before the final linear layer.
    """

    def __init__(
        self,
        num_classes: int = NUM_CLASSES,
        channels: Sequence[int] = (32, 64, 128, 256),
        dropout: float = 0.3,
    ) -> None:
        """Build the layers (see the class docstring for the arguments)."""
        super().__init__()
        self.block1 = conv_block(3, channels[0])
        self.block2 = conv_block(channels[0], channels[1])
        self.block3 = conv_block(channels[1], channels[2])
        self.block4 = conv_block(channels[2], channels[3])
        # Global average pooling: one number per feature map, whatever the input size.
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(channels[3], num_classes)

    def features(self, x: torch.Tensor) -> list[torch.Tensor]:
        """Return the output of every conv block (used to visualise feature maps)."""
        outputs = []
        for block in [self.block1, self.block2, self.block3, self.block4]:
            x = block(x)
            outputs.append(x)
        return outputs

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map a batch of images (B, 3, 128, 128) to class logits (B, num_classes)."""
        x = self.block4(self.block3(self.block2(self.block1(x))))
        x = self.pool(x)            # (B, 256, 1, 1)
        x = torch.flatten(x, 1)     # (B, 256)
        x = self.dropout(x)
        return self.classifier(x)


def build_resnet18(num_classes: int = NUM_CLASSES, pretrained: bool = True) -> nn.Module:
    """ResNet18 for transfer learning: ImageNet weights plus a new output layer.

    ResNet18 was trained on ImageNet (1.2 million photos, 1000 classes). Its last
    layer ``fc`` is ``Linear(512, 1000)``, one score per ImageNet class. We replace
    it with a fresh ``Linear(512, num_classes)``. Everything before it (the
    "backbone") keeps the pretrained weights and turns an image into 512 features.

    The first call downloads the weights (about 45 MB) to the torch cache folder.

    Args:
        num_classes: Number of output classes.
        pretrained: Load the ImageNet weights (False = random initialisation).

    Returns:
        The model.
    """
    weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.resnet18(weights=weights)
    in_features = model.fc.in_features          # 512
    model.fc = nn.Linear(in_features, num_classes)
    return model


def set_backbone_trainable(model: nn.Module, trainable: bool) -> None:
    """Freeze (``trainable=False``) or unfreeze all layers except the output layer ``fc``.

    A frozen parameter has ``requires_grad=False``: no gradient is computed for it
    and the optimizer never changes it. The output layer always stays trainable.

    Note: freezing does not stop BatchNorm layers from updating their *running*
    mean/variance in ``model.train()`` mode. Those are statistics, not parameters.

    Args:
        model: A model from ``build_resnet18``.
        trainable: True to unfreeze the backbone, False to freeze it.
    """
    for name, parameter in model.named_parameters():
        if name.startswith("fc."):
            parameter.requires_grad = True
        else:
            parameter.requires_grad = trainable


def count_parameters(model: nn.Module) -> int:
    """Return the number of trainable parameters (weights + biases) of a model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
