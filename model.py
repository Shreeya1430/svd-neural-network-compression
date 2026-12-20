"""Baseline Convolutional Neural Network (CNN) architecture for MNIST."""

import torch
import torch.nn as nn


class MNISTCNN(nn.Module):
    """Compact yet expressive CNN designed for low-rank SVD compression experiments.

    Architecture (for 1 x 28 x 28 input images):
        - conv1: Conv2d(1 -> 32, 3x3, pad=1) + ReLU + MaxPool2d(2x2) -> (32, 14, 14)
        - conv2: Conv2d(32 -> 64, 3x3, pad=1) + ReLU + MaxPool2d(2x2) -> (64, 7, 7)
                 Weight shape: (64, 32, 3, 3) -> matrix W of size (64, 288)
        - fc1:   Linear(3136 -> 128) + ReLU + Dropout(0.25)
                 Weight shape: (128, 3136) -> matrix W of size (128, 3136)
        - fc2:   Linear(128 -> 10) -> class logits

    Parameter breakdown (421,642 total):
        - conv1:     288 +   32 =     320  (kept uncompressed; min dim = 9)
        - conv2:  18,432 +   64 =  18,496  (compressed; min dim = 64)
        - fc1:   401,408 +  128 = 401,536  (compressed; min dim = 128)
        - fc2:     1,280 +   10 =   1,290  (kept uncompressed; output layer)
    """

    def __init__(self, num_classes: int = 10, dropout_rate: float = 0.25) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=32, kernel_size=3, padding=1)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.conv2 = nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.relu3 = nn.ReLU()
        self.dropout = nn.Dropout(p=dropout_rate)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool1(self.relu1(self.conv1(x)))
        x = self.pool2(self.relu2(self.conv2(x)))
        x = self.flatten(x)
        x = self.dropout(self.relu3(self.fc1(x)))
        x = self.fc2(x)
        return x


def count_parameters(model: nn.Module) -> int:
    """Return total number of parameters in a PyTorch module."""
    return sum(p.numel() for p in model.parameters())


def get_layer_summary(model: nn.Module) -> str:
    """Return a formatted text summary of model layers and parameter counts."""
    lines = ["Layer Summary:", "-" * 62]
    lines.append(f"{'Name':<12} {'Type':<18} {'Weight Shape':<18} {'Params':>10}")
    lines.append("-" * 62)
    for name, module in model.named_children():
        params = sum(p.numel() for p in module.parameters())
        if hasattr(module, "weight") and module.weight is not None:
            w_shape = str(tuple(module.weight.shape))
        else:
            w_shape = "-"
        if params > 0:
            lines.append(
                f"{name:<12} {module.__class__.__name__:<18} {w_shape:<18} {params:>10,}"
            )
    lines.append("-" * 62)
    lines.append(f"{'TOTAL':<50} {count_parameters(model):>10,}")
    return "\n".join(lines)
