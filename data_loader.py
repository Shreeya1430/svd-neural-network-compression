"""MNIST dataset loading, normalization, and sample visualization."""

from pathlib import Path
from typing import Tuple

import matplotlib
matplotlib.use("Agg")  # Safe non-interactive backend for scripts/VS Code terminals
import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

import config


def get_mnist_dataloaders(
    batch_size: int = config.BATCH_SIZE,
    test_batch_size: int = config.TEST_BATCH_SIZE,
    data_dir: Path = config.DATA_DIR,
    seed: int = config.SEED,
    num_workers: int = config.NUM_WORKERS,
) -> Tuple[DataLoader, DataLoader, datasets.MNIST, datasets.MNIST]:
    """Download, normalize, and wrap MNIST train/test sets in DataLoaders.

    Returns:
        train_loader, test_loader, train_dataset, test_dataset
    """
    data_dir.mkdir(parents=True, exist_ok=True)

    # Convert PIL images to [0, 1] tensors and standardize using MNIST statistics
    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(config.MNIST_MEAN, config.MNIST_STD),
        ]
    )

    train_dataset = datasets.MNIST(
        root=str(data_dir),
        train=True,
        download=True,
        transform=transform,
    )
    test_dataset = datasets.MNIST(
        root=str(data_dir),
        train=False,
        download=True,
        transform=transform,
    )

    # Seeded generator ensures deterministic shuffling order across runs
    generator = torch.Generator()
    generator.manual_seed(seed)

    pin_memory = config.DEVICE.type == "cuda"

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        generator=generator,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=test_batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    return train_loader, test_loader, train_dataset, test_dataset


def save_sample_images(
    dataset: datasets.MNIST,
    output_path: Path = config.PLOTS_DIR / "sample_mnist_digits.png",
    num_samples: int = config.NUM_SAMPLE_IMAGES,
) -> Path:
    """Save a grid of sample MNIST digits (de-normalized) with their labels."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    cols = 5
    rows = (num_samples + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(2.2 * cols, 2.75 * rows))
    axes = axes.flatten()

    mean = config.MNIST_MEAN[0]
    std = config.MNIST_STD[0]

    for idx in range(len(axes)):
        ax = axes[idx]
        if idx < num_samples:
            image, label = dataset[idx]
            # Invert normalization so pixel intensities lie cleanly in [0, 1]
            img_display = (image.squeeze(0) * std + mean).clamp(0.0, 1.0).numpy()
            ax.imshow(img_display, cmap="gray")
            ax.set_title(f"Label: {label}", fontsize=11, fontweight="bold", pad=6)
        ax.axis("off")

    fig.suptitle("Sample MNIST Handwritten Digits", fontsize=14, fontweight="bold", y=0.98)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.88, bottom=0.03, wspace=0.12, hspace=0.28)
    fig.savefig(output_path, dpi=config.PLOT_DPI, bbox_inches="tight")
    plt.close(fig)
    return output_path
