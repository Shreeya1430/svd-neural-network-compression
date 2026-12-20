"""Training and checkpoint persistence for the baseline MNIST CNN."""

import time
from pathlib import Path
from typing import Dict, Any, Tuple

import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

import config
from model import MNISTCNN, count_parameters
from utils import set_seed


def evaluate_accuracy(
    model: nn.Module,
    data_loader: DataLoader,
    device: torch.device = config.DEVICE,
) -> Tuple[float, float, float]:
    """Evaluate classification accuracy, average loss, and inference time.

    Returns:
        (accuracy_percent, avg_loss, inference_time_seconds)
    """
    model.eval()
    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    correct = 0
    total = 0

    if device.type == "cuda":
        torch.cuda.synchronize()
    start_time = time.perf_counter()

    with torch.no_grad():
        for images, labels in data_loader:
            images = images.to(device)
            labels = labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            total_loss += loss.item() * labels.size(0)
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

    if device.type == "cuda":
        torch.cuda.synchronize()
    inference_time = time.perf_counter() - start_time

    accuracy = 100.0 * correct / total if total > 0 else 0.0
    avg_loss = total_loss / total if total > 0 else 0.0
    return accuracy, avg_loss, inference_time


def train_baseline_model(
    train_loader: DataLoader,
    test_loader: DataLoader,
    epochs: int = config.EPOCHS,
    learning_rate: float = config.LEARNING_RATE,
    weight_decay: float = config.WEIGHT_DECAY,
    device: torch.device = config.DEVICE,
    model_path: Path = config.BASELINE_MODEL_PATH,
    history_path: Path = config.BASELINE_HISTORY_PATH,
    seed: int = config.SEED,
) -> Tuple[MNISTCNN, Dict[str, Any]]:
    """Train the baseline CNN from scratch and save checkpoint + metrics."""
    set_seed(seed)

    model = MNISTCNN().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(), lr=learning_rate, weight_decay=weight_decay
    )

    history = []
    print(f"\nTraining baseline MNISTCNN on {device} for {epochs} epochs...")
    train_start = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * labels.size(0)
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

        epoch_train_loss = running_loss / total
        epoch_train_acc = 100.0 * correct / total
        epoch_test_acc, epoch_test_loss, _ = evaluate_accuracy(
            model, test_loader, device
        )

        history.append(
            {
                "Epoch": epoch,
                "Train Loss": epoch_train_loss,
                "Train Accuracy (%)": epoch_train_acc,
                "Test Loss": epoch_test_loss,
                "Test Accuracy (%)": epoch_test_acc,
            }
        )
        print(
            f"  Epoch [{epoch}/{epochs}] | "
            f"Train Loss: {epoch_train_loss:.4f} | "
            f"Train Acc: {epoch_train_acc:.2f}% | "
            f"Test Acc: {epoch_test_acc:.2f}%"
        )

    training_time = time.perf_counter() - train_start

    # Final evaluation on test set to record baseline inference time cleanly
    final_test_acc, final_test_loss, inference_time = evaluate_accuracy(
        model, test_loader, device
    )

    total_params = count_parameters(model)
    metrics: Dict[str, Any] = {
        "Model": "Baseline CNN",
        "Epochs": epochs,
        "Learning Rate": learning_rate,
        "Batch Size": config.BATCH_SIZE,
        "Train Loss": history[-1]["Train Loss"],
        "Train Accuracy (%)": history[-1]["Train Accuracy (%)"],
        "Test Loss": final_test_loss,
        "Test Accuracy (%)": final_test_acc,
        "Total Parameters": total_params,
        "Training Time (s)": training_time,
        "Inference Time (s)": inference_time,
        "Device": str(device),
    }

    # Save checkpoint including metrics so reloading preserves training stats
    model_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "metrics": metrics,
            "history": history,
        },
        model_path,
    )

    # Save epoch-by-epoch training history CSV
    history_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(history).to_csv(history_path, index=False)

    print(f"Saved baseline model to: {model_path}")
    return model, metrics


def load_or_train_baseline(
    train_loader: DataLoader,
    test_loader: DataLoader,
    model_path: Path = config.BASELINE_MODEL_PATH,
    device: torch.device = config.DEVICE,
    force_retrain: bool = config.FORCE_RETRAIN,
) -> Tuple[MNISTCNN, Dict[str, Any]]:
    """Load an existing baseline CNN checkpoint, or train and save if missing."""
    if model_path.exists() and not force_retrain:
        print(f"\nLoading cached baseline CNN from: {model_path}")
        checkpoint = torch.load(model_path, map_location=device, weights_only=False)
        model = MNISTCNN().to(device)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()

        metrics = dict(checkpoint.get("metrics", {}))
        # Re-measure test accuracy & inference time on current device for fair comparison
        test_acc, test_loss, inference_time = evaluate_accuracy(
            model, test_loader, device
        )
        metrics["Test Accuracy (%)"] = test_acc
        metrics["Test Loss"] = test_loss
        metrics["Inference Time (s)"] = inference_time
        metrics["Total Parameters"] = count_parameters(model)
        metrics["Device"] = str(device)
        return model, metrics

    return train_baseline_model(
        train_loader=train_loader,
        test_loader=test_loader,
        device=device,
        model_path=model_path,
    )
