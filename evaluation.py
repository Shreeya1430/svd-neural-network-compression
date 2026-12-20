"""Evaluation suite comparing Truncated SVD and Randomized SVD compression."""

from typing import Dict, Any, List

import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

import config
from compression import compress_model, CompressedModelRecord
from train import evaluate_accuracy


def compute_compression_ratio(orig_params: int, comp_params: int) -> float:
    """Compression Ratio = Original Parameter Count / Compressed Parameter Count."""
    if comp_params <= 0:
        raise ValueError(f"Compressed parameter count must be > 0, got {comp_params}.")
    return orig_params / comp_params


def compute_parameter_reduction(orig_params: int, comp_params: int) -> float:
    """Parameter Reduction (%) = ((Original - Compressed) / Original) * 100."""
    if orig_params <= 0:
        raise ValueError(f"Original parameter count must be > 0, got {orig_params}.")
    return ((orig_params - comp_params) / orig_params) * 100.0


def run_compression_experiments(
    baseline_model: nn.Module,
    baseline_metrics: Dict[str, Any],
    test_loader: DataLoader,
    target_ranks: List[int] = config.TARGET_RANKS,
    selected_layers: List[str] = config.SELECTED_LAYERS,
    oversampling: int = config.RSVD_OVERSAMPLING,
    power_iterations: int = config.RSVD_POWER_ITERATIONS,
    seed: int = config.RSVD_SEED,
    device: torch.device = config.DEVICE,
) -> pd.DataFrame:
    """Compress and evaluate copies of the baseline CNN across methods and ranks.

    Returns:
        DataFrame with one row per (method, target_rank).
    """
    baseline_acc = float(baseline_metrics["Test Accuracy (%)"])
    rows: List[Dict[str, Any]] = []

    methods = [
        ("truncated", "Truncated SVD"),
        ("randomized", "Randomized SVD"),
    ]

    # Snapshot a baseline weight checksum to prove the baseline model is untouched
    baseline_checksum = sum(
        float(p.detach().double().sum().item()) for p in baseline_model.parameters()
    )

    print("\nRunning SVD compression experiments...")
    print(f"  Selected layers:     {selected_layers}")
    print(f"  Target ranks:        {target_ranks}")
    print(
        f"  Randomized SVD cfg:  oversampling={oversampling}, "
        f"power_iterations={power_iterations}, seed={seed}, "
        f"timing_repeats={config.DECOMPOSITION_REPEATS}"
    )

    for method_key, method_label in methods:
        print(f"\n--- {method_label} ---")
        for rank in target_ranks:
            record: CompressedModelRecord = compress_model(
                baseline_model=baseline_model,
                method=method_key,
                target_rank=rank,
                selected_layers=selected_layers,
                oversampling=oversampling,
                power_iterations=power_iterations,
                seed=seed,
                device=device,
            )

            test_acc, test_loss, inference_time = evaluate_accuracy(
                record.model, test_loader, device
            )

            comp_ratio = compute_compression_ratio(
                record.original_total_params, record.compressed_total_params
            )
            param_reduction = compute_parameter_reduction(
                record.original_total_params, record.compressed_total_params
            )
            selected_comp_ratio = compute_compression_ratio(
                record.selected_orig_params, record.selected_comp_params
            )

            row: Dict[str, Any] = {
                "Method": record.method,
                "Target Rank": rank,
                "Test Accuracy (%)": round(test_acc, 4),
                "Test Loss": round(test_loss, 6),
                "Accuracy Drop (%)": round(baseline_acc - test_acc, 4),
                "Parameters": record.compressed_total_params,
                "Compression Ratio": round(comp_ratio, 4),
                "Parameter Reduction (%)": round(param_reduction, 4),
                "Reconstruction Error": round(record.total_frobenius_error, 6),
                "Relative Error": round(record.total_relative_error, 6),
                "Decomposition Time (s)": round(record.total_decomposition_time, 6),
                "Inference Time (s)": round(inference_time, 4),
                "Selected Layer Params (Original)": record.selected_orig_params,
                "Selected Layer Params (Compressed)": record.selected_comp_params,
                "Selected Layer Compression Ratio": round(selected_comp_ratio, 4),
            }

            # Add per-layer reconstruction error and decomposition time columns
            for layer_name in selected_layers:
                lr = record.layer_results[layer_name]
                row[f"{layer_name} Reconstruction Error"] = round(lr.frobenius_error, 6)
                row[f"{layer_name} Decomposition Time (s)"] = round(
                    lr.decomposition_time, 6
                )

            rows.append(row)
            print(
                f"  k={rank:>2} | Acc: {test_acc:6.2f}% | "
                f"Params: {record.compressed_total_params:>7,} | "
                f"CR: {comp_ratio:5.2f}x | Red: {param_reduction:6.2f}% | "
                f"||E||_F: {record.total_frobenius_error:7.4f} | "
                f"Decomp: {record.total_decomposition_time*1000:6.2f} ms | "
                f"Infer: {inference_time:5.2f} s"
            )

    # Confirm baseline model weights were never modified
    after_checksum = sum(
        float(p.detach().double().sum().item()) for p in baseline_model.parameters()
    )
    assert abs(baseline_checksum - after_checksum) < 1e-9, (
        "Baseline model weights were unexpectedly modified during compression!"
    )

    return pd.DataFrame(rows)
