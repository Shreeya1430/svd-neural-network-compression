"""Service wrapping the existing PyTorch/NumPy SVD compression prototype.

Imports the project's original modules directly without modifying them so that
every number returned by the API comes from actual execution.
"""

import base64
import io
import json
import sys
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import torch
from PIL import Image

# Ensure the project root is importable
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config  # noqa: E402
from compression import compress_model, weight_tensor_to_matrix  # noqa: E402
from data_loader import get_mnist_dataloaders  # noqa: E402
from evaluation import compute_compression_ratio, compute_parameter_reduction  # noqa: E402
from model import MNISTCNN, count_parameters  # noqa: E402
from train import evaluate_accuracy  # noqa: E402


class SVDResearchService:
    """Thread-safe lazy loader for the cached baseline CNN and MNIST test set."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._experiment_lock = threading.Lock()
        self._model: Optional[MNISTCNN] = None
        self._baseline_metrics: Optional[Dict[str, Any]] = None
        self._test_loader = None
        self._test_dataset = None
        self._device = config.DEVICE
        # Cache compressed models & 10k evaluation results by (rank, p, q, seed)
        self._compressed_cache: Dict[tuple, Dict[str, Any]] = {}
        self._eval_cache: Dict[tuple, Dict[str, Any]] = {}
        self._digit_indices: Optional[Dict[int, List[int]]] = None

    def _ensure_data_loaded(self) -> None:
        if self._test_loader is not None and self._test_dataset is not None:
            return
        with self._lock:
            if self._test_loader is None or self._test_dataset is None:
                _, test_loader, _, test_dataset = get_mnist_dataloaders(
                    batch_size=config.BATCH_SIZE,
                    test_batch_size=config.TEST_BATCH_SIZE,
                    data_dir=config.DATA_DIR,
                    seed=config.SEED,
                    num_workers=0,
                )
                self._test_loader = test_loader
                self._test_dataset = test_dataset

    def _ensure_model_loaded(self) -> None:
        if self._model is not None:
            return
        if not config.BASELINE_MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Baseline model not found at {config.BASELINE_MODEL_PATH}. "
                "Run 'python main.py' first to train and cache baseline_cnn.pth."
            )
        with self._lock:
            if self._model is None:
                checkpoint = torch.load(
                    config.BASELINE_MODEL_PATH,
                    map_location=self._device,
                    weights_only=False,
                )
                model = MNISTCNN().to(self._device)
                model.load_state_dict(checkpoint["model_state_dict"])
                model.eval()
                self._model = model
                self._baseline_metrics = dict(checkpoint.get("metrics", {}))

    def get_health(self) -> Dict[str, Any]:
        return {
            "status": "ok",
            "device": str(self._device),
            "cuda_available": torch.cuda.is_available(),
            "baseline_model_exists": config.BASELINE_MODEL_PATH.exists(),
            "results_csv_exists": config.COMPARISON_RESULTS_PATH.exists(),
            "baseline_csv_exists": config.BASELINE_METRICS_PATH.exists(),
            "model_loaded_in_memory": self._model is not None,
        }

    def get_environment_info(self) -> Optional[Dict[str, Any]]:
        if not config.ENV_INFO_PATH.exists():
            return None
        with open(config.ENV_INFO_PATH, "r", encoding="utf-8") as f:
            return json.load(f)

    def get_config_info(self) -> Dict[str, Any]:
        return {
            "project_title": (
                "Accuracy–Compression Trade-offs in Neural-Network Layers "
                "Using Truncated and Randomized SVD"
            ),
            "subject": "22MAT230 — Mathematics for Computing-4",
            "dataset": "MNIST",
            "model_name": "MNISTCNN",
            "device": str(self._device),
            "cuda_available": torch.cuda.is_available(),
            "seed": config.SEED,
            "default_selected_layers": list(config.SELECTED_LAYERS),
            "default_target_ranks": list(config.TARGET_RANKS),
            "default_oversampling": config.RSVD_OVERSAMPLING,
            "default_power_iterations": config.RSVD_POWER_ITERATIONS,
            "eligible_layers": [
                {
                    "name": "conv2",
                    "type": "Conv2d",
                    "weight_shape": [64, 32, 3, 3],
                    "matrix_shape": [64, 288],
                    "max_rank": 64,
                    "break_even_rank": 52,
                    "original_weight_params": 64 * 288,
                },
                {
                    "name": "fc1",
                    "type": "Linear",
                    "weight_shape": [128, 3136],
                    "matrix_shape": [128, 3136],
                    "max_rank": 128,
                    "break_even_rank": 122,
                    "original_weight_params": 128 * 3136,
                },
            ],
            "environment": self.get_environment_info(),
        }

    def get_architecture(self) -> Dict[str, Any]:
        """Return detailed layer-by-layer specification of MNISTCNN."""
        model_info_layers = [
            {
                "id": "input",
                "name": "Input Image",
                "type": "Tensor",
                "category": "input",
                "input_shape": "1 × 28 × 28",
                "output_shape": "1 × 28 × 28",
                "weight_shape": None,
                "matrix_shape": None,
                "params": 0,
                "compressible": False,
                "selected_for_compression": False,
                "description": "Normalized MNIST grayscale handwritten digit (mean 0.1307, std 0.3081).",
            },
            {
                "id": "conv1",
                "name": "conv1",
                "type": "Conv2d (3×3, pad=1)",
                "category": "conv",
                "input_shape": "1 × 28 × 28",
                "output_shape": "32 × 28 × 28",
                "weight_shape": "32 × 1 × 3 × 3",
                "matrix_shape": "32 × 9",
                "params": 320,
                "weight_params": 288,
                "bias_params": 32,
                "max_rank": 9,
                "break_even_rank": 7.0,
                "compressible": False,
                "selected_for_compression": False,
                "description": "Extracts low-level edges and strokes. Matrix min dimension is only 9, so kept uncompressed.",
            },
            {
                "id": "relu1",
                "name": "relu1",
                "type": "ReLU",
                "category": "activation",
                "input_shape": "32 × 28 × 28",
                "output_shape": "32 × 28 × 28",
                "weight_shape": None,
                "matrix_shape": None,
                "params": 0,
                "compressible": False,
                "selected_for_compression": False,
                "description": "Element-wise non-linearity f(x) = max(0, x).",
            },
            {
                "id": "pool1",
                "name": "pool1",
                "type": "MaxPool2d (2×2)",
                "category": "pool",
                "input_shape": "32 × 28 × 28",
                "output_shape": "32 × 14 × 14",
                "weight_shape": None,
                "matrix_shape": None,
                "params": 0,
                "compressible": False,
                "selected_for_compression": False,
                "description": "Downsamples spatial resolution by 2× while preserving strongest activations.",
            },
            {
                "id": "conv2",
                "name": "conv2",
                "type": "Conv2d (3×3, pad=1)",
                "category": "conv",
                "input_shape": "32 × 14 × 14",
                "output_shape": "64 × 14 × 14",
                "weight_shape": "64 × 32 × 3 × 3",
                "matrix_shape": "64 × 288",
                "params": 18496,
                "weight_params": 18432,
                "bias_params": 64,
                "max_rank": 64,
                "break_even_rank": 52.36,
                "compressible": True,
                "selected_for_compression": True,
                "description": "Learns higher-order digit curves and motifs. Flattened row-major to (64, 288) and factorized into Conv2d(32→k, 3×3) + Conv2d(k→64, 1×1).",
            },
            {
                "id": "relu2",
                "name": "relu2",
                "type": "ReLU",
                "category": "activation",
                "input_shape": "64 × 14 × 14",
                "output_shape": "64 × 14 × 14",
                "weight_shape": None,
                "matrix_shape": None,
                "params": 0,
                "compressible": False,
                "selected_for_compression": False,
                "description": "Element-wise non-linearity after second convolution.",
            },
            {
                "id": "pool2",
                "name": "pool2",
                "type": "MaxPool2d (2×2)",
                "category": "pool",
                "input_shape": "64 × 14 × 14",
                "output_shape": "64 × 7 × 7",
                "weight_shape": None,
                "matrix_shape": None,
                "params": 0,
                "compressible": False,
                "selected_for_compression": False,
                "description": "Reduces spatial feature maps to 7×7 before dense projection.",
            },
            {
                "id": "flatten",
                "name": "flatten",
                "type": "Flatten",
                "category": "reshape",
                "input_shape": "64 × 7 × 7",
                "output_shape": "3136",
                "weight_shape": None,
                "matrix_shape": None,
                "params": 0,
                "compressible": False,
                "selected_for_compression": False,
                "description": "Reshapes 3D feature tensor (64, 7, 7) into a 3,136-element feature vector.",
            },
            {
                "id": "fc1",
                "name": "fc1",
                "type": "Linear (3136 → 128)",
                "category": "fc",
                "input_shape": "3136",
                "output_shape": "128",
                "weight_shape": "128 × 3136",
                "matrix_shape": "128 × 3136",
                "params": 401536,
                "weight_params": 401408,
                "bias_params": 128,
                "max_rank": 128,
                "break_even_rank": 122.98,
                "compressible": True,
                "selected_for_compression": True,
                "description": "Dominates the model (95.23% of total parameters). Factorized directly into Linear(3136→k) + Linear(k→128) using B and A.",
            },
            {
                "id": "relu3",
                "name": "relu3",
                "type": "ReLU",
                "category": "activation",
                "input_shape": "128",
                "output_shape": "128",
                "weight_shape": None,
                "matrix_shape": None,
                "params": 0,
                "compressible": False,
                "selected_for_compression": False,
                "description": "Non-linear activation on the 128-dim latent embedding.",
            },
            {
                "id": "dropout",
                "name": "dropout",
                "type": "Dropout (p=0.25)",
                "category": "regularization",
                "input_shape": "128",
                "output_shape": "128",
                "weight_shape": None,
                "matrix_shape": None,
                "params": 0,
                "compressible": False,
                "selected_for_compression": False,
                "description": "Active only during training to prevent overfitting; identity during evaluation.",
            },
            {
                "id": "fc2",
                "name": "fc2",
                "type": "Linear (128 → 10)",
                "category": "output",
                "input_shape": "128",
                "output_shape": "10 logits",
                "weight_shape": "10 × 128",
                "matrix_shape": "10 × 128",
                "params": 1290,
                "weight_params": 1280,
                "bias_params": 10,
                "max_rank": 10,
                "break_even_rank": 9.28,
                "compressible": False,
                "selected_for_compression": False,
                "description": "Final classification head producing logits for digits 0–9. Kept uncompressed to preserve class separation.",
            },
        ]
        total_params = sum(l["params"] for l in model_info_layers)
        selected_weight_params = sum(
            l.get("weight_params", 0)
            for l in model_info_layers
            if l.get("selected_for_compression")
        )
        return {
            "model_name": "MNISTCNN",
            "total_params": total_params,
            "selected_layers": list(config.SELECTED_LAYERS),
            "selected_weight_params": selected_weight_params,
            "selected_weight_share_pct": round(100.0 * selected_weight_params / total_params, 2),
            "layers": model_info_layers,
        }

    def get_mnist_samples(self, count: int = 12) -> Dict[str, Any]:
        """Return real MNIST test images with actual baseline CNN predictions."""
        self._ensure_data_loaded()
        self._ensure_model_loaded()
        assert self._model is not None and self._test_dataset is not None

        mean = config.MNIST_MEAN[0]
        std = config.MNIST_STD[0]
        samples = []

        # Pick diverse indices spanning all digits early in the test set
        chosen_indices = list(range(min(count, len(self._test_dataset))))
        with torch.no_grad():
            for idx in chosen_indices:
                img_tensor, true_label = self._test_dataset[idx]
                logits = self._model(img_tensor.unsqueeze(0).to(self._device))
                probs = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()
                pred_label = int(np.argmax(probs))
                confidence = float(probs[pred_label]) * 100.0

                # De-normalize to uint8 grayscale PNG for display
                arr = (
                    (img_tensor.squeeze(0) * std + mean)
                    .clamp(0.0, 1.0)
                    .numpy()
                    * 255.0
                ).astype(np.uint8)
                pil_img = Image.fromarray(arr, mode="L").resize(
                    (112, 112), resample=Image.NEAREST
                )
                buf = io.BytesIO()
                pil_img.save(buf, format="PNG")
                b64 = base64.b64encode(buf.getvalue()).decode("ascii")

                samples.append(
                    {
                        "index": idx,
                        "image_data_url": f"data:image/png;base64,{b64}",
                        "true_label": int(true_label),
                        "predicted_label": pred_label,
                        "correct": pred_label == int(true_label),
                        "confidence_pct": round(confidence, 2),
                    }
                )

        return {
            "source": "MNIST Test Set + Cached Baseline MNISTCNN",
            "samples": samples,
        }

    def get_singular_value_spectra(self) -> Dict[str, Any]:
        """Compute exact singular value spectra of the baseline compressible layers."""
        self._ensure_model_loaded()
        assert self._model is not None

        spectra = {}
        for layer_name in config.SELECTED_LAYERS:
            layer = getattr(self._model, layer_name)
            W = weight_tensor_to_matrix(layer.weight).astype(np.float64)
            s = np.linalg.svd(W, compute_uv=False)
            energy = s ** 2
            cum_energy_pct = (np.cumsum(energy) / np.sum(energy)) * 100.0
            spectra[layer_name] = {
                "matrix_shape": list(W.shape),
                "singular_values": [round(float(v), 6) for v in s],
                "cumulative_energy_pct": [round(float(v), 4) for v in cum_energy_pct],
            }
        return {"layers": spectra}

    def get_data_preparation_info(self) -> Dict[str, Any]:
        """Return actual MNIST loading, normalization, tensor, and DataLoader specs."""
        from torchvision import datasets as _tv_ds, transforms as _tv_tr

        self._ensure_data_loaded()
        assert self._test_dataset is not None

        # Load training split metadata (no re-download if cached)
        train_ds = _tv_ds.MNIST(
            root=str(config.DATA_DIR),
            train=True,
            download=False,
            transform=_tv_tr.ToTensor(),
        )
        raw_test_ds = _tv_ds.MNIST(
            root=str(config.DATA_DIR),
            train=False,
            download=False,
            transform=_tv_tr.ToTensor(),
        )

        # Compute exact raw stats from first 2,000 test tensors for instant responsiveness
        sample_raw = torch.stack([raw_test_ds[i][0] for i in range(min(2000, len(raw_test_ds)))])
        norm_sample = (sample_raw - config.MNIST_MEAN[0]) / config.MNIST_STD[0]

        train_targets = train_ds.targets
        test_targets = self._test_dataset.targets
        class_dist = [
            {
                "digit": d,
                "train_count": int((train_targets == d).sum().item()),
                "test_count": int((test_targets == d).sum().item()),
            }
            for d in range(10)
        ]

        # Single real sample showing raw [0..255] vs normalized float preview
        raw_one = raw_test_ds[0][0]
        norm_one = self._test_dataset[0][0]
        one_label = int(self._test_dataset[0][1])
        # Downsample 28x28 -> 7x7 real mean pool for compact table view
        raw_7x7 = torch.nn.functional.avg_pool2d(raw_one.unsqueeze(0), 4).squeeze().numpy() * 255.0
        norm_7x7 = torch.nn.functional.avg_pool2d(norm_one.unsqueeze(0), 4).squeeze().numpy()

        return {
            "dataset_name": "MNIST Handwritten Digits",
            "train_size": int(len(train_ds)),
            "test_size": int(len(self._test_dataset)),
            "total_images": int(len(train_ds) + len(self._test_dataset)),
            "image_shape": [1, 28, 28],
            "num_classes": 10,
            "train_batch_size": config.BATCH_SIZE,
            "test_batch_size": config.TEST_BATCH_SIZE,
            "train_batches": int((len(train_ds) + config.BATCH_SIZE - 1) // config.BATCH_SIZE),
            "test_batches": int((len(self._test_dataset) + config.TEST_BATCH_SIZE - 1) // config.TEST_BATCH_SIZE),
            "random_seed": config.SEED,
            "normalization_mean": config.MNIST_MEAN[0],
            "normalization_std": config.MNIST_STD[0],
            "raw_stats": {
                "min": round(float(sample_raw.min().item()), 4),
                "max": round(float(sample_raw.max().item()), 4),
                "mean": round(float(sample_raw.mean().item()), 4),
                "std": round(float(sample_raw.std().item()), 4),
            },
            "normalized_stats": {
                "min": round(float(norm_sample.min().item()), 4),
                "max": round(float(norm_sample.max().item()), 4),
                "mean": round(float(norm_sample.mean().item()), 4),
                "std": round(float(norm_sample.std().item()), 4),
            },
            "class_distribution": class_dist,
            "sample_comparison": {
                "index": 0,
                "label": one_label,
                "image_url": self._tensor_to_png_data_url(norm_one, size=112),
                "raw_patch_7x7": [[round(float(v), 0) for v in row] for row in raw_7x7],
                "norm_patch_7x7": [[round(float(v), 2) for v in row] for row in norm_7x7],
            },
            "isolation_note": "The 10,000-image test set is strictly held out from training, shuffling, and rank tuning.",
        }

    def get_layer_matrix_preview(
        self, layer_name: str, rows: int = 16, cols: int = 24
    ) -> Dict[str, Any]:
        """Return a real trained weight-matrix slice + full exact matrix statistics."""
        self._ensure_model_loaded()
        assert self._model is not None

        if layer_name not in ("conv2", "fc1", "conv1", "fc2"):
            raise ValueError(f"Unsupported layer '{layer_name}'.")

        layer = getattr(self._model, layer_name)
        W = weight_tensor_to_matrix(layer.weight).astype(np.float64)
        m, n = W.shape
        orig_shape = list(layer.weight.shape)
        r_count = min(max(4, rows), m)
        c_count = min(max(4, cols), n)

        # Deterministic real slice from the top-left corner of W (no fabrication)
        slice_mat = W[:r_count, :c_count]

        # Also return a real 12x12 sub-block for interactive exact SVD in Ch 03/04
        # (computed from real trained weights of the selected layer!)
        svd_n = min(12, m, n)
        if layer_name in ("conv2", "fc1"):
            block = W[:svd_n, :svd_n]
            block_s = np.linalg.svd(block, compute_uv=False)
        else:
            block = W[:min(8, m), :min(8, n)]
            block_s = np.linalg.svd(block, compute_uv=False)

        fro_norm = float(np.linalg.norm(W, ord="fro"))
        return {
            "layer_name": layer_name,
            "tensor_shape": orig_shape,
            "matrix_shape": [m, n],
            "total_weights": int(m * n),
            "bias_params": int(layer.bias.numel()) if layer.bias is not None else 0,
            "frobenius_norm": round(fro_norm, 6),
            "min_value": round(float(W.min()), 6),
            "max_value": round(float(W.max()), 6),
            "mean_value": round(float(W.mean()), 6),
            "std_value": round(float(W.std()), 6),
            "near_zero_pct": round(float((np.abs(W) < 0.01).mean() * 100.0), 2),
            "slice_shape": [r_count, c_count],
            "slice_values": [[round(float(v), 5) for v in row] for row in slice_mat],
            "block_shape": [int(block.shape[0]), int(block.shape[1])],
            "block_values": [[round(float(v), 5) for v in row] for row in block],
            "block_singular_values": [round(float(v), 6) for v in block_s],
            "note": (
                f"Real top-left {r_count}×{c_count} slice and statistics from the "
                f"full {m}×{n} trained weight matrix in baseline_cnn.pth."
            ),
        }

    def get_results(self) -> Dict[str, Any]:
        """Read latest baseline metrics, training history, and SVD comparison CSVs."""
        baseline: Optional[Dict[str, Any]] = None
        history: List[Dict[str, Any]] = []
        comparison: List[Dict[str, Any]] = []

        if config.BASELINE_METRICS_PATH.exists():
            df_base = pd.read_csv(config.BASELINE_METRICS_PATH)
            if not df_base.empty:
                baseline = df_base.iloc[0].to_dict()

        if config.BASELINE_HISTORY_PATH.exists():
            df_hist = pd.read_csv(config.BASELINE_HISTORY_PATH)
            history = df_hist.to_dict(orient="records")

        if config.COMPARISON_RESULTS_PATH.exists():
            df_comp = pd.read_csv(config.COMPARISON_RESULTS_PATH)
            comparison = df_comp.to_dict(orient="records")

        return {
            "available": len(comparison) > 0,
            "baseline": baseline,
            "history": history,
            "comparison": comparison,
            "environment": self.get_environment_info(),
            "csv_path": str(config.COMPARISON_RESULTS_PATH),
        }

    def list_plots(self) -> Dict[str, Any]:
        """List saved Matplotlib PNG plots available in results/plots/."""
        if not config.PLOTS_DIR.exists():
            return {"plots": []}

        label_map = {
            "sample_mnist_digits.png": "Sample MNIST Handwritten Digits",
            "baseline_training_curves.png": "Baseline CNN Training Curves",
            "baseline_vs_compressed_accuracy.png": "Baseline vs Compressed Accuracy",
            "accuracy_vs_rank.png": "Test Accuracy vs Target Rank",
            "compression_ratio_vs_rank.png": "Compression Ratio vs Target Rank",
            "reconstruction_error_vs_rank.png": "Frobenius Reconstruction Error vs Target Rank",
            "reconstruction_error_by_layer.png": "Per-Layer Reconstruction Error",
            "decomposition_time_comparison.png": "Decomposition Time Comparison",
            "accuracy_vs_compression_ratio.png": "Accuracy vs Compression Ratio Trade-off",
        }
        plots = []
        for path in sorted(config.PLOTS_DIR.glob("*.png")):
            plots.append(
                {
                    "filename": path.name,
                    "title": label_map.get(
                        path.name,
                        path.stem.replace("_", " ").title(),
                    ),
                    "url": f"/api/plots/{path.name}",
                    "size_bytes": path.stat().st_size,
                }
            )
        return {"plots": plots}

    def run_experiment(
        self,
        method: str,
        target_rank: int,
        selected_layers: List[str],
        oversampling: int,
        power_iterations: int,
        seed: int,
        timing_repeats: int = 3,
    ) -> Dict[str, Any]:
        """Execute a real SVD compression + MNIST test evaluation run."""
        self._ensure_data_loaded()
        self._ensure_model_loaded()
        assert self._model is not None and self._test_loader is not None

        # Validate rank against the smallest selected layer dimension
        layer_limits = {"conv2": 64, "fc1": 128}
        max_valid_rank = min(layer_limits[name] for name in selected_layers)
        if target_rank > max_valid_rank:
            raise ValueError(
                f"Target rank k={target_rank} exceeds the maximum valid rank "
                f"({max_valid_rank}) for selected layers {selected_layers}."
            )

        with self._experiment_lock:
            record = compress_model(
                baseline_model=self._model,
                method=method,
                target_rank=target_rank,
                selected_layers=selected_layers,
                oversampling=oversampling,
                power_iterations=power_iterations,
                seed=seed,
                device=self._device,
                decomposition_repeats=timing_repeats,
            )

            test_acc, test_loss, inference_time = evaluate_accuracy(
                record.model, self._test_loader, self._device
            )

        # Retrieve baseline test accuracy from CSV or cached checkpoint
        baseline_acc = 0.0
        if self._baseline_metrics and "Test Accuracy (%)" in self._baseline_metrics:
            baseline_acc = float(self._baseline_metrics["Test Accuracy (%)"])
        elif config.BASELINE_METRICS_PATH.exists():
            df_b = pd.read_csv(config.BASELINE_METRICS_PATH)
            if not df_b.empty:
                baseline_acc = float(df_b.iloc[0]["Test Accuracy (%)"])

        comp_ratio = compute_compression_ratio(
            record.original_total_params, record.compressed_total_params
        )
        selected_comp_ratio = compute_compression_ratio(
            record.selected_orig_params, record.selected_comp_params
        )
        param_reduction = compute_parameter_reduction(
            record.original_total_params, record.compressed_total_params
        )

        layer_dtos = []
        for lname in selected_layers:
            lr = record.layer_results[lname]
            layer_dtos.append(
                {
                    "layer_name": lname,
                    "matrix_shape": list(lr.matrix_shape),
                    "target_rank": lr.target_rank,
                    "original_params": lr.original_params,
                    "compressed_params": lr.compressed_params,
                    "compression_ratio": round(
                        compute_compression_ratio(
                            lr.original_params, lr.compressed_params
                        ),
                        4,
                    ),
                    "frobenius_error": round(lr.frobenius_error, 6),
                    "relative_error": round(lr.relative_error, 6),
                    "decomposition_time_s": round(lr.decomposition_time, 6),
                }
            )

        return {
            "method": record.method,
            "method_key": method,
            "target_rank": target_rank,
            "selected_layers": list(selected_layers),
            "oversampling": oversampling if method == "randomized" else None,
            "power_iterations": power_iterations if method == "randomized" else None,
            "seed": seed,
            "original_total_params": record.original_total_params,
            "compressed_total_params": record.compressed_total_params,
            "selected_orig_params": record.selected_orig_params,
            "selected_comp_params": record.selected_comp_params,
            "compression_ratio": round(comp_ratio, 4),
            "selected_compression_ratio": round(selected_comp_ratio, 4),
            "parameter_reduction_pct": round(param_reduction, 4),
            "frobenius_error": round(record.total_frobenius_error, 6),
            "relative_error": round(record.total_relative_error, 6),
            "baseline_accuracy_pct": round(baseline_acc, 4),
            "test_accuracy_pct": round(test_acc, 4),
            "accuracy_drop_pct": round(baseline_acc - test_acc, 4),
            "test_loss": round(test_loss, 6),
            "decomposition_time_s": round(record.total_decomposition_time, 6),
            "inference_time_s": round(inference_time, 4),
            "device": str(self._device),
            "layer_results": layer_dtos,
        }

    # ==========================================================================
    # REAL MNIST APPLICATION FEATURES: Explorer, Custom Draw/Upload, Evaluation
    # ==========================================================================

    def _get_or_build_compressed_pair(
        self, rank: int, oversampling: int = 10, power_iterations: int = 2, seed: int = 42
    ) -> Dict[str, Any]:
        """Cache real Truncated and Randomized SVD models at the given rank."""
        self._ensure_model_loaded()
        assert self._model is not None
        key = (rank, oversampling, power_iterations, seed)
        if key in self._compressed_cache:
            return self._compressed_cache[key]

        with self._experiment_lock:
            if key in self._compressed_cache:
                return self._compressed_cache[key]
            trunc_rec = compress_model(
                baseline_model=self._model,
                method="truncated",
                target_rank=rank,
                selected_layers=list(config.SELECTED_LAYERS),
                oversampling=oversampling,
                power_iterations=power_iterations,
                seed=seed,
                device=self._device,
                decomposition_repeats=3,
            )
            rand_rec = compress_model(
                baseline_model=self._model,
                method="randomized",
                target_rank=rank,
                selected_layers=list(config.SELECTED_LAYERS),
                oversampling=oversampling,
                power_iterations=power_iterations,
                seed=seed,
                device=self._device,
                decomposition_repeats=3,
            )
            pair = {"truncated": trunc_rec, "randomized": rand_rec}
            # Keep cache compact
            if len(self._compressed_cache) >= 6:
                self._compressed_cache.clear()
            self._compressed_cache[key] = pair
            return pair

    def _tensor_to_png_data_url(self, img_tensor: torch.Tensor, size: int = 112) -> str:
        """Convert normalized MNIST tensor (1,28,28) to displayable PNG data URL."""
        mean = config.MNIST_MEAN[0]
        std = config.MNIST_STD[0]
        arr = ((img_tensor.squeeze(0) * std + mean).clamp(0.0, 1.0).numpy() * 255.0).astype(
            np.uint8
        )
        pil_img = Image.fromarray(arr, mode="L").resize((size, size), resample=Image.NEAREST)
        buf = io.BytesIO()
        pil_img.save(buf, format="PNG")
        return f"data:image/png;base64,{base64.b64encode(buf.getvalue()).decode('ascii')}"

    def _predict_single(self, model: torch.nn.Module, x: torch.Tensor) -> Dict[str, Any]:
        model.eval()
        with torch.no_grad():
            logits = model(x.to(self._device))
            probs = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()
        pred = int(np.argmax(probs))
        return {
            "predicted_label": pred,
            "confidence_pct": round(float(probs[pred]) * 100.0, 2),
            "probabilities": [round(float(p) * 100.0, 2) for p in probs],
        }

    def _ensure_digit_index(self) -> Dict[int, List[int]]:
        self._ensure_data_loaded()
        assert self._test_dataset is not None
        if self._digit_indices is None:
            idx_map: Dict[int, List[int]] = {d: [] for d in range(10)}
            targets = self._test_dataset.targets
            for i in range(len(targets)):
                idx_map[int(targets[i])].append(i)
            self._digit_indices = idx_map
        return self._digit_indices

    def get_mnist_explorer(
        self,
        digit: Optional[int] = None,
        page: int = 1,
        page_size: int = 20,
        rank: int = 20,
    ) -> Dict[str, Any]:
        """Return paginated real MNIST test images with predictions from all 3 models."""
        self._ensure_data_loaded()
        self._ensure_model_loaded()
        assert self._model is not None and self._test_dataset is not None

        idx_map = self._ensure_digit_index()
        if digit is not None and 0 <= digit <= 9:
            pool = idx_map[digit]
        else:
            pool = list(range(len(self._test_dataset)))

        total = len(pool)
        total_pages = max(1, (total + page_size - 1) // page_size)
        page = max(1, min(page, total_pages))
        start = (page - 1) * page_size
        chosen = pool[start : start + page_size]

        pair = self._get_or_build_compressed_pair(rank=rank)
        items = []
        for idx in chosen:
            img_tensor, true_label = self._test_dataset[idx]
            x = img_tensor.unsqueeze(0)
            p_base = self._predict_single(self._model, x)
            p_trunc = self._predict_single(pair["truncated"].model, x)
            p_rand = self._predict_single(pair["randomized"].model, x)
            tl = int(true_label)
            items.append(
                {
                    "index": idx,
                    "true_label": tl,
                    "image_data_url": self._tensor_to_png_data_url(img_tensor, size=84),
                    "baseline": {**p_base, "correct": p_base["predicted_label"] == tl},
                    "truncated": {**p_trunc, "correct": p_trunc["predicted_label"] == tl},
                    "randomized": {**p_rand, "correct": p_rand["predicted_label"] == tl},
                }
            )

        class_counts = {str(d): len(idx_map[d]) for d in range(10)}
        return {
            "source": "MNIST Held-Out Test Set (10,000 images)",
            "rank": rank,
            "digit_filter": digit,
            "page": page,
            "page_size": page_size,
            "total_items": total,
            "total_pages": total_pages,
            "class_counts": class_counts,
            "items": items,
        }

    def predict_custom_digit(
        self,
        image_base64: str,
        rank: int = 20,
        oversampling: int = 10,
        power_iterations: int = 2,
        seed: int = 42,
    ) -> Dict[str, Any]:
        """Preprocess a drawn or uploaded digit to MNIST format and predict with all 3 models."""
        self._ensure_model_loaded()
        assert self._model is not None

        raw = image_base64.strip()
        if "," in raw:
            raw = raw.split(",", 1)[1]
        img_bytes = base64.b64decode(raw)
        pil_img = Image.open(io.BytesIO(img_bytes)).convert("RGBA")

        # Composite transparent canvas onto solid black background
        bg = Image.new("RGBA", pil_img.size, (0, 0, 0, 255))
        composed = Image.alpha_composite(bg, pil_img).convert("L")
        arr = np.array(composed, dtype=np.float32)

        # Auto-invert bright-background uploaded photos (black digit on white paper)
        border = np.concatenate([arr[0, :], arr[-1, :], arr[:, 0], arr[:, -1]])
        if float(border.mean()) > 127.0:
            arr = 255.0 - arr

        # Normalize intensity lightly and locate ink bounding box
        if float(arr.max()) < 10.0:
            raise ValueError("Canvas appears empty. Please draw a digit or upload an image with a visible digit.")

        arr = np.clip((arr / arr.max()) * 255.0, 0.0, 255.0)
        mask = arr > 25.0
        ys, xs = np.where(mask)
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        crop = arr[y0:y1, x0:x1]

        # Resize preserving aspect ratio so longest side is 20px (official MNIST convention)
        ch, cw = crop.shape
        scale = 20.0 / max(ch, cw)
        nh = max(1, int(round(ch * scale)))
        nw = max(1, int(round(cw * scale)))
        crop_img = Image.fromarray(crop.astype(np.uint8), mode="L").resize(
            (nw, nh), resample=Image.BILINEAR
        )
        canvas = np.zeros((28, 28), dtype=np.float32)
        py = (28 - nh) // 2
        px = (28 - nw) // 2
        canvas[py : py + nh, px : px + nw] = np.array(crop_img, dtype=np.float32)

        # Center-of-mass shift so stroke aligns cleanly with MNIST training distribution
        mass = float(canvas.sum())
        if mass > 0:
            grid_y, grid_x = np.indices((28, 28))
            cy = float((grid_y * canvas).sum() / mass)
            cx = float((grid_x * canvas).sum() / mass)
            shift_y = int(round(14.0 - cy))
            shift_x = int(round(14.0 - cx))
            shifted = np.zeros_like(canvas)
            for y in range(28):
                sy = y - shift_y
                if 0 <= sy < 28:
                    for x in range(28):
                        sx = x - shift_x
                        if 0 <= sx < 28:
                            shifted[y, x] = canvas[sy, sx]
            canvas = shifted

        # Convert to normalized PyTorch tensor matching data_loader.py exactly
        tensor = torch.from_numpy(canvas / 255.0).unsqueeze(0)  # (1, 28, 28)
        norm_tensor = (tensor - config.MNIST_MEAN[0]) / config.MNIST_STD[0]
        x_in = norm_tensor.unsqueeze(0)  # (1, 1, 28, 28)

        pair = self._get_or_build_compressed_pair(
            rank=rank, oversampling=oversampling, power_iterations=power_iterations, seed=seed
        )
        preview_url = self._tensor_to_png_data_url(norm_tensor, size=140)

        return {
            "is_user_input": True,
            "note": "User-provided input preprocessed to centered 28×28 MNIST format. Not included in official test-set metrics.",
            "rank": rank,
            "preprocessed_image_url": preview_url,
            "baseline": self._predict_single(self._model, x_in),
            "truncated": self._predict_single(pair["truncated"].model, x_in),
            "randomized": self._predict_single(pair["randomized"].model, x_in),
        }

    def _evaluate_full_with_confusion(
        self, model: torch.nn.Module, max_misclassified: int = 12
    ) -> Dict[str, Any]:
        """Run exact evaluation on the 10,000 held-out MNIST test set with 10×10 confusion matrix."""
        import time as _time

        self._ensure_data_loaded()
        assert self._test_loader is not None and self._test_dataset is not None
        model.eval()
        criterion = torch.nn.CrossEntropyLoss()
        cm = np.zeros((10, 10), dtype=np.int64)
        misclassified = []
        correct = 0
        total = 0
        total_loss = 0.0
        dataset_offset = 0

        if self._device.type == "cuda":
            torch.cuda.synchronize()
        t0 = _time.perf_counter()

        with torch.no_grad():
            for images, labels in self._test_loader:
                images_d = images.to(self._device)
                labels_d = labels.to(self._device)
                logits = model(images_d)
                loss = criterion(logits, labels_d)
                bs = labels.size(0)
                total_loss += float(loss.item()) * bs

                probs = torch.softmax(logits, dim=1).cpu().numpy()
                preds = np.argmax(probs, axis=1)
                trues = labels.numpy()

                for i in range(bs):
                    t_lbl = int(trues[i])
                    p_lbl = int(preds[i])
                    cm[t_lbl, p_lbl] += 1
                    if t_lbl == p_lbl:
                        correct += 1
                    elif len(misclassified) < max_misclassified:
                        misclassified.append(
                            {
                                "index": dataset_offset + i,
                                "true_label": t_lbl,
                                "predicted_label": p_lbl,
                                "confidence_pct": round(float(probs[i, p_lbl]) * 100.0, 2),
                                "image_data_url": self._tensor_to_png_data_url(
                                    images[i], size=72
                                ),
                            }
                        )
                dataset_offset += bs
                total += bs

        if self._device.type == "cuda":
            torch.cuda.synchronize()
        infer_time = _time.perf_counter() - t0

        return {
            "accuracy_pct": round(100.0 * correct / total, 4),
            "test_loss": round(total_loss / total, 6),
            "correct_count": correct,
            "error_count": total - correct,
            "total_count": total,
            "inference_time_s": round(infer_time, 4),
            "confusion_matrix": cm.tolist(),
            "misclassified": misclassified,
        }

    def get_three_model_evaluation(
        self, rank: int = 20, oversampling: int = 10, power_iterations: int = 2, seed: int = 42
    ) -> Dict[str, Any]:
        """Evaluate Baseline, Truncated SVD, and Randomized SVD on the identical 10,000 test set."""
        key = (rank, oversampling, power_iterations, seed)
        if key in self._eval_cache:
            return self._eval_cache[key]

        self._ensure_model_loaded()
        assert self._model is not None
        pair = self._get_or_build_compressed_pair(
            rank=rank, oversampling=oversampling, power_iterations=power_iterations, seed=seed
        )
        orig_params = count_parameters(self._model)

        base_eval = self._evaluate_full_with_confusion(self._model)
        trunc_rec = pair["truncated"]
        rand_rec = pair["randomized"]
        trunc_eval = self._evaluate_full_with_confusion(trunc_rec.model)
        rand_eval = self._evaluate_full_with_confusion(rand_rec.model)

        payload = {
            "rank": rank,
            "oversampling": oversampling,
            "power_iterations": power_iterations,
            "seed": seed,
            "test_set_size": base_eval["total_count"],
            "device": str(self._device),
            "models": {
                "baseline": {
                    "name": "Baseline CNN",
                    "parameters": orig_params,
                    "compression_ratio": 1.0,
                    "parameter_reduction_pct": 0.0,
                    "frobenius_error": 0.0,
                    "decomposition_time_s": 0.0,
                    **base_eval,
                },
                "truncated": {
                    "name": f"Truncated SVD (k={rank})",
                    "parameters": trunc_rec.compressed_total_params,
                    "compression_ratio": round(
                        compute_compression_ratio(orig_params, trunc_rec.compressed_total_params),
                        4,
                    ),
                    "parameter_reduction_pct": round(
                        compute_parameter_reduction(orig_params, trunc_rec.compressed_total_params),
                        4,
                    ),
                    "frobenius_error": round(trunc_rec.total_frobenius_error, 6),
                    "decomposition_time_s": round(trunc_rec.total_decomposition_time, 6),
                    **trunc_eval,
                },
                "randomized": {
                    "name": f"Randomized SVD (k={rank})",
                    "parameters": rand_rec.compressed_total_params,
                    "compression_ratio": round(
                        compute_compression_ratio(orig_params, rand_rec.compressed_total_params),
                        4,
                    ),
                    "parameter_reduction_pct": round(
                        compute_parameter_reduction(orig_params, rand_rec.compressed_total_params),
                        4,
                    ),
                    "frobenius_error": round(rand_rec.total_frobenius_error, 6),
                    "decomposition_time_s": round(rand_rec.total_decomposition_time, 6),
                    **rand_eval,
                },
            },
        }
        if len(self._eval_cache) >= 6:
            self._eval_cache.clear()
        self._eval_cache[key] = payload
        return payload


service = SVDResearchService()
