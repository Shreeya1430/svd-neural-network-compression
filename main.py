"""Main entry point for the SVD Neural Network Compression prototype.

Run the complete experiment from the project root with:
    python main.py
"""

import pandas as pd

import config
from data_loader import get_mnist_dataloaders, save_sample_images
from evaluation import run_compression_experiments
from model import get_layer_summary
from train import load_or_train_baseline
from utils import (
    collect_environment_info,
    ensure_directories,
    save_environment_info,
    set_seed,
)
from visualization import generate_all_plots


def main() -> None:
    print("=" * 72)
    print("Accuracy-Compression Trade-offs in Neural-Network Layers")
    print("Using Truncated SVD and Randomized SVD  (22MAT230)")
    print("=" * 72)

    # 1. Setup folders, seed, and hardware/software environment log
    ensure_directories()
    set_seed(config.SEED)
    env_info = collect_environment_info(config.DEVICE)
    save_environment_info(env_info, config.ENV_INFO_PATH)

    print(f"\nEnvironment: Python {env_info['python_version']} | "
          f"PyTorch {env_info['torch_version']} | "
          f"Device: {env_info['device_used']} "
          f"(CUDA available: {env_info['cuda_available']})")
    print(f"Random seed: {config.SEED}")

    # 2. Part A: Load & prepare MNIST dataset
    print("\nLoading MNIST dataset...")
    train_loader, test_loader, train_dataset, test_dataset = get_mnist_dataloaders()
    print(f"  Train samples: {len(train_dataset):,} | Test samples: {len(test_dataset):,}")

    if config.SAVE_SAMPLE_IMAGES:
        sample_plot = save_sample_images(train_dataset)
        print(f"  Saved sample MNIST digits grid: {sample_plot}")

    # 3. Part B: Build and train (or load cached) baseline CNN
    baseline_model, baseline_metrics = load_or_train_baseline(
        train_loader=train_loader,
        test_loader=test_loader,
        device=config.DEVICE,
        force_retrain=config.FORCE_RETRAIN,
    )
    print("\n" + get_layer_summary(baseline_model))

    # Save baseline metrics separately
    baseline_df = pd.DataFrame([baseline_metrics])
    baseline_df.to_csv(config.BASELINE_METRICS_PATH, index=False)
    print(f"\nBaseline Test Accuracy: {baseline_metrics['Test Accuracy (%)']:.2f}%")
    print(f"Baseline Parameters:    {baseline_metrics['Total Parameters']:,}")
    if "Training Time (s)" in baseline_metrics:
        print(f"Baseline Training Time: {baseline_metrics['Training Time (s)']:.2f} s")
    print(f"Baseline Inference Time:{baseline_metrics['Inference Time (s)']:.2f} s")
    print(f"Saved baseline metrics: {config.BASELINE_METRICS_PATH}")

    # 4. Parts C-F: Compress with Truncated SVD & Randomized SVD and evaluate
    results_df = run_compression_experiments(
        baseline_model=baseline_model,
        baseline_metrics=baseline_metrics,
        test_loader=test_loader,
        target_ranks=config.TARGET_RANKS,
        selected_layers=config.SELECTED_LAYERS,
        oversampling=config.RSVD_OVERSAMPLING,
        power_iterations=config.RSVD_POWER_ITERATIONS,
        seed=config.RSVD_SEED,
        device=config.DEVICE,
    )

    # Save full comparison results table
    results_df.to_csv(config.COMPARISON_RESULTS_PATH, index=False)
    print(f"\nSaved comparison results: {config.COMPARISON_RESULTS_PATH}")

    # 5. Part G: Generate all Matplotlib visualizations
    print("\nGenerating comparison plots...")
    plot_paths = generate_all_plots(
        results_df=results_df,
        baseline_metrics=baseline_metrics,
        output_dir=config.PLOTS_DIR,
        selected_layers=config.SELECTED_LAYERS,
        history_path=config.BASELINE_HISTORY_PATH,
    )
    for p in plot_paths:
        print(f"  Saved: {p}")

    # 6. Print concise experimental summary
    print("\n" + "=" * 72)
    print("EXPERIMENTAL SUMMARY (Core Metrics)")
    print("=" * 72)
    summary_cols = [
        "Method",
        "Target Rank",
        "Test Accuracy (%)",
        "Parameters",
        "Compression Ratio",
        "Parameter Reduction (%)",
        "Reconstruction Error",
        "Decomposition Time (s)",
    ]
    print(results_df[summary_cols].to_string(index=False))

    # Factual comparison of measured decomposition times across matching ranks
    trunc = results_df[results_df["Method"] == "Truncated SVD"].sort_values("Target Rank")
    rand = results_df[results_df["Method"] == "Randomized SVD"].sort_values("Target Rank")
    trunc_total_t = float(trunc["Decomposition Time (s)"].sum())
    rand_total_t = float(rand["Decomposition Time (s)"].sum())
    print("\nKey Measured Observations:")
    print(
        f"  - Baseline CNN accuracy: {baseline_metrics['Test Accuracy (%)']:.2f}% "
        f"({baseline_metrics['Total Parameters']:,} params)."
    )
    best_row = results_df.sort_values("Test Accuracy (%)", ascending=False).iloc[0]
    print(
        f"  - Highest compressed accuracy: {best_row['Test Accuracy (%)']:.2f}% "
        f"({best_row['Method']}, k={int(best_row['Target Rank'])}, "
        f"CR={best_row['Compression Ratio']:.2f}x, "
        f"Reduction={best_row['Parameter Reduction (%)']:.2f}%)."
    )
    print(
        f"  - Summed median decomposition times across ranks: "
        f"Truncated={trunc_total_t*1000:.2f} ms vs Randomized={rand_total_t*1000:.2f} ms."
    )
    if rand_total_t < trunc_total_t:
        print("    (Measured Randomized SVD was faster in total for these layer sizes.)")
    else:
        print(
            "    (Measured Truncated SVD was faster in total for these relatively small matrices; "
            "Randomized SVD overhead dominates below large matrix dimensions.)"
        )
    print("=" * 72)
    print("Experiment complete!")


if __name__ == "__main__":
    main()
