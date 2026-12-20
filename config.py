"""Configuration settings for the SVD Neural Network Compression prototype.

Project: Accuracy-Compression Trade-offs in Neural-Network Layers Using
         Truncated and Randomized SVD
Subject: 22MAT230; Mathematics for Computing-4
"""

from pathlib import Path
import torch

# ==============================================================================
# Paths
# ==============================================================================
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"
PLOTS_DIR = RESULTS_DIR / "plots"

BASELINE_MODEL_PATH = MODELS_DIR / "baseline_cnn.pth"
BASELINE_METRICS_PATH = RESULTS_DIR / "baseline_metrics.csv"
BASELINE_HISTORY_PATH = RESULTS_DIR / "baseline_training_history.csv"
COMPARISON_RESULTS_PATH = RESULTS_DIR / "svd_comparison_results.csv"
ENV_INFO_PATH = RESULTS_DIR / "environment_info.json"

# ==============================================================================
# Hardware / Device Selection
# ==============================================================================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ==============================================================================
# Reproducibility
# ==============================================================================
SEED = 42

# ==============================================================================
# Dataset & Training Hyperparameters
# ==============================================================================
MNIST_MEAN = (0.1307,)
MNIST_STD = (0.3081,)

BATCH_SIZE = 128
TEST_BATCH_SIZE = 256
NUM_WORKERS = 0  # Keep 0 for reliable execution on Windows / VS Code / Jupyter

EPOCHS = 4
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 0.0
FORCE_RETRAIN = False  # Set True to retrain even if baseline_cnn.pth exists

# ==============================================================================
# SVD Compression Configuration
# ==============================================================================
# Layers selected for compression:
#   - conv2: weight tensor (64, 32, 3, 3) -> reshaped matrix (64, 288)
#            min(m, n) = 64; break-even rank = (64*288)/(64+288) = 52.36
#   - fc1:   weight matrix (128, 3136)
#            min(m, n) = 128; break-even rank = (128*3136)/(128+3136) = 122.98
# Keeping conv1 (small: 32 x 9) and fc2 (output layer: 10 x 128) uncompressed
# ensures every tested rank achieves genuine parameter reduction on both layers.
SELECTED_LAYERS = ["conv2", "fc1"]

# Target ranks to compare across both Truncated SVD and Randomized SVD
TARGET_RANKS = [5, 10, 20, 30, 50]

# Randomized SVD hyperparameters (Halko-Martinsson-Tropp, 2011)
RSVD_OVERSAMPLING = 10      # Extra random projections p so sketch width l = k + p
RSVD_POWER_ITERATIONS = 2   # Subspace iterations q to sharpen singular value decay
RSVD_SEED = 42              # Base seed for the Gaussian random test matrix Omega

# Number of repeat timings for more stable decomposition-time measurement
DECOMPOSITION_REPEATS = 5

# ==============================================================================
# Visualization Settings
# ==============================================================================
PLOT_DPI = 150
SAVE_SAMPLE_IMAGES = True
NUM_SAMPLE_IMAGES = 10
