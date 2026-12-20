# Accuracy–Compression Trade-offs in Neural-Network Layers Using Truncated and Randomized SVD

**Subject:** 22MAT230 — Mathematics for Computing-4  
**Dataset:** MNIST Handwritten Digits (`60,000` train / `10,000` test)  
**Model:** Convolutional Neural Network (`MNISTCNN`, `421,642` parameters)  

---

## 1. Project Objective

This prototype studies how **Truncated SVD** and **Randomized SVD** compress trained neural-network layers and compares their trade-offs across:

- **Compression ratio** and **percentage parameter reduction**
- **Frobenius matrix reconstruction error** ($\|W - W_k\|_F$)
- **Decomposition wall-clock time** vs **model inference time**
- **MNIST test classification accuracy**

All results are generated directly from code execution with fixed random seeds and saved to `results/`.

---

## 2. Mathematical Background

### 2.1 Singular Value Decomposition (SVD)

Any real weight matrix $W \in \mathbb{R}^{m \times n}$ with $r = \min(m, n)$ admits the thin SVD:

$$W = U \Sigma V^\top$$

where:
- $U \in \mathbb{R}^{m \times r}$ has orthonormal columns (left singular vectors),
- $\Sigma = \operatorname{diag}(\sigma_1, \sigma_2, \dots, \sigma_r)$ with $\sigma_1 \ge \sigma_2 \ge \dots \ge \sigma_r \ge 0$,
- $V^\top \in \mathbb{R}^{r \times n}$ has orthonormal rows (right singular vectors).

### 2.2 Truncated SVD (`truncated_svd.py`)

Retaining only the first $k \le r$ singular values and singular vectors yields the best rank-$k$ approximation in the Frobenius norm (by the **Eckart–Young–Mirsky theorem**):

$$W_k = U_k \Sigma_k V_k^\top = A B, \qquad A = U_k \Sigma_k \in \mathbb{R}^{m \times k}, \quad B = V_k^\top \in \mathbb{R}^{k \times n}$$

The reconstruction error is:

$$E = \|W - W_k\|_F = \sqrt{\sum_{i=k+1}^{r} \sigma_i^2}$$

Parameter count changes from $mn$ to $k(m + n)$. True compression occurs whenever:

$$k < \frac{mn}{m + n}$$

### 2.3 Randomized SVD (`randomized_svd.py`)

Following Halko, Martinsson, and Tropp (2011), Randomized SVD approximates the column space of $W$ using a random sketch before computing a much smaller exact SVD:

1. Choose sketch dimension $\ell = \min(k + p, \min(m, n))$, where $p$ is the **oversampling parameter** (`RSVD_OVERSAMPLING = 10`).
2. Draw a random Gaussian test matrix $\Omega \in \mathbb{R}^{n \times \ell}$.
3. Project $W$ into the lower-dimensional subspace: $Y = W \Omega \in \mathbb{R}^{m \times \ell}$.
4. Compute reduced QR factorization $Y = Q R$ to obtain an orthonormal basis $Q \in \mathbb{R}^{m \times \ell}$.
5. Perform $q$ **power (subspace) iterations** (`RSVD_POWER_ITERATIONS = 2`) with QR re-orthonormalization for stability:
   $$Z, \_ = \operatorname{qr}(W^\top Q), \qquad Q, \_ = \operatorname{qr}(W Z)$$
6. Form the smaller matrix $B_{\text{small}} = Q^\top W \in \mathbb{R}^{\ell \times n}$ and compute its exact SVD:
   $$B_{\text{small}} = \hat{U} \Sigma V^\top$$
7. Lift left singular vectors back ($U = Q \hat{U}$), truncate to rank $k$, and build $A = U_k \Sigma_k$, $B = V_k^\top$, $W_k = AB$.

### 2.4 Difference Between Truncated and Randomized SVD

| Aspect | Truncated SVD | Randomized SVD |
|---|---|---|
| Approach | Deterministic exact SVD of full $m \times n$ matrix, then keep top $k$ terms | Probabilistic range finder via Gaussian sketch + QR + SVD of smaller $\ell \times n$ matrix |
| Frobenius Error | Globally optimal ($\min_{\operatorname{rank}(M) \le k} \|W - M\|_F$) | Near-optimal; approaches Truncated SVD as oversampling $p$ and power iterations $q$ increase |
| Reproducibility | Deterministic | Reproducible via fixed seed for $\Omega$ |
| Speed Trade-off | Higher cost when $k \ll \min(m, n)$ and matrix is large | Faster when $\ell = k + p \ll \min(m, n)$; overhead can equal or exceed exact SVD as $\ell$ approaches $\min(m, n)$ |

---

## 3. CNN Architecture & Layer Reshaping

The baseline CNN (`model.py`, class `MNISTCNN`) has **421,642** total parameters:

| Layer | Type | Weight Tensor Shape | 2D Matrix Shape | Params (incl. bias) | Compressed? |
|---|---|---|---|---:|---|
| `conv1` | `Conv2d(1 -> 32, 3x3, pad=1)` | `(32, 1, 3, 3)` | `(32, 9)` | 320 | No (min dim = 9) |
| `conv2` | `Conv2d(32 -> 64, 3x3, pad=1)` | `(64, 32, 3, 3)` | `(64, 288)` | 18,496 | **Yes** (break-even `k = 52.4`) |
| `fc1` | `Linear(3136 -> 128)` | `(128, 3136)` | `(128, 3136)` | 401,536 | **Yes** (break-even `k = 123.0`) |
| `fc2` | `Linear(128 -> 10)` | `(10, 128)` | `(10, 128)` | 1,290 | No (output layer) |

Each compressed layer satisfies all target ranks `k = 5, 10, 20, 30, 50`, and `conv2 + fc1` together represent **99.57%** (`419,840` weight parameters) of the network.

### Reshaping & Factorized Layer Execution (`compression.py`)

- **`Linear(in, out)`**: Weight is already 2D `(out, in)`. Replaced by `nn.Sequential(Linear(in, k, bias=False), Linear(k, out, bias=True))` storing $B$ and $A$.
- **`Conv2d(C_in, C_out, kH, kW)`**: Weight tensor `(C_out, C_in, kH, kW)` is flattened row-major to `(C_out, C_in * kH * kW)` (each row is one output filter). Inverse reshape maps $W_k$ back to `(C_out, C_in, kH, kW)`. The layer is replaced by the mathematically equivalent pair:
  1. Spatial `Conv2d(C_in, k, (kH, kW), padding=padding, bias=False)` with weight reshaped from $B$,
  2. Pointwise `Conv2d(k, C_out, kernel_size=1, bias=True)` with weight reshaped from $A$ and the original bias.

This guarantees the compressed PyTorch model genuinely stores fewer parameters while producing outputs mathematically identical to using $W_k = AB$. The code verifies both reshape round-trips and factorized-vs-reconstructed forward-pass equivalence (max diff $< 10^{-4}$).

---

## 4. Dataset

**MNIST** (`torchvision.datasets.MNIST`):
- `60,000` training and `10,000` test grayscale images of digits `0–9`, size `28 × 28`.
- Normalized with mean `0.1307` and standard deviation `0.3081`.
- Fixed seed `42` controls data shuffling, weight initialization, and random sketching.
- Sample grid saved to `results/plots/sample_mnist_digits.png`.

---

## 5. Project Structure

```text
SVD_Neural_Network_Compression/
├── main.py                  # Orchestrates the full experiment
├── config.py                # Paths, hyperparameters, ranks, RSVD settings
├── utils.py                 # Seed setup and hardware/software env logging
├── data_loader.py           # MNIST download, normalization, sample grid
├── model.py                 # Baseline MNISTCNN architecture
├── train.py                 # Training, evaluation, and checkpoint caching
├── truncated_svd.py         # Exact Truncated SVD implementation
├── randomized_svd.py        # Halko-Martinsson-Tropp Randomized SVD
├── compression.py           # Tensor reshaping & factorized layer replacement
├── evaluation.py            # Metrics table across methods and ranks
├── visualization.py         # Matplotlib comparison plots
├── models/
│   └── baseline_cnn.pth     # Cached trained baseline model
├── results/
│   ├── baseline_metrics.csv
│   ├── baseline_training_history.csv
│   ├── svd_comparison_results.csv
│   ├── environment_info.json
│   └── plots/
├── requirements.txt
└── README.md
```

---

## 6. Installation & Execution

### Windows (PowerShell / VS Code)

Creating a local virtual environment inside the project folder keeps package paths short (avoiding Windows' 260-character `MAX_PATH` error with PyTorch header files under Microsoft Store Python directories):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# CPU-only PyTorch (use official CUDA wheel URL if you have an NVIDIA GPU)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

### Run the Complete Experiment

```powershell
python main.py
```

- On the first run, `main.py` downloads MNIST, trains the baseline CNN (`EPOCHS = 4`), saves `models/baseline_cnn.pth`, evaluates both SVD methods, writes CSVs and `environment_info.json`, and generates all plots.
- Subsequent runs automatically load `models/baseline_cnn.pth` (set `FORCE_RETRAIN = True` in `config.py` to retrain).
- To adjust target ranks, epochs, selected layers, oversampling `p`, or power iterations `q`, edit `config.py`.

---

## 7. Interpreting the Results

Results from the actual executed run (`CPU`, Python `3.11.9`, PyTorch `2.16.0+cpu`, NumPy `2.4.4`, seed `42`):

- **Baseline CNN:** `99.10%` test accuracy, `421,642` parameters, training time `292.73 s`, inference time `5.56 s`.
- **Compression vs Accuracy:** Compressing `conv2` and `fc1` to rank `k = 20` reduces total parameters by **82.42%** (`5.69×` compression) with only a **0.04%–0.07%** accuracy drop (`99.03%` Truncated, `99.06%` Randomized). At extreme compression (`k = 5`, `21.21×`), accuracy drops sharply to ~`65%`.
- **Reconstruction Error vs Classification Accuracy:** Matrix reconstruction error $\|W - W_k\|_F$ can remain substantial (e.g., `10.15` at `k = 20`) even when classification accuracy barely changes, because classification depends on decision boundaries rather than reproducing small-energy singular components. Moreover, at `k = 30` and `k = 50`, Truncated SVD achieves strictly lower Frobenius error (as guaranteed by Eckart–Young–Mirsky), while small test-set accuracy differences (`±0.02%–0.04%`) can even slightly exceed baseline (`99.13%–99.18%`) due to low-rank regularization.
- **Decomposition Time (Measured):** Median decomposition times were summed across 5 repeats per layer. Randomized SVD was faster at `k = 5, 10, 20, 30` (e.g., `10.57 ms` vs `56.64 ms` at `k = 5`), **but slightly slower at `k = 50`** (`53.61 ms` vs `51.38 ms`) because the sketch width $\ell = k + p = 60$ approaches the matrix rank limits (`64` for `conv2` and `128` for `fc1`).
- **Inference Time:** Low-rank factorization on small MNIST layers showed modest inference-time variation (`5.23–6.72 s` vs `5.56 s` baseline), since replacing one layer with two sequential layers adds kernel-launch/dispatch overhead that can offset fewer FLOPs at small dimensions.

### Generated Plots (`results/plots/`)

1. `sample_mnist_digits.png` — Normalized MNIST sample images with labels
2. `baseline_training_curves.png` — Training/test loss and accuracy per epoch
3. `baseline_vs_compressed_accuracy.png` — Baseline vs compressed accuracy bars
4. `accuracy_vs_rank.png` — Test accuracy vs target rank
5. `compression_ratio_vs_rank.png` — Compression ratio vs target rank
6. `reconstruction_error_vs_rank.png` — Combined Frobenius error vs target rank
7. `reconstruction_error_by_layer.png` — Per-layer (`conv2`, `fc1`) Frobenius error
8. `decomposition_time_comparison.png` — Truncated vs Randomized SVD decomposition time
9. `accuracy_vs_compression_ratio.png` — Accuracy–compression Pareto trade-off

---

## 8. Two Connected Experiences: Homepage Story + Scientific Laboratory (`frontend/` + `backend/`)

Combines **React + TypeScript + React Router + Three.js (custom GLSL shaders) + Framer Motion + Recharts + FastAPI** connected directly to the real PyTorch/NumPy compression modules.

### Typography & Palette
- **Display:** `Syne` · **Editorial / Math Italic:** `Bodoni Moda` · **Technical Readouts:** `Azeret Mono`
- **Palette:** Obsidian charcoal `#0A0B0B`, warm museum bone `#EAE6DF`, terracotta `#C83E2B` (Truncated SVD), verdigris `#246A61` (Randomized SVD), burnished brass `#C09030` (singular values Σ).

### Startup Commands (two terminals from project root)

**Terminal 1 — FastAPI Backend (`http://127.0.0.1:8000`)**
```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

**Terminal 2 — React + Vite Frontend (`http://127.0.0.1:5173`)**
```powershell
cd frontend
npm.cmd install
npm.cmd run dev -- --host 127.0.0.1 --port 5173
```

### Experience 1 — Cinematic Scroll-Driven Homepage (`/`)
A single continuous fixed Three.js 3D neural network responds to pointer movement and controlled scroll across **7 blended storytelling scenes**:
1. Opening (3D network + integrated title)
2. The Problem (`conv2` + `fc1` hold 99.57% of parameters)
3. Inside a Layer (live real weight-matrix slice from `baseline_cnn.pth`)
4. The Mathematics (`W ≈ UₖΣₖVₖᵀ`)
5. Two Algorithms (Truncated vs. Randomized SVD)
6. Research Methodology (MNIST, CNN, ranks, separated timing)
7. Enter the Laboratory (network morphs to `A·B` low-rank bottlenecks + direct module links)

### Experience 2 — Dedicated Laboratory Modules (`/lab` & `/lab/*`)
Bookmarkable, full-viewport scientific workspaces sharing selected-layer state, with a persistent return-to-home link, bottom dock, and keyboard shortcuts (`1–7`, `← / →`):

| Route | Module | Purpose |
|---|---|---|
| `/lab` | Lab Hub | Spatial directory of all 7 instruments & live backend status |
| `/lab/network` | Network Explorer | Drag-to-orbit 3D CNN, layer selector, `FULL 421K` ↔ `A·B` toggle |
| `/lab/matrix` | Matrix Playground | Real trained weight matrix slice, crosshair readout, MNIST specimens |
| `/lab/svd` | SVD Studio | Interactive `W = UΣVᵀ` slab separator over generative vector field |
| `/lab/rank` | Rank Explorer | Live exact Jacobi SVD on real 12×12 layer sub-block & `σᵢ` toggles |
| `/lab/algorithms` | Algorithm Arena | Dual generative arenas + live side-by-side Python comparison button |
| `/lab/experiments` | Live Experiment Lab | FastAPI + PyTorch runner scoring all 10,000 MNIST test digits |
| `/lab/results` | Results Observatory | Full-screen charts, real spectra, CSV ledger & Matplotlib plates |
| `/lab/dataset` | Dataset Explorer | Browse & filter actual MNIST test images with 3-model predictions |
| `/lab/draw` | Digit Playground | Draw or upload a digit and compare all 3 real models live |
| `/lab/evaluation` | Model Evaluation | 10×10 confusion matrices, misclassified examples & full metrics |

### FastAPI Endpoints

- `GET /api/health` · `GET /api/config` · `GET /api/architecture`
- `GET /api/layer-matrix/{layer_name}` · `GET /api/samples?count=12` · `GET /api/singular-values`
- `GET /api/mnist/explorer?digit=all|0..9&page=1&rank=20`
- `POST /api/mnist/predict-custom` *(draw/upload preprocessing + 3-model prediction; user demo only)*
- `GET /api/mnist/evaluation?rank=20` *(10k test set, 10×10 confusion matrices & misclassified examples)*
- `GET /api/results` · `GET /api/plots` · `GET /api/plots/{filename}`
- `POST /api/experiments/run`

