/**
 * Exact in-browser SVD via cyclic Jacobi eigendecomposition of W^T W.
 * Used exclusively by the Mathematical Playground on small illustrative matrices
 * (clearly separated from the real PyTorch/MNIST experiment).
 */

export type Matrix = number[][];

export interface BrowserSVD {
  U: Matrix; // m x r
  S: number[]; // length r, descending
  V: Matrix; // n x r
  m: number;
  n: number;
  r: number;
  frobeniusNorm: number;
}

export interface PresetMatrix {
  id: string;
  name: string;
  description: string;
  matrix: Matrix;
}

function jacobiEigenSymmetric(A: Matrix, maxSweeps = 80): { values: number[]; vectors: Matrix } {
  const n = A.length;
  const M: Matrix = A.map((row) => [...row]);
  const V: Matrix = Array.from({ length: n }, (_, i) =>
    Array.from({ length: n }, (_, j) => (i === j ? 1 : 0))
  );

  for (let sweep = 0; sweep < maxSweeps; sweep++) {
    let maxOffDiag = 0;
    for (let p = 0; p < n - 1; p++) {
      for (let q = p + 1; q < n; q++) {
        const val = Math.abs(M[p][q]);
        if (val > maxOffDiag) maxOffDiag = val;
      }
    }
    if (maxOffDiag < 1e-12) break;

    for (let p = 0; p < n - 1; p++) {
      for (let q = p + 1; q < n; q++) {
        const apq = M[p][q];
        if (Math.abs(apq) < 1e-13) continue;

        const app = M[p][p];
        const aqq = M[q][q];
        const tau = (aqq - app) / (2 * apq);
        const t =
          tau >= 0
            ? 1 / (tau + Math.sqrt(1 + tau * tau))
            : -1 / (-tau + Math.sqrt(1 + tau * tau));
        const c = 1 / Math.sqrt(1 + t * t);
        const s = t * c;

        M[p][p] = app - t * apq;
        M[q][q] = aqq + t * apq;
        M[p][q] = 0;
        M[q][p] = 0;

        for (let i = 0; i < n; i++) {
          if (i !== p && i !== q) {
            const mip = M[i][p];
            const miq = M[i][q];
            M[i][p] = c * mip - s * miq;
            M[p][i] = M[i][p];
            M[i][q] = s * mip + c * miq;
            M[q][i] = M[i][q];
          }
        }

        for (let i = 0; i < n; i++) {
          const vip = V[i][p];
          const viq = V[i][q];
          V[i][p] = c * vip - s * viq;
          V[i][q] = s * vip + c * viq;
        }
      }
    }
  }

  const values = M.map((row, i) => row[i]);
  return { values, vectors: V };
}

export function frobeniusNorm(M: Matrix): number {
  let sum = 0;
  for (let i = 0; i < M.length; i++) {
    for (let j = 0; j < M[0].length; j++) {
      sum += M[i][j] * M[i][j];
    }
  }
  return Math.sqrt(sum);
}

export function computeBrowserSVD(W: Matrix): BrowserSVD {
  const m = W.length;
  const n = W[0].length;
  const r = Math.min(m, n);

  // Form symmetric Gram matrix G = W^T W (n x n)
  const G: Matrix = Array.from({ length: n }, () => Array(n).fill(0));
  for (let i = 0; i < n; i++) {
    for (let j = i; j < n; j++) {
      let sum = 0;
      for (let row = 0; row < m; row++) {
        sum += W[row][i] * W[row][j];
      }
      G[i][j] = sum;
      G[j][i] = sum;
    }
  }

  const { values, vectors } = jacobiEigenSymmetric(G);

  // Sort eigenpairs in descending order
  const order = Array.from({ length: n }, (_, idx) => idx).sort(
    (a, b) => values[b] - values[a]
  );

  const S: number[] = [];
  const V: Matrix = Array.from({ length: n }, () => Array(r).fill(0));
  const U: Matrix = Array.from({ length: m }, () => Array(r).fill(0));

  for (let k = 0; k < r; k++) {
    const idx = order[k];
    const eig = Math.max(0, values[idx]);
    const sigma = Math.sqrt(eig);
    S.push(sigma);

    for (let i = 0; i < n; i++) {
      V[i][k] = vectors[i][idx];
    }

    if (sigma > 1e-10) {
      for (let row = 0; row < m; row++) {
        let sum = 0;
        for (let col = 0; col < n; col++) {
          sum += W[row][col] * V[col][k];
        }
        U[row][k] = sum / sigma;
      }
    }
  }

  return { U, S, V, m, n, r, frobeniusNorm: frobeniusNorm(W) };
}

export function reconstructFromActiveModes(
  svd: BrowserSVD,
  activeIndices: boolean[]
): Matrix {
  const { U, S, V, m, n, r } = svd;
  const out: Matrix = Array.from({ length: m }, () => Array(n).fill(0));
  for (let k = 0; k < r; k++) {
    if (!activeIndices[k]) continue;
    const sigma = S[k];
    for (let i = 0; i < m; i++) {
      const uik = U[i][k] * sigma;
      for (let j = 0; j < n; j++) {
        out[i][j] += uik * V[j][k];
      }
    }
  }
  return out;
}

export function subtractMatrices(A: Matrix, B: Matrix): Matrix {
  return A.map((row, i) => row.map((v, j) => v - B[i][j]));
}

export const PRESET_MATRICES: PresetMatrix[] = [
  {
    id: 'low-rank-wave',
    name: 'Structured Digit Patch',
    description: 'Smooth 8×8 synthetic stroke pattern mimicking a correlated neural filter matrix.',
    matrix: [
      [0.05, 0.12, 0.38, 0.78, 0.82, 0.34, 0.10, 0.04],
      [0.08, 0.24, 0.72, 0.96, 0.94, 0.68, 0.20, 0.06],
      [0.10, 0.42, 0.88, 0.58, 0.52, 0.85, 0.36, 0.09],
      [0.06, 0.18, 0.44, 0.22, 0.40, 0.84, 0.46, 0.10],
      [0.04, 0.09, 0.16, 0.30, 0.68, 0.78, 0.34, 0.08],
      [0.06, 0.14, 0.44, 0.76, 0.84, 0.56, 0.18, 0.05],
      [0.12, 0.36, 0.84, 0.92, 0.88, 0.62, 0.24, 0.07],
      [0.08, 0.22, 0.52, 0.62, 0.60, 0.44, 0.16, 0.04],
    ],
  },
  {
    id: 'rank-2-dominant',
    name: 'Strongly Low-Rank (≈ Rank 2)',
    description: 'Two dominant outer-product patterns plus subtle noise — dramatic compression at k = 2.',
    matrix: [
      [0.92, 0.81, 0.64, 0.41, 0.12, -0.18, -0.45, -0.62],
      [0.84, 0.78, 0.66, 0.45, 0.18, -0.11, -0.38, -0.55],
      [0.62, 0.64, 0.58, 0.46, 0.29, 0.11, -0.12, -0.26],
      [0.34, 0.41, 0.46, 0.44, 0.38, 0.30, 0.18, 0.08],
      [0.08, 0.19, 0.31, 0.38, 0.45, 0.48, 0.44, 0.38],
      [-0.22, -0.06, 0.12, 0.29, 0.44, 0.56, 0.61, 0.64],
      [-0.48, -0.28, -0.06, 0.18, 0.40, 0.60, 0.76, 0.84],
      [-0.64, -0.44, -0.18, 0.08, 0.36, 0.62, 0.82, 0.94],
    ],
  },
  {
    id: 'gradual-decay',
    name: 'Weight-Like Mixed Spectrum',
    description: 'Trained-layer-like matrix with broader singular value tail — shows gradual error decay.',
    matrix: [
      [0.74, -0.28, 0.51, 0.12, -0.63, 0.35, 0.08, -0.42],
      [-0.31, 0.82, 0.19, -0.47, 0.24, -0.55, 0.61, 0.14],
      [0.48, 0.22, -0.76, 0.39, 0.15, 0.64, -0.29, 0.33],
      [0.16, -0.54, 0.34, 0.85, -0.22, -0.18, 0.44, -0.61],
      [-0.62, 0.19, 0.08, -0.28, 0.79, 0.31, -0.48, 0.27],
      [0.29, -0.44, 0.61, -0.14, 0.37, -0.72, 0.18, 0.52],
      [0.05, 0.66, -0.24, 0.49, -0.41, 0.11, 0.83, -0.35],
      [-0.39, 0.11, 0.28, -0.58, 0.19, 0.46, -0.27, 0.77],
    ],
  },
];
