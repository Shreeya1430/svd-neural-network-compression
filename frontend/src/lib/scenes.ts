export type SceneId =
  | 'dataset'
  | 'preparation'
  | 'network'
  | 'matrix'
  | 'decomposition'
  | 'compression'
  | 'algorithms'
  | 'experiments'
  | 'evaluation'
  | 'results'
  | 'draw';

export interface LabModuleMeta {
  num: string;
  id: SceneId;
  path: string;
  label: string;
  title: string;
  shortLabel: string;
  tagline: string;
  theme: 'dark' | 'light';
  scale: string;
  accent: string;
}

/** All 11 interactive laboratory modules — starts with 01 CNN & Network, then follows the design/research order */
export const LAB_MODULES: LabModuleMeta[] = [
  {
    num: '01',
    id: 'network',
    path: '/lab/network',
    label: 'CNN & NETWORK',
    title: 'CNN & Network',
    shortLabel: 'Network',
    tagline: 'Hybrid 3D Neural-Earth CNN, layer specs & real epoch training curves.',
    theme: 'dark',
    scale: 'Model',
    accent: '#10B981',
  },
  {
    num: '02',
    id: 'dataset',
    path: '/lab/dataset',
    label: 'DATASET EXPLORER',
    title: 'Dataset Explorer',
    shortLabel: 'Dataset',
    tagline: 'Browse & filter real MNIST test images with 3-model predictions.',
    theme: 'light',
    scale: 'MNIST',
    accent: '#059669',
  },
  {
    num: '03',
    id: 'preparation',
    path: '/lab/preparation',
    label: 'DATA PREPARATION',
    title: 'Data Preparation',
    shortLabel: 'Prep',
    tagline: 'Normalization, tensor shapes, train/test isolation & class balance.',
    theme: 'light',
    scale: 'Tensors',
    accent: '#059669',
  },
  {
    num: '04',
    id: 'matrix',
    path: '/lab/matrix',
    label: 'WEIGHT MATRICES',
    title: 'Weight Matrices',
    shortLabel: 'Matrix',
    tagline: 'Real trained weight matrix slices, Frobenius norms & sparsity.',
    theme: 'light',
    scale: 'W ∈ ℝ',
    accent: '#059669',
  },
  {
    num: '05',
    id: 'decomposition',
    path: '/lab/svd',
    label: 'SVD DECOMPOSITION',
    title: 'SVD Decomposition',
    shortLabel: 'SVD',
    tagline: 'Interactive W = UΣVᵀ separation over a live singular-vector field.',
    theme: 'dark',
    scale: 'UΣVᵀ',
    accent: '#10B981',
  },
  {
    num: '06',
    id: 'compression',
    path: '/lab/rank',
    label: 'LOW-RANK COMPRESSION',
    title: 'Low-Rank Compression',
    shortLabel: 'Rank k',
    tagline: 'Exact Jacobi SVD on real layer weights — slide k & toggle σᵢ modes.',
    theme: 'dark',
    scale: 'Rank k',
    accent: '#10B981',
  },
  {
    num: '07',
    id: 'algorithms',
    path: '/lab/algorithms',
    label: 'ALGORITHM ARENA',
    title: 'Algorithm Arena',
    shortLabel: 'Algos',
    tagline: 'Truncated SVD vs Randomized SVD + live side-by-side Python run.',
    theme: 'dark',
    scale: 'Compare',
    accent: '#E4E4E7',
  },
  {
    num: '08',
    id: 'experiments',
    path: '/lab/experiments',
    label: 'LIVE EXPERIMENTS',
    title: 'Live Experiments',
    shortLabel: 'Lab',
    tagline: 'Run real PyTorch compressions & score all 10,000 MNIST test digits.',
    theme: 'light',
    scale: 'PyTorch',
    accent: '#059669',
  },
  {
    num: '09',
    id: 'evaluation',
    path: '/lab/evaluation',
    label: 'MODEL EVALUATION',
    title: 'Model Evaluation',
    shortLabel: 'Eval',
    tagline: '10×10 confusion matrices, misclassified examples & full comparison.',
    theme: 'light',
    scale: '10k Test',
    accent: '#059669',
  },
  {
    num: '10',
    id: 'results',
    path: '/lab/results',
    label: 'RESULTS & CONCLUSIONS',
    title: 'Results & Conclusions',
    shortLabel: 'Results',
    tagline: 'Full-screen charts, real spectra, CSV ledger & Matplotlib plates.',
    theme: 'dark',
    scale: 'Summary',
    accent: '#10B981',
  },
  {
    num: '11',
    id: 'draw',
    path: '/lab/draw',
    label: 'DIGIT PLAYGROUND',
    title: 'Digit Playground',
    shortLabel: 'Draw',
    tagline: 'Draw or upload a digit and compare all 3 models live (demo only).',
    theme: 'dark',
    scale: 'Demo',
    accent: '#10B981',
  },
];
