import type {
  ArchitectureResponse,
  ConfigResponse,
  CustomDigitPredictionResponse,
  ExperimentRequest,
  ExperimentResponse,
  ExplorerResponse,
  HealthResponse,
  LayerMatrixResponse,
  PlotsResponse,
  ResultsResponse,
  SamplesResponse,
  SingularValuesResponse,
  ThreeModelEvalResponse,
} from '../types/api';

const API_BASE = (import.meta.env.VITE_API_URL as string | undefined) ?? '';

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${API_BASE}${path}`, {
    headers: { 'Content-Type': 'application/json', ...(init?.headers ?? {}) },
    ...init,
  });
  if (!response.ok) {
    let message = `Request failed (${response.status})`;
    try {
      const data = await response.json();
      if (data?.detail) message = String(data.detail);
    } catch {
      // Keep generic HTTP error text
    }
    throw new Error(message);
  }
  return response.json() as Promise<T>;
}

export const api = {
  health: () => requestJson<HealthResponse>('/api/health'),
  config: () => requestJson<ConfigResponse>('/api/config'),
  architecture: () => requestJson<ArchitectureResponse>('/api/architecture'),
  samples: (count = 12) => requestJson<SamplesResponse>(`/api/samples?count=${count}`),
  singularValues: () => requestJson<SingularValuesResponse>('/api/singular-values'),
  layerMatrix: (layerName: string, rows = 14, cols = 22) =>
    requestJson<LayerMatrixResponse>(
      `/api/layer-matrix/${encodeURIComponent(layerName)}?rows=${rows}&cols=${cols}`
    ),
  results: () => requestJson<ResultsResponse>('/api/results'),
  dataPreparation: () => requestJson<any>('/api/data-preparation'),
  plots: () => requestJson<PlotsResponse>('/api/plots'),
  runExperiment: (payload: ExperimentRequest) =>
    requestJson<ExperimentResponse>('/api/experiments/run', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  mnistExplorer: (params: { digit?: string; page?: number; pageSize?: number; rank?: number }) => {
    const q = new URLSearchParams();
    q.set('digit', params.digit ?? 'all');
    q.set('page', String(params.page ?? 1));
    q.set('page_size', String(params.pageSize ?? 20));
    q.set('rank', String(params.rank ?? 20));
    return requestJson<ExplorerResponse>(`/api/mnist/explorer?${q.toString()}`);
  },
  predictCustomDigit: (payload: {
    image_base64: string;
    rank: number;
    oversampling?: number;
    power_iterations?: number;
    seed?: number;
  }) =>
    requestJson<CustomDigitPredictionResponse>('/api/mnist/predict-custom', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  mnistEvaluation: (params: { rank?: number; oversampling?: number; power_iterations?: number; seed?: number }) => {
    const q = new URLSearchParams();
    q.set('rank', String(params.rank ?? 20));
    q.set('oversampling', String(params.oversampling ?? 10));
    q.set('power_iterations', String(params.power_iterations ?? 2));
    q.set('seed', String(params.seed ?? 42));
    return requestJson<ThreeModelEvalResponse>(`/api/mnist/evaluation?${q.toString()}`);
  },
  plotUrl: (url: string) => `${API_BASE}${url}`,
};
