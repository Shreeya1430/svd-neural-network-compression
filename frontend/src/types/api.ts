export interface HealthResponse {
  status: string;
  device: string;
  cuda_available: boolean;
  baseline_model_exists: boolean;
  results_csv_exists: boolean;
  baseline_csv_exists: boolean;
  model_loaded_in_memory: boolean;
}

export interface EligibleLayerInfo {
  name: 'conv2' | 'fc1';
  type: string;
  weight_shape: number[];
  matrix_shape: number[];
  max_rank: number;
  break_even_rank: number;
  original_weight_params: number;
}

export interface EnvironmentInfo {
  os: string;
  python_version: string;
  processor: string;
  cpu_count_logical: number;
  cuda_available: boolean;
  device_used: string;
  gpu_name: string | null;
  torch_version: string;
  torchvision_version: string;
  numpy_version: string;
  scipy_version: string;
  matplotlib_version: string;
  pandas_version: string;
  random_seed: number;
}

export interface ConfigResponse {
  project_title: string;
  subject: string;
  dataset: string;
  model_name: string;
  device: string;
  cuda_available: boolean;
  seed: number;
  default_selected_layers: string[];
  default_target_ranks: number[];
  default_oversampling: number;
  default_power_iterations: number;
  eligible_layers: EligibleLayerInfo[];
  environment: EnvironmentInfo | null;
}

export interface ArchitectureLayer {
  id: string;
  name: string;
  type: string;
  category: 'input' | 'conv' | 'activation' | 'pool' | 'reshape' | 'fc' | 'regularization' | 'output';
  input_shape: string;
  output_shape: string;
  weight_shape: string | null;
  matrix_shape: string | null;
  params: number;
  weight_params?: number;
  bias_params?: number;
  max_rank?: number;
  break_even_rank?: number;
  compressible: boolean;
  selected_for_compression: boolean;
  description: string;
}

export interface ArchitectureResponse {
  model_name: string;
  total_params: number;
  selected_layers: string[];
  selected_weight_params: number;
  selected_weight_share_pct: number;
  layers: ArchitectureLayer[];
}

export interface MnistSample {
  index: number;
  image_data_url: string;
  true_label: number;
  predicted_label: number;
  correct: boolean;
  confidence_pct: number;
}

export interface SamplesResponse {
  source: string;
  samples: MnistSample[];
}

export interface LayerSpectrum {
  matrix_shape: number[];
  singular_values: number[];
  cumulative_energy_pct: number[];
}

export interface SingularValuesResponse {
  layers: Record<string, LayerSpectrum>;
}

export interface LayerMatrixResponse {
  layer_name: string;
  tensor_shape: number[];
  matrix_shape: number[];
  total_weights: number;
  bias_params: number;
  frobenius_norm: number;
  min_value: number;
  max_value: number;
  mean_value: number;
  std_value: number;
  near_zero_pct: number;
  slice_shape: number[];
  slice_values: number[][];
  block_shape: number[];
  block_values: number[][];
  block_singular_values: number[];
  note: string;
}

export interface BaselineMetrics {
  Model: string;
  Epochs: number;
  'Learning Rate': number;
  'Batch Size': number;
  'Train Loss': number;
  'Train Accuracy (%)': number;
  'Test Loss': number;
  'Test Accuracy (%)': number;
  'Total Parameters': number;
  'Training Time (s)': number;
  'Inference Time (s)': number;
  Device: string;
}

export interface TrainingHistoryRow {
  Epoch: number;
  'Train Loss': number;
  'Train Accuracy (%)': number;
  'Test Loss': number;
  'Test Accuracy (%)': number;
}

export interface ComparisonRow {
  Method: string;
  'Target Rank': number;
  'Test Accuracy (%)': number;
  'Test Loss': number;
  'Accuracy Drop (%)': number;
  Parameters: number;
  'Compression Ratio': number;
  'Parameter Reduction (%)': number;
  'Reconstruction Error': number;
  'Relative Error': number;
  'Decomposition Time (s)': number;
  'Inference Time (s)': number;
  'Selected Layer Params (Original)': number;
  'Selected Layer Params (Compressed)': number;
  'Selected Layer Compression Ratio': number;
  'conv2 Reconstruction Error'?: number;
  'conv2 Decomposition Time (s)'?: number;
  'fc1 Reconstruction Error'?: number;
  'fc1 Decomposition Time (s)'?: number;
}

export interface ResultsResponse {
  available: boolean;
  baseline: BaselineMetrics | null;
  history: TrainingHistoryRow[];
  comparison: ComparisonRow[];
  environment: EnvironmentInfo | null;
  csv_path: string;
}

export interface PlotItem {
  filename: string;
  title: string;
  url: string;
  size_bytes: number;
}

export interface PlotsResponse {
  plots: PlotItem[];
}

export interface ExperimentRequest {
  method: 'truncated' | 'randomized';
  target_rank: number;
  selected_layers: ('conv2' | 'fc1')[];
  oversampling: number;
  power_iterations: number;
  seed: number;
  timing_repeats?: number;
}

export interface LayerResultDTO {
  layer_name: string;
  matrix_shape: number[];
  target_rank: number;
  original_params: number;
  compressed_params: number;
  compression_ratio: number;
  frobenius_error: number;
  relative_error: number;
  decomposition_time_s: number;
}

export interface ExperimentResponse {
  method: string;
  method_key: 'truncated' | 'randomized';
  target_rank: number;
  selected_layers: string[];
  oversampling: number | null;
  power_iterations: number | null;
  seed: number;
  original_total_params: number;
  compressed_total_params: number;
  selected_orig_params: number;
  selected_comp_params: number;
  compression_ratio: number;
  selected_compression_ratio: number;
  parameter_reduction_pct: number;
  frobenius_error: number;
  relative_error: number;
  baseline_accuracy_pct: number;
  test_accuracy_pct: number;
  accuracy_drop_pct: number;
  test_loss: number;
  decomposition_time_s: number;
  inference_time_s: number;
  device: string;
  layer_results: LayerResultDTO[];
}

export interface ModelPredDTO {
  predicted_label: number;
  confidence_pct: number;
  probabilities: number[];
  correct?: boolean;
}

export interface ExplorerItem {
  index: number;
  true_label: number;
  image_data_url: string;
  baseline: ModelPredDTO;
  truncated: ModelPredDTO;
  randomized: ModelPredDTO;
}

export interface ExplorerResponse {
  source: string;
  rank: number;
  digit_filter: number | null;
  page: number;
  page_size: number;
  total_items: number;
  total_pages: number;
  class_counts: Record<string, number>;
  items: ExplorerItem[];
}

export interface CustomDigitPredictionResponse {
  is_user_input: boolean;
  note: string;
  rank: number;
  preprocessed_image_url: string;
  baseline: ModelPredDTO;
  truncated: ModelPredDTO;
  randomized: ModelPredDTO;
}

export interface MisclassifiedItem {
  index: number;
  true_label: number;
  predicted_label: number;
  confidence_pct: number;
  image_data_url: string;
}

export interface SingleModelEvalDTO {
  name: string;
  parameters: number;
  compression_ratio: number;
  parameter_reduction_pct: number;
  frobenius_error: number;
  decomposition_time_s: number;
  accuracy_pct: number;
  test_loss: number;
  correct_count: number;
  error_count: number;
  total_count: number;
  inference_time_s: number;
  confusion_matrix: number[][];
  misclassified: MisclassifiedItem[];
}

export interface ThreeModelEvalResponse {
  rank: number;
  oversampling: number;
  power_iterations: number;
  seed: number;
  test_set_size: number;
  device: string;
  models: {
    baseline: SingleModelEvalDTO;
    truncated: SingleModelEvalDTO;
    randomized: SingleModelEvalDTO;
  };
}
