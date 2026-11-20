export type AttackClass =
  | 'BENIGN'
  | 'Bot'
  | 'DDoS'
  | 'DoS GoldenEye'
  | 'DoS Hulk'
  | 'DoS Slowhttptest'
  | 'DoS slowloris'
  | 'FTP-Patator'
  | 'Heartbleed'
  | 'Infiltration'
  | 'PortScan'
  | 'SSH-Patator'
  | 'Web Attack';

export type SeverityLevel = 'critical' | 'high' | 'medium' | 'low' | 'info';

export type ExplainerType = 'shap' | 'lime';

export type ModelName =
  | 'rf_multi'
  | 'rf_ova'
  | 'xgb_multi'
  | 'xgb_ova'
  | 'dnn_multi'
  | 'dnn_ova'
  | 'svm_ovr';

export interface HealthResponse {
  status: string;
  version: string;
  models_loaded: string[];
  uptime_seconds: number;
  memory_mb: number;
  device: string;
  pid?: number;
  process_name?: string;
}

export interface FeatureAttribution {
  feature_name: string;
  attribution_value: number;
  feature_value?: number;
  z_score?: number;
  unit?: string;
  share_pct?: number;
  direction: 'supports' | 'opposes' | 'increases_risk' | 'decreases_risk';
}

export interface PredictResponse {
  attack_class: AttackClass;
  predicted_label: number;
  confidence: number;
  probabilities?: Record<string, number>;
  model_name: string;
  inference_time_ms: number;
  novelty?: number;
  out_of_distribution?: boolean;
}

export interface ExplainResponse {
  attack_class: AttackClass;
  explained_class?: string;
  confidence: number;
  explainer_type: ExplainerType;
  model_name: string;
  top_attributions: FeatureAttribution[];
  all_attributions?: Record<string, number>;
  baseline_value: number;
  model_output?: number;
  runtime_ms: number;
  novelty?: number;
  out_of_distribution?: boolean;
}

export interface ReportResponse {
  summary: string;
  evidence: string[];
  suggested_action: string;
  confidence_note: string;
  provider: string;
  validated: boolean;
  latency_ms: number;
}

export interface AlertItem {
  alert_id: string;
  timestamp: string;
  attack_class: AttackClass;
  predicted_label: number;
  confidence: number;
  severity: SeverityLevel;
  model_name: string;
  top_features: string[];
  status: 'new' | 'acknowledged' | 'resolved';
  category?: string;
  flow_features?: number[];
  novelty?: number;
  out_of_distribution?: boolean;
  ground_truth?: string;
  marker?: 'correct' | 'false_positive' | 'missed' | 'wrong_class' | 'unusual' | 'disagreement' | 'evasion' | string;
  title?: string;
  what_to_notice?: string;
  base_margin?: number;
  output_margin?: number;
  additivity_error?: number;
  all_attributions?: Record<string, number>;
  raw_features?: Record<string, number>;
  z_scores?: Record<string, number>;
}

export interface AlertsListResponse {
  alerts: AlertItem[];
  total_count: number;
  filtered_count: number;
}

export interface ReplayStatusResponse {
  is_running: boolean;
  flows_streamed: number;
  attacks_detected: number;
  rate_flows_per_sec: number;
  current_model: string;
  uptime_seconds: number;
  current_index: number;
}

export interface ReplayStartRequest {
  dataset_path?: string;
  rate_flows_per_sec?: number;
  model_name?: string;
  auto_explain?: boolean;
  max_flows?: number;
}
