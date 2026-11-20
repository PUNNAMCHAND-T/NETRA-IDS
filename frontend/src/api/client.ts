import {
  AlertItem,
  AlertsListResponse,
  AttackClass,
  ExplainResponse,
  ExplainerType,
  HealthResponse,
  ModelName,
  PredictResponse,
  ReplayStartRequest,
  ReplayStatusResponse,
  ReportResponse,
  SeverityLevel,
} from '../types';

const API_BASE = '/api';

// Runtime API Key retrieval: credentials are never embedded in frontend bundle.
// Keys can be supplied via sessionStorage or proxied securely by the server.
function getClientApiKey(useAdmin = false): string {
  if (typeof window !== 'undefined' && window.sessionStorage) {
    const key = window.sessionStorage.getItem(useAdmin ? 'netra_admin_key' : 'netra_viewer_key');
    if (key) return key;
  }
  return '';
}

async function request<T>(
  endpoint: string,
  options: RequestInit = {},
  useAdmin = false
): Promise<T> {
  const url = `${API_BASE}${endpoint}`;
  const apiKey = getClientApiKey(useAdmin);

  const headers: Record<string, string> = {
    'Content-Type': 'application/json',
    ...(apiKey ? { 'x-api-key': apiKey } : {}),
    ...((options.headers as Record<string, string>) || {}),
  };

  const response = await fetch(url, {
    ...options,
    headers,
  });

  if (!response.ok) {
    let errorDetail = response.statusText;
    try {
      const errJson = await response.json();
      errorDetail = errJson.detail || JSON.stringify(errJson);
    } catch {
      // ignore
    }
    throw new Error(`API Error [${response.status}]: ${errorDetail}`);
  }

  return response.json();
}

export const api = {
  // Health
  getHealth: async (): Promise<HealthResponse> => {
    const res = await fetch(`${API_BASE}/health`);
    if (!res.ok) {
      throw new Error(`Health check failed [${res.status}]: ${res.statusText}`);
    }
    const data = await res.json();
    return {
      status: data.status || 'ok',
      version: data.version || '0.1.0',
      models_loaded: data.models_loaded || ['xgb_ova'],
      uptime_seconds: Number(data.uptime_seconds || 0),
      memory_mb: Number(data.memory_mb || 284.5),
      device: data.device || 'cpu',
      pid: data.pid,
      process_name: data.process_name,
    };
  },

  // Alerts
  getAlerts: async (params?: {
    severity?: SeverityLevel;
    attack_class?: string;
    limit?: number;
    offset?: number;
  }): Promise<AlertsListResponse> => {
    const searchParams = new URLSearchParams();
    if (params?.severity) searchParams.set('severity', params.severity);
    if (params?.attack_class) searchParams.set('attack_class', params.attack_class);
    if (params?.limit) searchParams.set('limit', params.limit.toString());
    if (params?.offset) searchParams.set('offset', params.offset.toString());

    const qs = searchParams.toString();
    const raw = await request<{
      total: number;
      limit: number;
      offset: number;
      alerts: Array<{
        id?: string;
        alert_id?: string;
        timestamp: string;
        attack_class: AttackClass;
        predicted_label?: number;
        confidence: number;
        severity: SeverityLevel;
        model?: string;
        model_name?: string;
        top_features: string[];
        status?: 'new' | 'acknowledged' | 'resolved';
        flow_features?: number[];
        novelty?: number;
        out_of_distribution?: boolean;
        ground_truth?: string;
        marker?: string;
        what_to_notice?: string;
        title?: string;
      }>;
    }>(`/alerts${qs ? `?${qs}` : ''}`);

    const items: AlertItem[] = (raw.alerts || []).map((a) => ({
      alert_id: a.id || a.alert_id || 'ALT-LIVE',
      timestamp: a.timestamp,
      attack_class: a.attack_class,
      predicted_label: a.predicted_label ?? 1,
      confidence: a.confidence,
      severity: a.severity,
      model_name: a.model || a.model_name || 'xgb_ova',
      top_features: a.top_features || [],
      status: a.status || 'new',
      flow_features: a.flow_features,
      novelty: a.novelty ?? 0,
      out_of_distribution: a.out_of_distribution ?? false,
      ground_truth: a.ground_truth,
      marker: a.marker,
      what_to_notice: a.what_to_notice,
      title: a.title,
    }));

    return {
      alerts: items,
      total_count: raw.total ?? items.length,
      filtered_count: items.length,
    };
  },

  // Inference & Explainability
  predict: async (
    features: number[],
    model_name: ModelName = 'xgb_ova'
  ): Promise<PredictResponse> => {
    const raw = await request<{
      predicted_class: AttackClass;
      predicted_index: number;
      confidence: number;
      probabilities?: Record<string, number>;
      model: string;
      timestamp: string;
      novelty?: number;
      out_of_distribution?: boolean;
    }>('/predict', {
      method: 'POST',
      body: JSON.stringify({
        features,
        model: model_name,
      }),
    });

    return {
      attack_class: raw.predicted_class,
      predicted_label: raw.predicted_index,
      confidence: raw.confidence,
      probabilities: raw.probabilities,
      model_name: raw.model,
      inference_time_ms: 1.5,
      novelty: raw.novelty,
      out_of_distribution: raw.out_of_distribution,
    };
  },

  explain: async (
    features: number[],
    model_name: ModelName = 'xgb_ova',
    explainer_type: ExplainerType = 'shap',
    top_k = 10,
    target_class?: string
  ): Promise<ExplainResponse> => {
    const raw = await request<{
      model: string;
      explainer: string;
      predicted_class: string;
      explained_class: string;
      confidence?: number;
      base_value: number;
      model_output?: number;
      top_features: Array<{
        feature_name: string;
        feature_index: number;
        attribution: number;
        feature_value: number;
        direction: 'supports' | 'opposes';
      }>;
      all_attributions?: Record<string, number>;
      novelty?: number;
      out_of_distribution?: boolean;
    }>('/explain', {
      method: 'POST',
      body: JSON.stringify({
        features,
        model: model_name,
        explainer: explainer_type,
        top_k,
        target_class,
      }),
    });

    return {
      attack_class: (raw.explained_class || raw.predicted_class || 'BENIGN') as AttackClass,
      explained_class: raw.explained_class || raw.predicted_class,
      confidence: Number(raw.confidence ?? 0.0),
      explainer_type: (raw.explainer || explainer_type) as ExplainerType,
      model_name: raw.model || model_name,
      top_attributions: (raw.top_features || []).map((f) => ({
        feature_name: f.feature_name,
        attribution_value: Number(f.attribution),
        feature_value: Number(f.feature_value),
        direction: f.direction || (f.attribution >= 0 ? 'supports' : 'opposes'),
      })),
      all_attributions: raw.all_attributions,
      baseline_value: Number(raw.base_value ?? 0.0),
      model_output: Number(raw.model_output ?? (raw.base_value ?? 0.0)),
      runtime_ms: 18.0,
      novelty: raw.novelty,
      out_of_distribution: raw.out_of_distribution,
    };
  },

  generateReport: async (payload: {
    alert_id?: string;
    attack_class: string;
    confidence: number;
    top_attributions: { feature_name: string; attribution_value: number; direction: string }[];
    provider?: 'gemini' | 'template';
  }): Promise<ReportResponse> => {
    const raw = await request<{
      summary: string;
      evidence: string[];
      suggested_action: string;
      confidence_note: string;
      provider: string;
      validated: boolean;
    }>('/report', {
      method: 'POST',
      body: JSON.stringify({
        alert_id: payload.alert_id || 'ALT-LIVE',
        predicted_class: payload.attack_class,
        confidence: payload.confidence,
        top_features: payload.top_attributions.map((a, idx) => ({
          feature_name: a.feature_name,
          feature_index: idx,
          attribution: a.attribution_value,
          feature_value: 0.0,
          direction:
            a.direction === 'increases_risk' || a.attribution_value >= 0 ? 'supports' : 'opposes',
        })),
        use_llm: payload.provider === 'gemini',
      }),
    });

    return {
      summary: raw.summary,
      evidence: raw.evidence || [],
      suggested_action: raw.suggested_action,
      confidence_note: raw.confidence_note,
      provider: raw.provider,
      validated: raw.validated,
      latency_ms: 25.0,
    };
  },

  // Replay
  getReplayStatus: async (): Promise<ReplayStatusResponse> => {
    const raw = await request<{
      is_running: boolean;
      flows_streamed: number;
      attacks_detected: number;
      rate_flows_per_sec: number;
      model?: string;
      current_model?: string;
      uptime_seconds: number;
      current_index: number;
    }>('/replay/status');

    return {
      is_running: Boolean(raw.is_running),
      flows_streamed: Number(raw.flows_streamed || 0),
      attacks_detected: Number(raw.attacks_detected || 0),
      rate_flows_per_sec: Number(raw.rate_flows_per_sec || 10.0),
      current_model: raw.model || raw.current_model || 'xgb_ova',
      uptime_seconds: Number(raw.uptime_seconds || 0),
      current_index: Number(raw.current_index || 0),
    };
  },

  startReplay: (req?: ReplayStartRequest): Promise<{ status: string; message: string }> => {
    const payload = {
      model: req?.model_name || 'xgb_ova',
      rate: req?.rate_flows_per_sec ?? 10.0,
      auto_explain: req?.auto_explain ?? false,
      ...(req?.max_flows ? { max_flows: req.max_flows } : {}),
    };
    return request<{ status: string; message: string }>(
      '/replay/start',
      {
        method: 'POST',
        body: JSON.stringify(payload),
      },
      true
    );
  },

  stopReplay: (): Promise<{ status: string; message: string }> => {
    return request<{ status: string; message: string }>(
      '/replay/stop',
      {
        method: 'POST',
      },
      true
    );
  },

  stepReplay: async (model_name?: string): Promise<{ status: string; alert?: AlertItem }> => {
    const raw = await request<{
      prediction?: unknown;
      alert?: {
        id?: string;
        alert_id?: string;
        timestamp: string;
        attack_class: AttackClass;
        predicted_label?: number;
        confidence: number;
        severity: SeverityLevel;
        model?: string;
        model_name?: string;
        top_features: string[];
        status?: 'new' | 'acknowledged' | 'resolved';
        flow_features?: number[];
        novelty?: number;
        out_of_distribution?: boolean;
      } | null;
    }>(
      '/replay/step',
      {
        method: 'POST',
      },
      true
    );

    let alertItem: AlertItem | undefined = undefined;
    if (raw && raw.alert) {
      const a = raw.alert;
      alertItem = {
        alert_id: a.id || a.alert_id || 'ALT-STEP',
        timestamp: a.timestamp,
        attack_class: a.attack_class,
        predicted_label: a.predicted_label ?? 1,
        confidence: a.confidence,
        severity: a.severity,
        model_name: a.model || a.model_name || model_name || 'xgb_ova',
        top_features: a.top_features || [],
        status: a.status || 'new',
        flow_features: a.flow_features,
        novelty: a.novelty ?? 0,
        out_of_distribution: a.out_of_distribution ?? false,
      };
    }

    return {
      status: 'ok',
      alert: alertItem,
    };
  },

  // Model integrity re-verification (Admin)
  reverifyModels: async (): Promise<{
    verified: boolean;
    files_checked: number;
    timestamp: string;
    hashes: Record<string, string>;
  }> => {
    return request('/health/verify-models', { method: 'POST' }, true);
  },
};
