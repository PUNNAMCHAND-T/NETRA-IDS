import { AlertItem, AttackClass } from '../types';
import curatedExamples from '../data/curated_examples.json';
import globalImportanceData from './globalImportance.json';

export const GLOBAL_ATTACK_IMPORTANCE: Record<
  AttackClass,
  { feature: string; importance: number; description: string }[]
> = globalImportanceData as Record<
  AttackClass,
  { feature: string; importance: number; description: string }[]
>;

export const INITIAL_DEMO_ALERTS: AlertItem[] = (curatedExamples as any[]).map((ex) => ({
  alert_id: ex.id,
  timestamp: ex.timestamp ?? 'Example',
  attack_class: ex.attack_class as AttackClass,
  predicted_label: 0,
  confidence: ex.confidence,
  severity: ex.severity,
  model_name: ex.model,
  top_features: ex.top_features.map((tf: any) => (typeof tf === 'string' ? tf : tf.feature_name)),
  status: 'new',
  flow_features: ex.flow_features,
  novelty: ex.novelty,
  out_of_distribution: ex.out_of_distribution,
  ground_truth: ex.ground_truth,
  marker: ex.category,
  title: ex.title,
  what_to_notice: ex.what_to_notice,
  base_margin: ex.base_margin,
  output_margin: ex.output_margin,
  additivity_error: ex.additivity_error,
  all_attributions: ex.all_attributions,
  raw_features: ex.raw_features,
  z_scores: ex.z_scores,
}));
