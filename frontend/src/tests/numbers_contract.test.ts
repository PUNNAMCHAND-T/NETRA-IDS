import { describe, it, expect } from 'vitest';
import benchmarksData from '../api/benchmarksData.json';
import manifestData from '../api/manifestData.json';
import limitsData from '../api/limitsData.json';
import featureDefs from '../data/feature_definitions.json';

describe('Frontend Numbers Contract Verification', () => {
  it('verifies CIC-IDS2017 models have authentic test-split counts', () => {
    expect(benchmarksData.cic_ids2017).toBeDefined();
    expect(benchmarksData.cic_ids2017.length).toBe(8); // 1 baseline + 7 models

    // Check Always-BENIGN baseline
    const baseline = benchmarksData.cic_ids2017.find((m) => m.id === 'baseline_benign');
    expect(baseline).toBeDefined();
    expect(baseline?.accuracy).toBe(82.97);
    expect(baseline?.macroF1).toBe(0.0824);
    expect(baseline?.far).toBe(0.0);
    expect(baseline?.heartbleedRecall).toBe('0 of 3 (test split, 3 flows)');
    expect(baseline?.infiltrationRecall).toBe('0 of 6 (test split, 6 flows)');

    // Check Linear SVM OvR matches authentic logged values
    const svm = benchmarksData.cic_ids2017.find((m) => m.id === 'svm_ovr');
    expect(svm).toBeDefined();
    expect(svm?.accuracy).toBe(87.5);
    expect(svm?.macroF1).toBe(0.535);
    expect(svm?.far).toBe(11.88);
    expect(svm?.falseAlarms).toBe(36952);
    expect(svm?.heartbleedRecall).toBe('2 of 3 (test split, 3 flows)');
    expect(svm?.infiltrationRecall).toBe('5 of 6 (test split, 6 flows)');

    // Check XGBoost One-vs-All matches authentic logged values
    const xgbOva = benchmarksData.cic_ids2017.find((m) => m.id === 'xgb_ova');
    expect(xgbOva).toBeDefined();
    expect(xgbOva?.accuracy).toBe(97.12);
    expect(xgbOva?.macroF1).toBe(0.8405);
    expect(xgbOva?.far).toBe(2.79);
    expect(xgbOva?.falseAlarms).toBe(8679);
    expect(xgbOva?.heartbleedRecall).toBe('2 of 3 (test split, 3 flows)');
    expect(xgbOva?.infiltrationRecall).toBe('6 of 6 (test split, 6 flows)');

    // Verify all models format rare class recall strings strictly with "x of y (test split, y flows)"
    const testSplitPattern = /^\d+ of \d+ \(test split, \d+ flows\)$/;
    for (const m of benchmarksData.cic_ids2017) {
      expect(m.heartbleedRecall).toMatch(testSplitPattern);
      expect(m.infiltrationRecall).toMatch(testSplitPattern);
      expect(m.accuracy).toBeGreaterThanOrEqual(0);
      expect(m.accuracy).toBeLessThanOrEqual(100);
      expect(m.macroF1).toBeGreaterThanOrEqual(0);
      expect(m.macroF1).toBeLessThanOrEqual(1);
    }
  });

  it('verifies CSE-CIC-IDS2018 cross-dataset models match ground truth', () => {
    expect(benchmarksData.cse_cic_ids2018).toBeDefined();
    expect(benchmarksData.cse_cic_ids2018.length).toBe(8); // 1 baseline + 7 models

    // Check Always-BENIGN baseline for 2018
    const baseline2018 = benchmarksData.cse_cic_ids2018.find((m) => m.id === 'baseline_benign_2018');
    expect(baseline2018).toBeDefined();
    expect(baseline2018?.accuracy).toBe(83.07);
    expect(baseline2018?.macroF1).toBe(0.0907);
    expect(baseline2018?.far).toBe(0.0);
    expect(baseline2018?.infiltrationRecall).toBe('0 of 161934 (2018 dataset, 161934 flows)');

    // Check XGBoost One-vs-All on 2018
    const xgbOva2018 = benchmarksData.cse_cic_ids2018.find((m) => m.id === 'xgb_ova');
    expect(xgbOva2018?.accuracy).toBe(84.88);
    expect(xgbOva2018?.macroF1).toBe(0.2239);
    expect(xgbOva2018?.far).toBe(0.08);
    expect(xgbOva2018?.falseAlarms).toBe(10189);
    expect(xgbOva2018?.infiltrationRecall).toBe('43 of 161934 (2018 dataset, 161934 flows)');
  });

  it('verifies System page manifest data has exactly 44 production models with valid digests', () => {
    expect(manifestData).toBeDefined();
    expect(manifestData.length).toBe(44);

    for (const item of manifestData) {
      expect(item.sha256_short).toHaveLength(12);
      expect(item.sha256_full).toHaveLength(64);
      expect(item.sha256_full.startsWith(item.sha256_short)).toBe(true);
      expect(item.verified).toBe(true);
      expect(item.match_status).toBe('Verified match');
    }
  });

  it('verifies Limits page data contains authentic adversarial numbers', () => {
    expect(limitsData).toBeDefined();
    expect(limitsData.evasion.length).toBe(19);
    expect(limitsData.manipulation.length).toBe(6);
    expect(limitsData.poisoning.length).toBe(6);

    // Evasion checks
    const padding15 = limitsData.evasion.find((e) => e['Perturbation Parameter'] === 'beta = 1.5');
    expect(padding15).toBeDefined();
    expect(padding15?.['Evasion Rate (% to BENIGN)']).toBe('37.41%');

    // Manipulation checks (crafted manipulation rows)
    const shapManip = limitsData.manipulation.find((m) => m.Explainer.includes('TreeSHAP (Crafted'));
    expect(shapManip).toBeDefined();
    expect(shapManip?.['Top-1 Feature Swap Rate']).toBe('8.1%');

    const limeManip = limitsData.manipulation.find((m) => m.Explainer.includes('LIME (Crafted'));
    expect(limeManip).toBeDefined();
    expect(limeManip?.['Top-1 Feature Swap Rate']).toBe('22.1%');
  });

  it('verifies feature definitions are distinct, non-embellished, and each has a source URL', () => {
    expect(featureDefs).toBeDefined();
    const entries = Object.entries(featureDefs);
    expect(entries.length).toBeGreaterThanOrEqual(70);

    const counts: Record<string, number> = {};
    for (const [, val] of entries) {
      const desc = typeof val === 'object' && val !== null ? (val as any).description : (val as string);
      const sourceUrl = typeof val === 'object' && val !== null ? (val as any).source_url : undefined;

      expect(desc).toBeDefined();
      expect(desc.length).toBeGreaterThan(10);
      expect(sourceUrl).toBeDefined();
      expect(sourceUrl).toMatch(/^https?:\/\//);

      // Verify absence of embellishments
      expect(desc).not.toContain('Network traffic flow metric computed by CICFlowMeter');
      expect(desc).not.toContain('high in HTTP data transfers');
      expect(desc).not.toContain('capturing TCP options framing');
      expect(desc).not.toContain('low values signal automated polling');

      counts[desc] = (counts[desc] || 0) + 1;
      expect(counts[desc]).toBeLessThanOrEqual(1);
    }
  });

  it('verifies all 6 curated examples have authentic script-computed TreeSHAP numbers and satisfy A2, A3, A5', async () => {
    const curatedModule = await import('../data/curated_examples.json');
    const curatedExamples = curatedModule.default;
    expect(curatedExamples.length).toBe(6);

    const intFeatures = [
      'Destination Port', 'Total Fwd Packets', 'Total Backward Packets',
      'FIN Flag Count', 'SYN Flag Count', 'RST Flag Count', 'PSH Flag Count',
      'ACK Flag Count', 'URG Flag Count', 'CWE Flag Count', 'ECE Flag Count',
      'Fwd PSH Flags', 'Bwd PSH Flags', 'Fwd URG Flags', 'Bwd URG Flags',
      'act_data_pkt_fwd', 'Subflow Fwd Packets', 'Subflow Bwd Packets'
    ];

    const pktLenFeatures = [
      'Fwd Packet Length Max', 'Fwd Packet Length Min', 'Fwd Packet Length Mean', 'Fwd Packet Length Std',
      'Bwd Packet Length Max', 'Bwd Packet Length Min', 'Bwd Packet Length Mean', 'Bwd Packet Length Std',
      'Min Packet Length', 'Max Packet Length', 'Packet Length Mean', 'Packet Length Std',
      'Avg Fwd Segment Size', 'Avg Bwd Segment Size', 'min_seg_size_forward'
    ];

    for (const ex of curatedExamples) {
      expect(ex.row_index).toBeGreaterThanOrEqual(0);
      expect(ex.base_margin).toBeDefined();
      expect(ex.output_margin).toBeDefined();
      expect(ex.base_margin).not.toBe(0.0372);
      expect(ex.output_margin).not.toBe(0.8772);
      expect(ex.softmax_probability).toBeDefined();
      expect(ex.confidence).toBe(ex.softmax_probability);
      expect(ex.additivity_error).toBeLessThan(1e-4);

      // A2: Examples show no time ("Example")
      expect(ex.timestamp).toBe('Example');

      // A3: No viva defense note
      expect((ex as any).viva_walkthrough).toBeUndefined();
      expect(ex.what_to_notice).toBeDefined();
      expect(ex.what_to_notice).toContain(`Ground truth is ${ex.ground_truth}`);
      expect(ex.what_to_notice).toContain(`predicted class is ${ex.attack_class}`);
      expect(ex.what_to_notice).toContain('Top 3 feature contributions to');

      // Check alignment claim strictly if computed
      const zScores = Object.values(ex.z_scores || {}) as number[];
      const maxZ = Math.max(...zScores.map((z) => Math.abs(z)));
      if (ex.what_to_notice.includes('align cleanly with training distributions')) {
        expect(maxZ).toBeLessThan(3.0);
      }

      // A5: Plausibility of displayed values
      const rf = ex.raw_features as Record<string, number>;
      expect(rf).toBeDefined();

      for (const [, v] of Object.entries(rf)) {
        expect(v).toBeGreaterThanOrEqual(0.0); // Non-negative
      }

      // Integer counts
      for (const f of intFeatures) {
        if (rf[f] !== undefined) {
          expect(Math.abs(rf[f] - Math.round(rf[f]))).toBeLessThan(1e-4);
        }
      }

      // Packet lengths <= 65535
      for (const f of pktLenFeatures) {
        if (rf[f] !== undefined) {
          expect(rf[f]).toBeLessThanOrEqual(65535);
        }
      }

      // Means <= Maximums
      expect(rf['Fwd Packet Length Mean']).toBeLessThanOrEqual(rf['Fwd Packet Length Max'] + 1e-4);
      expect(rf['Bwd Packet Length Mean']).toBeLessThanOrEqual(rf['Bwd Packet Length Max'] + 1e-4);
      expect(rf['Packet Length Mean']).toBeLessThanOrEqual(rf['Max Packet Length'] + 1e-4);

      // Totals >= Maximums
      expect(rf['Total Length of Fwd Packets']).toBeGreaterThanOrEqual(rf['Fwd Packet Length Max'] - 1e-4);
      expect(rf['Total Length of Bwd Packets']).toBeGreaterThanOrEqual(rf['Bwd Packet Length Max'] - 1e-4);

      // min_seg_size_forward plausible range
      expect(rf['min_seg_size_forward']).toBeGreaterThanOrEqual(0);
      expect(rf['min_seg_size_forward']).toBeLessThanOrEqual(65535);

      // Verify no placeholder ladders
      const top5Attrs = ex.top_features.slice(0, 5).map((tf: any) => tf.attribution_value);
      expect(top5Attrs).not.toEqual([0.28, 0.23, 0.18, 0.13, 0.08]);

      for (const tf of ex.top_features) {
        expect(tf.feature_value).not.toBe(12450.0);
      }
    }
  });
});
