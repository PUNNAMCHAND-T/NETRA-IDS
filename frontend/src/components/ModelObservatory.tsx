import React, { useState } from 'react';
import {
  BarChart2,
  Cpu,
  Layers,
  Sliders,
} from 'lucide-react';
import { AttackClass } from '../types';
import { GLOBAL_ATTACK_IMPORTANCE } from '../api/demoData';
import benchmarksData from '../api/benchmarksData.json';

export const ModelObservatory: React.FC = () => {
  const [selectedAttack, setSelectedAttack] = useState<AttackClass>('DoS Hulk');
  const [datasetView, setDatasetView] = useState<'cic2017' | 'cse2018'>('cic2017');
  const [showPerClassRecall, setShowPerClassRecall] = useState(false);

  const attackClasses: AttackClass[] = [
    'DoS Hulk',
    'DDoS',
    'PortScan',
    'Bot',
    'Web Attack',
    'FTP-Patator',
    'SSH-Patator',
    'DoS slowloris',
    'DoS GoldenEye',
    'DoS Slowhttptest',
    'BENIGN',
  ];

  const perClassSupport2017 = [
    { name: 'BENIGN', n: 311029 },
    { name: 'Bot', n: 294 },
    { name: 'DDoS', n: 19203 },
    { name: 'DoS GoldenEye', n: 1543 },
    { name: 'DoS Hulk', n: 25920 },
    { name: 'DoS Slowhttptest', n: 785 },
    { name: 'DoS slowloris', n: 807 },
    { name: 'FTP-Patator', n: 891 },
    { name: 'PortScan', n: 13605 },
    { name: 'SSH-Patator', n: 484 },
    { name: 'Web Attack', n: 322 },
  ];

  const currentImportance = GLOBAL_ATTACK_IMPORTANCE[selectedAttack] || GLOBAL_ATTACK_IMPORTANCE['DoS Hulk'];
  const activeModels = datasetView === 'cic2017' ? benchmarksData.cic_ids2017 : benchmarksData.cse_cic_ids2018;

  return (
    <div className="space-y-6 pb-12">
      {/* Page Header */}
      <div className="p-4 rounded bg-zinc-950 border border-zinc-800">
        <div className="flex items-center space-x-2">
          <BarChart2 className="w-4 h-4 text-zinc-400" />
          <h2 className="text-sm font-semibold text-white">
            Models
          </h2>
        </div>
        <p className="text-xs text-zinc-400 mt-1 max-w-3xl font-sans">
          Evaluation of detection architectures across 374,892 test flows (CIC-IDS2017 test split) and 16,232,943 streaming flows (CSE-CIC-IDS2018 cross-dataset transfer), with comparative explanation quality metrics.
        </p>
      </div>

      {/* SECTION 1: Benchmark Matrix */}
      <div className="space-y-3">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
          <div className="flex items-center space-x-2">
            <Cpu className="w-4 h-4 text-zinc-400" />
            <h3 className="text-xs font-semibold text-white">
              {datasetView === 'cic2017'
                ? 'Detection models (CIC-IDS2017 test split: 374,892 flows)'
                : 'Cross-dataset transfer (CSE-CIC-IDS2018: 16,232,943 valid flows)'}
            </h3>
          </div>

          {/* Controls: Dataset View Toggle and Per-Class Recall Toggle */}
          <div className="flex flex-wrap items-center gap-2">
            {datasetView === 'cic2017' && (
              <button
                onClick={() => setShowPerClassRecall(!showPerClassRecall)}
                data-testid="toggle-per-class-recall"
                className={`px-3 py-1 rounded text-xs transition-colors border ${
                  showPerClassRecall
                    ? 'bg-zinc-800 text-white border-zinc-700 font-medium'
                    : 'bg-zinc-900 text-zinc-400 border-zinc-800 hover:text-zinc-200'
                }`}
              >
                {showPerClassRecall ? 'Hide per-class recall' : 'Show per-class recall (11 classes)'}
              </button>
            )}

            <div className="inline-flex rounded bg-zinc-900 p-0.5 border border-zinc-800 text-xs">
              <button
                onClick={() => setDatasetView('cic2017')}
                data-testid="toggle-dataset-2017"
                className={`px-3 py-1 rounded transition-colors ${
                  datasetView === 'cic2017'
                    ? 'bg-zinc-800 text-white font-medium'
                    : 'text-zinc-400 hover:text-zinc-200'
                }`}
              >
                CIC-IDS2017 test
              </button>
              <button
                onClick={() => setDatasetView('cse2018')}
                data-testid="toggle-dataset-2018"
                className={`px-3 py-1 rounded transition-colors ${
                  datasetView === 'cse2018'
                    ? 'bg-zinc-800 text-white font-medium'
                    : 'text-zinc-400 hover:text-zinc-200'
                }`}
              >
                CSE-CIC-IDS2018
              </button>
            </div>
          </div>
        </div>

        {/* Informative caveat for 2018 */}
        {datasetView === 'cse2018' && (
          <div className="p-3 rounded bg-zinc-950 border-l-2 border-l-amber-500 border border-zinc-800 text-xs">
            <div className="text-amber-300 font-medium mb-1">
              Cross-dataset base rate caveat:
            </div>
            <p className="text-zinc-300 font-sans leading-relaxed">
              Overall accuracy of 83.2%–84.9% reflects the <strong className="text-white">83.07% majority BENIGN share</strong>.
              The Always-BENIGN baseline achieves 83.07% accuracy with 0% attack detection.
              Low false alarm rates mirror missed attack traffic under domain shift.
            </p>
          </div>
        )}

        <div className="rounded border border-zinc-800 bg-zinc-950 overflow-hidden">
          <div className="overflow-x-auto">
            <table className="w-full text-left border-collapse text-xs min-w-[960px]" data-testid="table-model-benchmarks">
              <thead>
                <tr className="border-b border-zinc-800 bg-zinc-900/60 text-[11px] text-zinc-400 font-medium">
                  <th className="py-2.5 px-3 whitespace-nowrap">Model</th>
                  <th className="py-2.5 px-3 min-w-[280px]">Architecture</th>
                  <th className="py-2.5 px-3 text-right whitespace-nowrap">Accuracy</th>
                  <th className="py-2.5 px-3 text-right whitespace-nowrap">Macro F1 (11 classes)</th>
                  <th className="py-2.5 px-3 text-right whitespace-nowrap">False alarms (count / rate)</th>
                  <th className="py-2.5 px-3 text-center whitespace-nowrap">Heartbleed (test split)</th>
                  <th className="py-2.5 px-3 text-center whitespace-nowrap">Infiltration (test split)</th>
                  <th className="py-2.5 px-3 whitespace-nowrap">Seeds / uncertainty</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-zinc-900">
                {activeModels.map((m) => {
                  const isBaseline = m.isBaseline;
                  const tooltip = `${(m as any).source_file || (m as any).format || 'model'} (${(m as any).source_sha256 || 'verified'})`;
                  return (
                    <tr
                      key={m.id}
                      className={`hover:bg-zinc-900/40 transition-colors ${
                        isBaseline ? 'bg-zinc-900/20 text-zinc-400' : ''
                      }`}
                    >
                      <td className="py-2.5 px-3 whitespace-nowrap">
                        <span className="font-medium text-white">
                          {m.model}
                        </span>
                        {isBaseline && (
                          <span className="ml-2 inline-block px-1.5 py-0.2 rounded text-[10px] font-medium bg-zinc-800 text-zinc-300 border border-zinc-700">
                            Baseline
                          </span>
                        )}
                      </td>
                      <td className="py-2.5 px-3 text-zinc-400 text-[11px] min-w-[280px]">
                        {m.architecture}
                      </td>
                      <td
                        className="py-2.5 px-3 text-right text-zinc-200 cursor-help"
                        title={tooltip}
                      >
                        {m.accuracy.toFixed(2)}%
                      </td>
                      <td
                        className="py-2.5 px-3 text-right text-zinc-200 cursor-help"
                        title={tooltip}
                      >
                        {m.macroF1.toFixed(4)}
                      </td>
                      <td
                        className="py-2.5 px-3 text-right text-zinc-300 cursor-help"
                        title={tooltip}
                      >
                        {m.falseAlarms.toLocaleString()} ({m.far.toFixed(2)}%)
                      </td>
                      <td
                        className="py-2.5 px-3 text-center text-zinc-300 cursor-help"
                        title={tooltip}
                      >
                        {m.heartbleedRecall}
                      </td>
                      <td
                        className="py-2.5 px-3 text-center text-zinc-300 cursor-help"
                        title={tooltip}
                      >
                        {m.infiltrationRecall}
                      </td>
                      <td
                        className="py-2.5 px-3 whitespace-nowrap text-zinc-400 text-[11px] cursor-help"
                        title={(m as any).multiseedTooltip || m.multiseed}
                      >
                        {m.multiseed}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>

        {/* SECTION: Per-Class Recall Matrix */}
        {showPerClassRecall && datasetView === 'cic2017' && (
          <div className="space-y-2 mt-4">
            <div className="flex items-center justify-between">
              <h4 className="text-xs font-semibold text-white">
                Per-class recall matrix (11 classes with test support count N)
              </h4>
              <span className="text-[11px] text-zinc-400">
                Evaluation on test_v3.parquet (374,892 flows)
              </span>
            </div>

            <div className="rounded border border-zinc-800 bg-zinc-950 overflow-hidden">
              <div className="overflow-x-auto">
                <table className="w-full text-left border-collapse text-xs" data-testid="table-per-class-recall">
                  <thead>
                    <tr className="border-b border-zinc-800 bg-zinc-900/60 text-[11px] text-zinc-400 font-medium">
                      <th className="py-2.5 px-3 whitespace-nowrap">Model</th>
                      {perClassSupport2017.map((cls) => (
                        <th key={cls.name} className="py-2.5 px-2.5 text-right whitespace-nowrap">
                          {cls.name} (N={cls.n.toLocaleString()})
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-zinc-900">
                    {benchmarksData.cic_ids2017.map((m: any) => {
                      const isBaseline = m.isBaseline;
                      return (
                        <tr
                          key={m.id}
                          className={`hover:bg-zinc-900/40 transition-colors ${
                            isBaseline ? 'bg-zinc-900/20 text-zinc-400' : ''
                          }`}
                        >
                          <td className="py-2 px-3 whitespace-nowrap font-medium text-white">
                            {m.model}
                          </td>
                          {perClassSupport2017.map((cls) => {
                            const recallVal = m.per_class_recall?.[cls.name] ?? 0;
                            const isZeroBot = cls.name === 'Bot' && recallVal === 0;
                            return (
                              <td
                                key={cls.name}
                                className={`py-2 px-2.5 text-right tabular-nums ${
                                  isZeroBot
                                    ? 'text-amber-400'
                                    : recallVal >= 90
                                    ? 'text-zinc-200'
                                    : recallVal >= 50
                                    ? 'text-zinc-400'
                                    : 'text-red-400'
                                }`}
                              >
                                {recallVal.toFixed(1)}%
                              </td>
                            );
                          })}
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </div>

            <p className="text-[11px] text-zinc-500 font-sans">
              Note: Bot recall is 0.0% across all models due to temporal distribution drift (100% of test Bot flows have 0 forward payload bytes). Rare classes Heartbleed (N=3) and Infiltration (N=6) are reported via exact detection counts in the summary table above due to small test sample support.
            </p>
          </div>
        )}
      </div>

      {/* SECTION 2: Global Feature Importance by Attack Class */}
      <div className="space-y-3">
        <div className="flex items-center justify-between">
          <div className="flex items-center space-x-2">
            <Layers className="w-4 h-4 text-zinc-400" />
            <h3 className="text-xs font-semibold text-white">
              Global feature importance by attack class
            </h3>
          </div>
          <span className="text-[11px] text-zinc-400">
            Computed on 2,209 explained test flows
          </span>
        </div>

        {/* Attack Class Tabs */}
        <div className="flex flex-wrap gap-1 p-1 rounded bg-zinc-950 border border-zinc-800">
          {attackClasses.map((cls) => (
            <button
              key={cls}
              onClick={() => setSelectedAttack(cls)}
              className={`px-2.5 py-1 rounded text-xs transition-colors ${
                selectedAttack === cls
                  ? 'bg-zinc-800 text-white font-medium'
                  : 'text-zinc-400 hover:text-zinc-200'
              }`}
            >
              {cls}
            </button>
          ))}
        </div>

        {/* Global Importance Chart & Rationale */}
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
          {/* Bar Chart (7 cols) */}
          <div className="lg:col-span-7 rounded bg-zinc-950 border border-zinc-800 p-4 space-y-3">
            <div className="flex items-center justify-between border-b border-zinc-800 pb-2">
              <h4 className="text-xs font-medium text-zinc-300">
                Top attribution drivers for {selectedAttack}
              </h4>
              <span className="text-[11px] text-zinc-400">
                Mean absolute contribution
              </span>
            </div>

            <div className="space-y-2.5 pt-1">
              {currentImportance.map((item, idx) => {
                const percent = (item.importance / 0.45) * 100;
                return (
                  <div key={idx} className="space-y-1">
                    <div className="flex items-center justify-between text-xs">
                      <span className="text-zinc-300">
                        {idx + 1}. {item.feature}
                      </span>
                      <span className="text-zinc-400">
                        {(item.importance * 100).toFixed(1)}%
                      </span>
                    </div>
                    <div className="h-1.5 rounded bg-zinc-800 overflow-hidden">
                      <div
                        className="h-full bg-blue-600 rounded transition-all duration-300"
                        style={{ width: `${percent}%` }}
                      />
                    </div>
                  </div>
                );
              })}
            </div>
          </div>

          {/* Domain Semantic Explanations (5 cols) */}
          <div className="lg:col-span-5 rounded bg-zinc-950 border border-zinc-800 p-4 space-y-3">
            <h4 className="text-xs font-medium text-zinc-300 border-b border-zinc-800 pb-2">
              Network domain semantics ({selectedAttack})
            </h4>
            <div className="space-y-2 text-xs font-sans">
              {currentImportance.map((item, idx) => (
                <div key={idx} className="p-2 rounded bg-zinc-900/60 border border-zinc-800 space-y-0.5">
                  <div className="text-zinc-200 font-medium text-[11px]">
                    {item.feature}
                  </div>
                  <p className="text-zinc-400 text-[11px] leading-relaxed">
                    {item.description}
                  </p>
                </div>
              ))}
            </div>
          </div>
        </div>
      </div>

      {/* SECTION 3: Explanation Quality Benchmarks Table */}
      <div className="space-y-3">
        <div className="flex items-center justify-between">
          <div className="flex items-center space-x-2">
            <Sliders className="w-4 h-4 text-zinc-400" />
            <h3 className="text-xs font-semibold text-white">
              Explanation quality benchmarks
            </h3>
          </div>
          <span className="text-[11px] text-zinc-400">
            1,000-resample bootstrap 95% CIs
          </span>
        </div>

        <div className="rounded border border-zinc-800 bg-zinc-950 overflow-hidden">
          <table className="w-full text-left border-collapse text-xs">
            <thead>
              <tr className="border-b border-zinc-800 bg-zinc-900/60 text-[11px] text-zinc-400 font-medium">
                <th className="py-2.5 px-3">Metric</th>
                <th className="py-2.5 px-3">Observed value</th>
                <th className="py-2.5 px-3">Benchmark / comparison</th>
                <th className="py-2.5 px-3">Methodology & confidence interval</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-zinc-900">
              <tr className="hover:bg-zinc-900/40">
                <td className="py-2.5 px-3 font-medium text-zinc-200">Deletion fidelity AUC gain</td>
                <td className="py-2.5 px-3 text-zinc-100 font-medium">+0.142</td>
                <td className="py-2.5 px-3 text-zinc-400">Random feature elimination baseline</td>
                <td className="py-2.5 px-3 text-zinc-400 text-[11px]">SHAP features degrade model confidence faster than random (p &lt; 0.001); 95% CI: [0.128, 0.156]</td>
              </tr>
              <tr className="hover:bg-zinc-900/40">
                <td className="py-2.5 px-3 font-medium text-zinc-200">Attribution sparsity</td>
                <td className="py-2.5 px-3 text-zinc-100 font-medium">7.4 features</td>
                <td className="py-2.5 px-3 text-zinc-400">80% cumulative absolute attribution</td>
                <td className="py-2.5 px-3 text-zinc-400 text-[11px]">XGBoost achieves highest sparsity: 7-8 of 78 features account for 80% total weight</td>
              </tr>
              <tr className="hover:bg-zinc-900/40">
                <td className="py-2.5 px-3 font-medium text-zinc-200">Cross-architecture consistency</td>
                <td className="py-2.5 px-3 text-zinc-100 font-medium">+0.7185</td>
                <td className="py-2.5 px-3 text-zinc-400">RF Multiclass vs RF One-vs-All</td>
                <td className="py-2.5 px-3 text-zinc-400 text-[11px]">Spearman rank correlation across shared top features on canonical test set</td>
              </tr>
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
};
