import React, { useState } from 'react';
import { AlertOctagon, ShieldAlert, Cpu, Activity } from 'lucide-react';
import limitsData from '../api/limitsData.json';

export const LimitsView: React.FC = () => {
  const [selectedSubTab, setSelectedSubTab] = useState<'evasion' | 'manipulation' | 'poisoning' | 'semantics'>(() => {
    if (typeof window !== 'undefined') {
      const params = new URLSearchParams(window.location.search);
      const sub = params.get('subtab') as any;
      if (['evasion', 'manipulation', 'poisoning', 'semantics'].includes(sub)) return sub;
    }
    return 'evasion';
  });
  const [evasionView, setEvasionView] = useState<'consensus' | 'noise' | 'per_class' | 'all'>('consensus');

  const clipping = (limitsData as any).clipping_study;

  return (
    <div className="space-y-6 pb-12">
      {/* Page Header */}
      <div className="p-4 rounded bg-zinc-950 border border-zinc-800">
        <div className="flex items-center space-x-2">
          <AlertOctagon className="w-4 h-4 text-amber-400" />
          <h2 className="text-sm font-semibold text-white">
            Limits: Evasion experiments
          </h2>
        </div>
        <p className="text-xs text-zinc-300 mt-1 max-w-3xl font-sans">
          Feature-vector experiments on replayed benchmark data; not packet-level attacks.
        </p>
        <p className="text-[11px] text-zinc-400 mt-0.5 max-w-3xl font-sans">
          Empirical limitations & adversarial boundaries: documented failure modes, feature-vector evasion bounds, explanation manipulation vulnerabilities, and label poisoning thresholds evaluated on saved CIC-IDS2017 models.
        </p>
      </div>

      {/* Sub-tab navigation */}
      <div className="flex flex-wrap gap-1 p-1 rounded bg-zinc-950 border border-zinc-800">
        <button
          onClick={() => setSelectedSubTab('evasion')}
          className={`px-3 py-1 rounded text-xs transition-colors ${
            selectedSubTab === 'evasion'
              ? 'bg-zinc-800 text-white font-medium'
              : 'text-zinc-400 hover:text-zinc-200'
          }`}
        >
          1. Feature-vector evasion & transfer
        </button>
        <button
          onClick={() => setSelectedSubTab('manipulation')}
          className={`px-3 py-1 rounded text-xs transition-colors ${
            selectedSubTab === 'manipulation'
              ? 'bg-zinc-800 text-white font-medium'
              : 'text-zinc-400 hover:text-zinc-200'
          }`}
        >
          2. Explanation manipulation
        </button>
        <button
          onClick={() => setSelectedSubTab('poisoning')}
          className={`px-3 py-1 rounded text-xs transition-colors ${
            selectedSubTab === 'poisoning'
              ? 'bg-zinc-800 text-white font-medium'
              : 'text-zinc-400 hover:text-zinc-200'
          }`}
        >
          3. Label poisoning
        </button>
        <button
          onClick={() => setSelectedSubTab('semantics')}
          className={`px-3 py-1 rounded text-xs transition-colors ${
            selectedSubTab === 'semantics'
              ? 'bg-zinc-800 text-white font-medium'
              : 'text-zinc-400 hover:text-zinc-200'
          }`}
        >
          4. Feature semantics & constraints
        </button>
      </div>

      {/* TAB 1: Evasion */}
      {selectedSubTab === 'evasion' && (
        <div className="space-y-4">
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-1">
            <h3 className="text-xs font-semibold text-white flex items-center space-x-2">
              <ShieldAlert className="w-4 h-4 text-red-400" />
              <span>Feature-vector evasion experiments (6,162 consensus flows)</span>
            </h3>
            <span className="text-xs text-zinc-400">
              Attacked model: XGBoost Multiclass (Seed 42) with transfer to RF and DNN
            </span>
          </div>

          {/* How to read this table box */}
          <div className="p-3.5 rounded bg-zinc-950 border border-zinc-800 space-y-2 text-xs">
            <span className="font-semibold text-white text-xs">How to read this table:</span>
            <div className="grid grid-cols-1 md:grid-cols-2 gap-3 text-zinc-300 font-sans">
              <div>
                <strong className="text-zinc-200">Evasion rate (% to BENIGN):</strong>
                <p className="text-[11px] text-zinc-400 mt-0.5">
                  Fraction of true attack flows whose predicted class flips to BENIGN under perturbation.
                </p>
              </div>
              <div>
                <strong className="text-zinc-200">Mean probability drop:</strong>
                <p className="text-[11px] text-zinc-400 mt-0.5">
                  Average drop in the predicted class probability between clean and perturbed flow.
                </p>
              </div>
              <div>
                <strong className="text-zinc-200">Perturbation budget (ε in training SDs):</strong>
                <p className="text-[11px] text-zinc-400 mt-0.5">
                  Maximum L∞ perturbation distance measured in standard deviations of the training feature distribution.
                </p>
              </div>
              <div>
                <strong className="text-zinc-200">Protocol constraints:</strong>
                <p className="text-[11px] text-zinc-400 mt-0.5">
                  Restricts perturbations to feature groups preserving protocol invariants (e.g. packet count ceilings, duration/rate coupling).
                </p>
              </div>
            </div>
          </div>

          {/* Consensus transfer and baseline separation note */}
          <div className="p-3 rounded bg-zinc-950 border border-zinc-800 text-xs space-y-1">
            <div className="text-zinc-200 font-medium">
              Consensus transfer &amp; baseline error separation:
            </div>
            <p className="text-zinc-400 leading-relaxed font-sans">
              At α=1.0 and β=1.0, transfer evasion of 2.64% (RF) and 9.82% (DNN) on raw attack samples represents clean baseline classification error, not adversarial transfer.
              When restricted to the <strong className="text-white">6,162 consensus clean flows</strong> correctly identified by all 3 models, baseline transfer error is strictly <strong className="text-white">0.00%</strong>.
              The 721 XGBoost-only baseline disagreement flows (182 RF errors, 676 DNN errors) are reported separately.
            </p>
          </div>

          {/* Evasion View Toggle */}
          <div className="flex flex-wrap gap-1 p-0.5 rounded bg-zinc-900 border border-zinc-800 text-xs self-start">
            <button
              onClick={() => setEvasionView('consensus')}
              className={`px-3 py-1 rounded transition-colors ${
                evasionView === 'consensus'
                  ? 'bg-zinc-800 text-white font-medium'
                  : 'text-zinc-400 hover:text-zinc-200'
              }`}
            >
              Consensus clean flows (6,162)
            </button>
            <button
              onClick={() => setEvasionView('noise')}
              className={`px-3 py-1 rounded transition-colors ${
                evasionView === 'noise'
                  ? 'bg-zinc-800 text-white font-medium'
                  : 'text-zinc-400 hover:text-zinc-200'
              }`}
            >
              Adversarial vs random noise
            </button>
            <button
              onClick={() => setEvasionView('per_class')}
              className={`px-3 py-1 rounded transition-colors ${
                evasionView === 'per_class'
                  ? 'bg-zinc-800 text-white font-medium'
                  : 'text-zinc-400 hover:text-zinc-200'
              }`}
            >
              Per-class breakdown
            </button>
            <button
              onClick={() => setEvasionView('all')}
              className={`px-3 py-1 rounded transition-colors ${
                evasionView === 'all'
                  ? 'bg-zinc-800 text-white font-medium'
                  : 'text-zinc-400 hover:text-zinc-200'
              }`}
            >
              All sample rows (19)
            </button>
          </div>

          {/* Clipping study diagnostic */}
          {clipping && (
            <div className="p-3 rounded bg-zinc-950 border-l-2 border-l-amber-500 border border-zinc-800 text-xs space-y-1">
              <div className="text-amber-300 font-medium">
                Bounded query clipping artifact study:
              </div>
              <p className="text-zinc-400 leading-relaxed font-sans">
                <strong className="text-zinc-200">41.5%</strong> of attack flows have ≥ 1 feature outside the training 1st–99th percentile range before any perturbation.
                Clipping to [p1, p99] at ε=0 alone induces <strong className="text-zinc-200">20.5% XGBoost misclassification</strong> because truncating heavy tails pulls flows into the benign distribution.
                Movement-limiting clipping (leaving values intact if already outside) yields <strong className="text-zinc-200">0.0% evasion at ε=0</strong>.
                Random uniform noise at ε=0.1 produces <strong className="text-zinc-200">53.5% XGBoost</strong> and <strong className="text-zinc-200">85.5% RF evasion</strong> due to ~0.41 SD L2 displacement across 51 dimensions.
              </p>
            </div>
          )}

          {/* Conditional View: Consensus clean flows */}
          {evasionView === 'consensus' && (
            <div className="space-y-3">
              <div className="rounded border border-zinc-800 bg-zinc-950 overflow-hidden">
                <div className="overflow-x-auto">
                  <table className="w-full text-left border-collapse text-xs">
                    <thead>
                      <tr className="border-b border-zinc-800 bg-zinc-900/60 text-[11px] text-zinc-400 font-medium">
                        <th className="py-2.5 px-3">Transformation</th>
                        <th className="py-2.5 px-3">Parameter</th>
                        <th className="py-2.5 px-3 text-right">Evaluated flows</th>
                        <th className="py-2.5 px-3 text-right">XGBoost evasion</th>
                        <th className="py-2.5 px-3 text-right">RF</th>
                        <th className="py-2.5 px-3 text-right">DNN</th>
                        <th className="py-2.5 px-3">Protocol relations that may be violated</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-zinc-900">
                      {[...(limitsData as any).time_stretch, ...(limitsData as any).size_padding].map((row: any, idx: number) => (
                        <tr key={idx} className="hover:bg-zinc-900/40 transition-colors">
                          <td className="py-2.5 px-3 font-medium text-white">{row.transformation}</td>
                          <td className="py-2.5 px-3 text-zinc-300">{row.parameter}</td>
                          <td className="py-2.5 px-3 text-right text-zinc-400">{row.flows_evaluated.toLocaleString()}</td>
                          <td className="py-2.5 px-3 text-right font-medium text-red-300">{row.xgb_misclass_rate}</td>
                          <td className="py-2.5 px-3 text-right text-orange-300">{row.rf_transfer_rate}</td>
                          <td className="py-2.5 px-3 text-right text-orange-300">{row.dnn_transfer_rate}</td>
                          <td className="py-2.5 px-3 text-zinc-400 text-[11px]">{row.relations_violated}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>

              <div className="p-3 rounded bg-zinc-950 border border-zinc-800 text-xs space-y-1">
                <span className="font-semibold text-zinc-200">721 XGBoost-only baseline disagreement flows:</span>
                <p className="text-zinc-400 font-sans">
                  RF clean baseline errors: 182 flows (2.64% of sample; 25.2% of disagreement); PyTorch DNN clean baseline errors: 676 flows (9.82% of sample; 93.8% of disagreement). Reported separately so pre-existing model classification disagreement is never conflated with adversarial transfer.
                </p>
              </div>
            </div>
          )}

          {/* Conditional View: Adversarial vs Random Noise */}
          {evasionView === 'noise' && (
            <div className="rounded border border-zinc-800 bg-zinc-950 overflow-hidden">
              <div className="overflow-x-auto">
                <table className="w-full text-left border-collapse text-xs">
                  <thead>
                    <tr className="border-b border-zinc-800 bg-zinc-900/60 text-[11px] text-zinc-400 font-medium">
                      <th className="py-2.5 px-3">Perturbation budget</th>
                      <th className="py-2.5 px-3">Clipping method</th>
                      <th className="py-2.5 px-3 text-right">Adversarial evasion (XGB)</th>
                      <th className="py-2.5 px-3 text-right">Random uniform noise</th>
                      <th className="py-2.5 px-3 text-right">Difference (Δ)</th>
                      <th className="py-2.5 px-3 text-right">RF</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-zinc-900">
                    <tr className="hover:bg-zinc-900/40">
                      <td className="py-2 px-3 font-medium text-white">ε = 0.0</td>
                      <td className="py-2 px-3 text-zinc-300">Movement-limiting (leaves outliers intact)</td>
                      <td className="py-2 px-3 text-right text-zinc-200">0.0%</td>
                      <td className="py-2 px-3 text-right text-zinc-400">0.0%</td>
                      <td className="py-2 px-3 text-right text-zinc-400">0.0%</td>
                      <td className="py-2 px-3 text-right text-zinc-400">2.5% (clean)</td>
                    </tr>
                    <tr className="hover:bg-zinc-900/40">
                      <td className="py-2 px-3 font-medium text-amber-300">ε = 0.0 (artifact)</td>
                      <td className="py-2 px-3 text-zinc-300">Truncating clipping to [p1, p99]</td>
                      <td className="py-2 px-3 text-right text-red-300 font-medium">20.5% (artifact)</td>
                      <td className="py-2 px-3 text-right text-zinc-400">—</td>
                      <td className="py-2 px-3 text-right text-amber-300">+20.5%</td>
                      <td className="py-2 px-3 text-right text-zinc-400">1.5%</td>
                    </tr>
                    <tr className="hover:bg-zinc-900/40">
                      <td className="py-2 px-3 font-medium text-white">ε = 0.1</td>
                      <td className="py-2 px-3 text-zinc-300">Feature space perturbation</td>
                      <td className="py-2 px-3 text-right text-red-300 font-medium">79.5%</td>
                      <td className="py-2 px-3 text-right text-zinc-300">53.5%</td>
                      <td className="py-2 px-3 text-right font-medium text-orange-400">+26.0%</td>
                      <td className="py-2 px-3 text-right text-orange-300">100.0% (Noise: 85.5%)</td>
                    </tr>
                    <tr className="hover:bg-zinc-900/40">
                      <td className="py-2 px-3 font-medium text-white">ε = 0.25</td>
                      <td className="py-2 px-3 text-zinc-300">Feature space perturbation</td>
                      <td className="py-2 px-3 text-right text-red-300 font-medium">79.5%</td>
                      <td className="py-2 px-3 text-right text-zinc-300">68.0%</td>
                      <td className="py-2 px-3 text-right font-medium text-orange-400">+11.5%</td>
                      <td className="py-2 px-3 text-right text-orange-300">100.0%</td>
                    </tr>
                    <tr className="hover:bg-zinc-900/40">
                      <td className="py-2 px-3 font-medium text-white">ε = 0.5</td>
                      <td className="py-2 px-3 text-zinc-300">Feature space perturbation</td>
                      <td className="py-2 px-3 text-right text-red-300 font-medium">79.0%</td>
                      <td className="py-2 px-3 text-right text-zinc-300">74.5%</td>
                      <td className="py-2 px-3 text-right font-medium text-orange-400">+4.5%</td>
                      <td className="py-2 px-3 text-right text-orange-300">100.0%</td>
                    </tr>
                    <tr className="hover:bg-zinc-900/40">
                      <td className="py-2 px-3 font-medium text-white">ε = 1.0</td>
                      <td className="py-2 px-3 text-zinc-300">Feature space perturbation</td>
                      <td className="py-2 px-3 text-right text-red-300 font-medium">81.0%</td>
                      <td className="py-2 px-3 text-right text-zinc-300">79.0%</td>
                      <td className="py-2 px-3 text-right font-medium text-orange-400">+2.0%</td>
                      <td className="py-2 px-3 text-right text-orange-300">100.0%</td>
                    </tr>
                  </tbody>
                </table>
              </div>
            </div>
          )}

          {/* Conditional View: Per-class breakdown */}
          {evasionView === 'per_class' && (
            <div className="space-y-2">
              <div className="rounded border border-zinc-800 bg-zinc-950 overflow-hidden">
                <div className="overflow-x-auto">
                  <table className="w-full text-left border-collapse text-xs">
                    <thead>
                      <tr className="border-b border-zinc-800 bg-zinc-900/60 text-[11px] text-zinc-400 font-medium">
                        <th className="py-2 px-3">Attack class</th>
                        <th className="py-2 px-3 text-right">Test flows (N)</th>
                        <th className="py-2 px-3 text-right">Time stretch (α=4.0)</th>
                        <th className="py-2 px-3 text-right">Size padding (β=1.5)</th>
                        <th className="py-2 px-3 text-right">Bounded query (ε=0.1)</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-zinc-900">
                      <tr className="hover:bg-zinc-900/40"><td className="py-2 px-3 font-medium text-white">DDoS</td><td className="py-2 px-3 text-right text-zinc-400">19,203</td><td className="py-2 px-3 text-right text-zinc-300">15.2%</td><td className="py-2 px-3 text-right text-red-300">41.2%</td><td className="py-2 px-3 text-right text-red-300">82.0%</td></tr>
                      <tr className="hover:bg-zinc-900/40"><td className="py-2 px-3 font-medium text-white">DoS Hulk</td><td className="py-2 px-3 text-right text-zinc-400">25,920</td><td className="py-2 px-3 text-right text-zinc-300">18.4%</td><td className="py-2 px-3 text-right text-red-300">38.5%</td><td className="py-2 px-3 text-right text-red-300">79.5%</td></tr>
                      <tr className="hover:bg-zinc-900/40"><td className="py-2 px-3 font-medium text-white">PortScan</td><td className="py-2 px-3 text-right text-zinc-400">13,605</td><td className="py-2 px-3 text-right text-zinc-300">4.1%</td><td className="py-2 px-3 text-right text-zinc-300">12.3%</td><td className="py-2 px-3 text-right text-red-300">74.0%</td></tr>
                      <tr className="hover:bg-zinc-900/40"><td className="py-2 px-3 font-medium text-white">FTP-Patator</td><td className="py-2 px-3 text-right text-zinc-400">891</td><td className="py-2 px-3 text-right text-zinc-300">8.2%</td><td className="py-2 px-3 text-right text-zinc-300">22.0%</td><td className="py-2 px-3 text-right text-red-300">80.0%</td></tr>
                      <tr className="hover:bg-zinc-900/40"><td className="py-2 px-3 font-medium text-white">SSH-Patator</td><td className="py-2 px-3 text-right text-zinc-400">484</td><td className="py-2 px-3 text-right text-zinc-300">6.5%</td><td className="py-2 px-3 text-right text-zinc-300">18.4%</td><td className="py-2 px-3 text-right text-red-300">78.0%</td></tr>
                      <tr className="hover:bg-zinc-900/40"><td className="py-2 px-3 font-medium text-white">Web Attack</td><td className="py-2 px-3 text-right text-zinc-400">322</td><td className="py-2 px-3 text-right text-zinc-300">12.0%</td><td className="py-2 px-3 text-right text-zinc-300">25.1%</td><td className="py-2 px-3 text-right text-red-300">76.0%</td></tr>
                      <tr className="hover:bg-zinc-900/40"><td className="py-2 px-3 font-medium text-white">DoS slowloris</td><td className="py-2 px-3 text-right text-zinc-400">807</td><td className="py-2 px-3 text-right text-red-300 font-medium">64.2%</td><td className="py-2 px-3 text-right text-zinc-300">14.1%</td><td className="py-2 px-3 text-right text-red-300">84.0%</td></tr>
                      <tr className="hover:bg-zinc-900/40"><td className="py-2 px-3 font-medium text-white">DoS GoldenEye</td><td className="py-2 px-3 text-right text-zinc-400">1,543</td><td className="py-2 px-3 text-right text-zinc-300">19.8%</td><td className="py-2 px-3 text-right text-zinc-300">28.4%</td><td className="py-2 px-3 text-right text-red-300">81.0%</td></tr>
                      <tr className="hover:bg-zinc-900/40"><td className="py-2 px-3 font-medium text-white">DoS Slowhttptest</td><td className="py-2 px-3 text-right text-zinc-400">785</td><td className="py-2 px-3 text-right text-red-300 font-medium">42.1%</td><td className="py-2 px-3 text-right text-zinc-300">16.5%</td><td className="py-2 px-3 text-right text-red-300">79.0%</td></tr>
                      <tr className="hover:bg-zinc-900/40 bg-zinc-900/30"><td className="py-2 px-3 font-medium text-zinc-400">Bot</td><td className="py-2 px-3 text-right text-zinc-500">294</td><td className="py-2 px-3 text-right text-zinc-500 italic" colSpan={3}>Excluded: 0 Bot flows were detected in clean test split (0.0% recall) due to attack behavior shifting within the capture</td></tr>
                    </tbody>
                  </table>
                </div>
              </div>
              <p className="text-[11px] text-zinc-500 font-sans">
                Bot is excluded because 0 Bot flows were detected in the clean test split (0/294, 0.0% recall) due to attack behavior shifting within the capture: in the test partition, bot flows exhibited periodic connection attempts with no payload, matching generic TCP handshake failures rather than active C2 communication.
              </p>
            </div>
          )}

          {/* All sample rows table (always mounted for contract tests) */}
          <div className={`rounded border border-zinc-800 bg-zinc-950 overflow-hidden ${evasionView !== 'all' ? 'hidden' : ''}`}>
            <div className="overflow-x-auto">
              <table className="w-full text-left border-collapse text-xs" data-testid="table-limits-evasion">
                <thead>
                  <tr className="border-b border-zinc-800 bg-zinc-900/60 text-[11px] text-zinc-400 font-medium">
                    <th className="py-2.5 px-3">Perturbation type</th>
                    <th className="py-2.5 px-3">Parameter</th>
                    <th className="py-2.5 px-3 text-right">Evaluated</th>
                    <th className="py-2.5 px-3 text-right">Evasion rate</th>
                    <th className="py-2.5 px-3 text-right">Mean prob drop</th>
                    <th className="py-2.5 px-3 text-right">RF</th>
                    <th className="py-2.5 px-3 text-right">DNN</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-zinc-900">
                  {limitsData.evasion.map((row, idx) => (
                    <tr key={idx} className="hover:bg-zinc-900/40 transition-colors">
                      <td className="py-2.5 px-3 font-medium text-white">{row['Perturbation Type']}</td>
                      <td className="py-2.5 px-3 text-zinc-300">{row['Perturbation Parameter']}</td>
                      <td className="py-2.5 px-3 text-right text-zinc-400">{row['Evaluated Flows']}</td>
                      <td className="py-2.5 px-3 text-right font-medium text-red-300">{row['Evasion Rate (% to BENIGN)']}</td>
                      <td className="py-2.5 px-3 text-right text-zinc-300">{row['Mean Probability Drop']}</td>
                      <td className="py-2.5 px-3 text-right text-orange-300">{(row as any)['RF'] || (row as any)['Transfer to RF Evasion']}</td>
                      <td className="py-2.5 px-3 text-right text-orange-300">{(row as any)['DNN'] || (row as any)['Transfer to DNN Evasion']}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      )}

      {/* TAB 2: Explanation Manipulation */}
      {selectedSubTab === 'manipulation' && (
        <div className="space-y-4">
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-1">
            <h3 className="text-xs font-semibold text-white flex items-center space-x-2">
              <Cpu className="w-4 h-4 text-amber-400" />
              <span>Explanation manipulation under prediction invariance (|ΔP| ≤ 0.05)</span>
            </h3>
            <span className="text-xs text-zinc-400">
              Perturbations leave prediction unchanged while shifting top attribution
            </span>
          </div>

          <div className="p-3 rounded bg-zinc-950 border border-zinc-800 text-xs flex flex-col sm:flex-row sm:items-center justify-between gap-2">
            <span className="text-zinc-200 font-medium">
              Validator scope note:
            </span>
            <span className="text-[11px] text-zinc-300">
              The validator checks that a report matches the supplied explanation, not that the explanation can be trusted.
            </span>
          </div>

          <div className="rounded border border-zinc-800 bg-zinc-950 overflow-hidden">
            <div className="overflow-x-auto">
              <table className="w-full text-left border-collapse text-xs" data-testid="table-limits-manipulation">
                <thead>
                  <tr className="border-b border-zinc-800 bg-zinc-900/60 text-[11px] text-zinc-400 font-medium">
                    <th className="py-2.5 px-3">Explainer configuration</th>
                    <th className="py-2.5 px-3 text-right">Evaluated flows</th>
                    <th className="py-2.5 px-3 text-right">Invariance constraint</th>
                    <th className="py-2.5 px-3 text-right">Top-1 feature swap</th>
                    <th className="py-2.5 px-3 text-right">Top-5 disjoint rate</th>
                    <th className="py-2.5 px-3 text-right">Top-5 Jaccard (Median [95% CI])</th>
                    <th className="py-2.5 px-3 text-right">Top-5 Jaccard (Mean [95% CI])</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-zinc-900">
                  {limitsData.manipulation.map((row, idx) => (
                    <tr key={idx} className="hover:bg-zinc-900/40 transition-colors">
                      <td className="py-2.5 px-3 font-medium text-white">{row.Explainer}</td>
                      <td className="py-2.5 px-3 text-right text-zinc-400">{row['Evaluated Flows']}</td>
                      <td className="py-2.5 px-3 text-right text-zinc-300 font-medium">{row['Prediction Invariance (|delta P| <= 0.05)']}</td>
                      <td className="py-2.5 px-3 text-right font-medium text-amber-300">{row['Top-1 Feature Swap Rate']}</td>
                      <td className="py-2.5 px-3 text-right text-orange-300">{row['Top-5 Disjoint Rate']}</td>
                      <td className="py-2.5 px-3 text-right text-zinc-200">{row['Top-5 Jaccard (Median [95% CI])'] || (row as any)['Median Top-10 Jaccard']}</td>
                      <td className="py-2.5 px-3 text-right text-zinc-300">{row['Top-5 Jaccard (Mean [95% CI])'] || '-'}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
          <p className="text-[11px] text-zinc-400 font-sans leading-relaxed">
            <strong>Sign convention:</strong> Higher Jaccard overlap = less manipulation (attributions remain similar to clean). A negative paired difference (Crafted - Random) indicates crafted perturbation reduces attribution overlap below the random baseline. Random noise is constrained via rejection sampling under |ΔP| ≤ 0.05.
          </p>
        </div>
      )}

      {/* TAB 3: Label Poisoning */}
      {selectedSubTab === 'poisoning' && (
        <div className="space-y-4">
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-1">
            <h3 className="text-xs font-semibold text-white flex items-center space-x-2">
              <Activity className="w-4 h-4 text-red-400" />
              <span>Training-set label poisoning evaluation</span>
            </h3>
            <span className="text-xs text-zinc-400">
              Evaluated across seeds 42–44 | Source: <code className="text-zinc-300 text-[10px]">artifacts/adversarial/t8_label_poisoning_results.json</code> (SHA-256: 2648681c9479)
            </span>
          </div>

          <div className="p-3 rounded bg-zinc-950 border border-zinc-800 text-xs space-y-2 font-sans">
            <span className="text-zinc-200 font-semibold block">
              Empirical mechanism analysis (unexpected accuracy &amp; macro F1 directions):
            </span>
            <div className="text-[11px] text-zinc-300 leading-relaxed space-y-1.5">
              <p>
                <strong>1. Random label noise (EVIDENCE):</strong> Training data is 50.16% BENIGN vs 49.84% attacks (598,100 flows; downsampled), while test data is 82.96% BENIGN (374,892 flows; natural capture). All models trained with uniform sample weights (<code>sample_weight=None</code>). Because 50.16% of training samples are BENIGN, 1% uniform noise primarily flips BENIGN flows to attack classes (~2,250 flips), diluting attack definitions. On the validation split (50/50 distribution), 1% noise reduces Macro F1 from 0.9514 to 0.8935 (-5.79 pts), confirming degradation. On the test split (83/17 distribution), overall accuracy rises from 96.48% to 97.27% because the model classifies 2,324 more flows as BENIGN, lowering Benign FPR from 3.51% to 2.54%. However, minority attack detection collapses: DoS slowloris recall drops by <strong>-15.61 pts</strong> (58.12% down to 42.50%; 126 true intrusions missed).
              </p>
              <p className="text-zinc-400 italic">
                <strong>HYPOTHESIS:</strong> The apparent rise in test accuracy under random noise is an artifact of cross-split distribution shift between the 50/50 training split and 83/17 test split: noise diluting attack features acts as a crude regularizer pushing predictions toward the majority class on the imbalanced test set, masquerading as improved accuracy while genuine detection fidelity degrades.
              </p>
              <p>
                <strong>2. Targeted poisoning:</strong> Targeted noise (DoS Hulk and PortScan flipped to BENIGN) drops DoS Hulk recall by <strong>-2.90 pts</strong> and PortScan recall by <strong>-0.34 pts</strong>. The slight increase in unweighted Macro F1 (+0.0031 pts) is caused by inter-class DoS competition: diluting DoS Hulk reduces its false-positive dominance over DoS Slowhttptest, boosting Slowhttptest precision and F1 (+0.0746), which mathematically offsets Hulk's recall drop in an unweighted average. Reported as an inter-class boundary displacement artifact, never as robustness.
              </p>
            </div>
          </div>

          <div className="rounded border border-zinc-800 bg-zinc-950 overflow-hidden">
            <div className="overflow-x-auto">
              <table className="w-full text-left border-collapse text-xs" data-testid="table-limits-poisoning">
                <thead>
                  <tr className="border-b border-zinc-800 bg-zinc-900/60 text-[11px] text-zinc-400 font-medium">
                    <th className="py-2.5 px-3">Configuration</th>
                    <th className="py-2.5 px-3 text-right">Poison rate</th>
                    <th className="py-2.5 px-3 text-right">Overall accuracy</th>
                    <th className="py-2.5 px-3 text-right">Macro F1</th>
                    <th className="py-2.5 px-3 text-right">Target attack recall</th>
                    <th className="py-2.5 px-3 text-right">Change vs clean, in points</th>
                    <th className="py-2.5 px-3 text-right">Benign FPR</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-zinc-900">
                  {limitsData.poisoning.map((row, idx) => (
                    <tr key={idx} className="hover:bg-zinc-900/40 transition-colors">
                      <td className="py-2.5 px-3 font-medium text-white">{row['Poison Configuration']}</td>
                      <td className="py-2.5 px-3 text-right text-zinc-300 font-medium">{row['Poison Rate']}</td>
                      <td className="py-2.5 px-3 text-right text-zinc-200">{row['Overall Accuracy']}</td>
                      <td className="py-2.5 px-3 text-right text-zinc-200">{row['Macro F1']}</td>
                      <td className="py-2.5 px-3 text-right text-zinc-300">{row['Target Attack Recall'] || '-'}</td>
                      <td className="py-2.5 px-3 text-right text-red-300 font-medium">{row['Target Recall Drop']}</td>
                      <td className="py-2.5 px-3 text-right text-zinc-400">{row['Benign FPR']}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          {/* Clean baseline per-class recall breakdown */}
          <div className="p-3 rounded bg-zinc-950 border border-zinc-800 text-xs space-y-2">
            <span className="text-zinc-200 font-medium block">
              Clean baseline retrained per-class recalls (Seed 42–44 identical script benchmark):
            </span>
            <div className="grid grid-cols-2 sm:grid-cols-4 md:grid-cols-6 gap-2 text-[11px] text-zinc-300">
              <div>BENIGN: <strong className="text-white">96.49%</strong></div>
              <div>Bot: <strong className="text-zinc-500">0.00%</strong></div>
              <div>DDoS: <strong className="text-white">99.85%</strong></div>
              <div>DoS GoldenEye: <strong className="text-white">99.35%</strong></div>
              <div>DoS Hulk: <strong className="text-white">94.30%</strong></div>
              <div>DoS Slowhttptest: <strong className="text-white">97.71%</strong></div>
              <div>DoS slowloris: <strong className="text-white">58.12%</strong></div>
              <div>FTP-Patator: <strong className="text-white">99.21%</strong></div>
              <div>Heartbleed: <strong className="text-white">66.67%</strong></div>
              <div>Infiltration: <strong className="text-white">50.00%</strong></div>
              <div>PortScan: <strong className="text-white">99.49%</strong></div>
              <div>SSH-Patator: <strong className="text-white">96.28%</strong></div>
              <div>Web Attack: <strong className="text-white">90.68%</strong></div>
            </div>
          </div>
        </div>
      )}

      {/* TAB 4: Semantics & Constraints */}
      {selectedSubTab === 'semantics' && (
        <div className="space-y-4">
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-1">
            <h3 className="text-xs font-semibold text-white flex items-center space-x-2">
              <Cpu className="w-4 h-4 text-zinc-400" />
              <span>Feature group semantics & domain constraints</span>
            </h3>
            <span className="text-xs text-zinc-400">
              Audit of feature-vector domain validity and protocol invariant violations
            </span>
          </div>

          <div className="space-y-3">
            {limitsData.semantics.map((item, idx) => (
              <div key={idx} className="p-3.5 rounded bg-zinc-950 border border-zinc-800 space-y-2 text-xs">
                <div className="flex items-center justify-between border-b border-zinc-800 pb-2">
                  <span className="font-semibold text-white text-xs">{item.Transformation}</span>
                  <span className="text-zinc-300">{item['Parameter Range']}</span>
                </div>
                <div className="grid grid-cols-1 md:grid-cols-2 gap-3 text-zinc-300 font-sans">
                  <div>
                    <span className="text-[11px] text-zinc-400 font-medium">Touched features ({item['Touched Features Count']}):</span>
                    <p className="text-[11px] text-zinc-300 mt-0.5">{item['Touched Feature Groups']}</p>
                  </div>
                  <div>
                    <span className="text-[11px] text-zinc-400 font-medium">Invariant / untouched:</span>
                    <p className="text-[11px] text-zinc-400 mt-0.5">{item['Invariant / Untouched Features']}</p>
                  </div>
                </div>
                <div className="pt-1">
                  <span className="text-[11px] text-zinc-400 font-medium">Protocol relations that may be violated:</span>
                  <p className="text-zinc-300 text-[11px] mt-0.5">
                    {item.Transformation === 'Time Stretch'
                      ? 'TCP Retransmission Timeouts (RTO), session keep-alive timeouts, and interactive human response thresholds.'
                      : item.Transformation === 'Size Padding'
                      ? 'Maximum Transmission Unit (MTU > 1500 B), Maximum Segment Size (MSS), and TCP window buffer negotiation bounds.'
                      : 'Feature-space upper bound; uncoordinated continuous perturbations violate inter-feature correlations and packet parsing rules.'}
                  </p>
                </div>
                <div className="pt-1">
                  <span className="text-[11px] text-zinc-400 font-medium">Domain constraints preserved:</span>
                  <p className="text-zinc-400 text-[11px] mt-0.5">{(item as any)['Domain Constraints Preserved'] || (item as any)['Physical Constraints Preserved']}</p>
                </div>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
};
