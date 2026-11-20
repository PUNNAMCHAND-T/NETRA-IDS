import React, { useState, useMemo, useEffect } from 'react';
import {
  Play,
  Square,
  StepForward,
  RefreshCw,
  Search,
  ChevronDown,
  ChevronUp,
  X,
  Copy,
  CheckCircle2,
  ArrowRight,
} from 'lucide-react';
import { AlertItem, ModelName, ReplayStatusResponse, SeverityLevel } from '../types';
import featureDefinitionsJson from '../data/feature_definitions.json';
import { Id } from './FormattedCode';
import { formatConfidence } from '../tokens';

const FEATURE_DEFINITIONS: Record<string, { description: string; source_url: string }> = featureDefinitionsJson;

interface LiveFeedViewProps {
  alerts: AlertItem[];
  replayStatus: ReplayStatusResponse;
  onStartReplay: (rate: number, model: ModelName, autoExplain: boolean) => Promise<void>;
  onStopReplay: () => Promise<void>;
  onStepReplay: (model: ModelName) => Promise<void>;
  onRefreshAlerts: () => Promise<void>;
  onSelectAlert: (alert: AlertItem) => void;
  autoRefresh?: boolean;
  onToggleAutoRefresh?: () => void;
  isLoading: boolean;
}

export const LiveFeedView: React.FC<LiveFeedViewProps> = ({
  alerts,
  replayStatus,
  onStartReplay,
  onStopReplay,
  onStepReplay,
  onRefreshAlerts,
  onSelectAlert,
  isLoading,
}) => {
  const [selectedSeverity, setSelectedSeverity] = useState<SeverityLevel | 'all'>('all');
  const [selectedAttackClass, setSelectedAttackClass] = useState<string>('all');
  const [searchQuery, setSearchQuery] = useState('');
  const [targetModel, setTargetModel] = useState<ModelName>('xgb_ova');
  const [targetRate, setTargetRate] = useState<number>(10);
  const [autoExplain, setAutoExplain] = useState<boolean>(true);
  const [groupMode, setGroupMode] = useState<'flat' | 'grouped'>('flat');
  const [expandedGroups, setExpandedGroups] = useState<Record<string, boolean>>({});
  const [drawerAlert, setDrawerAlert] = useState<AlertItem | null>(null);
  const [copiedAlertId, setCopiedAlertId] = useState<string | null>(null);
  const [viewMode, setViewMode] = useState<'all' | 'missed'>('all');

  // Close drawer on Escape key
  useEffect(() => {
    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        setDrawerAlert(null);
      }
    };
    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, []);

  // Open drawer from URL parameter if present
  useEffect(() => {
    if (typeof window !== 'undefined') {
      const params = new URLSearchParams(window.location.search);
      const drawerParam = params.get('drawer');
      if (drawerParam) {
        const found = alerts.find((a) => a.alert_id === drawerParam);
        if (found) {
          setDrawerAlert(found);
        }
      }
    }
  }, [alerts]);

  const copyShareableLink = (alertId: string) => {
    if (typeof window !== 'undefined') {
      const link = `${window.location.origin}${window.location.pathname}?tab=live&drawer=${alertId}`;
      navigator.clipboard.writeText(link).then(() => {
        setCopiedAlertId(alertId);
        setTimeout(() => setCopiedAlertId(null), 2500);
      });
    }
  };

  const filteredAlerts = useMemo(() => {
    return alerts.filter((alert) => {
      if (viewMode === 'missed' && alert.marker !== 'missed') {
        return false;
      }
      if (selectedSeverity !== 'all' && alert.severity !== selectedSeverity) {
        return false;
      }
      if (selectedAttackClass !== 'all' && alert.attack_class !== selectedAttackClass) {
        return false;
      }
      if (searchQuery.trim() !== '') {
        const q = searchQuery.toLowerCase();
        const matchesClass = alert.attack_class.toLowerCase().includes(q);
        const matchesId = alert.alert_id.toLowerCase().includes(q);
        const matchesFeatures = alert.top_features.some((f) => f.toLowerCase().includes(q));
        const matchesTruth = alert.ground_truth?.toLowerCase().includes(q) ?? false;
        return matchesClass || matchesId || matchesFeatures || matchesTruth;
      }
      return true;
    });
  }, [alerts, selectedSeverity, selectedAttackClass, searchQuery, viewMode]);

  const groupedAlerts = useMemo(() => {
    const groups: Record<
      string,
      {
        attack_class: string;
        alerts: AlertItem[];
        highestSeverity: SeverityLevel;
        maxConfidence: number;
        firstSeen: string;
        lastSeen: string;
        models: Set<string>;
      }
    > = {};

    filteredAlerts.forEach((alert) => {
      if (!groups[alert.attack_class]) {
        groups[alert.attack_class] = {
          attack_class: alert.attack_class,
          alerts: [],
          highestSeverity: alert.severity,
          maxConfidence: alert.confidence,
          firstSeen: alert.timestamp,
          lastSeen: alert.timestamp,
          models: new Set([alert.model_name]),
        };
      }
      const g = groups[alert.attack_class];
      g.alerts.push(alert);
      g.models.add(alert.model_name);
      if (alert.confidence > g.maxConfidence) {
        g.maxConfidence = alert.confidence;
      }
      if (new Date(alert.timestamp) > new Date(g.lastSeen)) {
        g.lastSeen = alert.timestamp;
      }
      if (new Date(alert.timestamp) < new Date(g.firstSeen)) {
        g.firstSeen = alert.timestamp;
      }
    });

    return Object.values(groups);
  }, [filteredAlerts]);

  const toggleGroup = (attackClass: string) => {
    setExpandedGroups((prev) => ({
      ...prev,
      [attackClass]: !prev[attackClass],
    }));
  };

  const criticalCount = alerts.filter((a) => a.severity === 'critical').length;
  const highCount = alerts.filter((a) => a.severity === 'high').length;
  const missedCount = alerts.filter((a) => a.marker === 'missed').length;

  const getSeverityBadge = (severity: SeverityLevel) => {
    switch (severity) {
      case 'critical':
        return (
          <span className="inline-flex items-center px-2 py-0.5 rounded text-[11px] font-medium bg-red-950 text-red-300 border border-red-800">
            Critical
          </span>
        );
      case 'high':
        return (
          <span className="inline-flex items-center px-2 py-0.5 rounded text-[11px] font-medium bg-orange-950 text-orange-300 border border-orange-800">
            High
          </span>
        );
      case 'medium':
        return (
          <span className="inline-flex items-center px-2 py-0.5 rounded text-[11px] font-medium bg-amber-950 text-amber-300 border border-amber-800">
            Medium
          </span>
        );
      case 'low':
        return (
          <span className="inline-flex items-center px-2 py-0.5 rounded text-[11px] font-medium bg-zinc-800 text-zinc-300 border border-zinc-700">
            Low
          </span>
        );
      default:
        return (
          <span className="inline-flex items-center px-2 py-0.5 rounded text-[11px] font-medium bg-zinc-800 text-zinc-300 border border-zinc-700">
            Info
          </span>
        );
    }
  };

  const getMarkerBadge = (marker?: string) => {
    if (!marker) return null;
    switch (marker) {
      case 'correct':
        return (
          <span className="inline-flex items-center px-1.5 py-0.5 rounded text-[11px] bg-green-950 text-green-300 border border-green-800">
            Correct
          </span>
        );
      case 'false_positive':
        return (
          <span className="inline-flex items-center px-1.5 py-0.5 rounded text-[11px] bg-red-950 text-red-300 border border-red-800">
            False alarm
          </span>
        );
      case 'missed':
        return (
          <span className="inline-flex items-center px-1.5 py-0.5 rounded text-[11px] bg-amber-950 text-amber-300 border border-amber-800">
            Missed attack
          </span>
        );
      case 'wrong_class':
        return (
          <span className="inline-flex items-center px-1.5 py-0.5 rounded text-[11px] bg-zinc-800 text-zinc-300 border border-zinc-700">
            Wrong class
          </span>
        );
      default:
        return (
          <span className="inline-flex items-center px-1.5 py-0.5 rounded text-[11px] bg-zinc-800 text-zinc-300 border border-zinc-700">
            {marker}
          </span>
        );
    }
  };

  const getStatusBadge = (alert: AlertItem) => {
    let status = 'new';
    if (alert.category === 'false_alarm' || alert.marker === 'false_positive' || alert.marker === 'false_alarm') {
      status = 'false positive';
    } else if (alert.category === 'correct' || alert.marker === 'correct') {
      status = 'confirmed';
    } else if (alert.marker === 'acknowledged') {
      status = 'acknowledged';
    }

    switch (status) {
      case 'confirmed':
        return (
          <span className="inline-flex items-center px-1.5 py-0.5 rounded text-[10px] font-medium bg-green-950/70 text-green-300 border border-green-800">
            confirmed
          </span>
        );
      case 'false positive':
        return (
          <span className="inline-flex items-center px-1.5 py-0.5 rounded text-[10px] font-medium bg-amber-950/70 text-amber-300 border border-amber-800">
            false positive
          </span>
        );
      case 'acknowledged':
        return (
          <span className="inline-flex items-center px-1.5 py-0.5 rounded text-[10px] font-medium bg-zinc-800 text-zinc-300 border border-zinc-700">
            acknowledged
          </span>
        );
      default:
        return (
          <span className="inline-flex items-center px-1.5 py-0.5 rounded text-[10px] font-medium bg-blue-950/70 text-blue-300 border border-blue-800">
            new
          </span>
        );
    }
  };

  return (
    <div className="space-y-4 pb-12">
      {/* Replay Control Bar */}
      <div className="p-3.5 rounded bg-zinc-950 border border-zinc-800 flex flex-wrap items-center justify-between gap-3 text-xs">
        <div className="flex flex-wrap items-center gap-3">
          <div className="flex items-center space-x-1.5">
            <label htmlFor="replay-model-select" className="text-zinc-400">Model:</label>
            <select
              id="replay-model-select"
              value={targetModel}
              onChange={(e) => setTargetModel(e.target.value as ModelName)}
              disabled={replayStatus.is_running}
              className="bg-zinc-900 border border-zinc-700 rounded px-2 py-1 text-white text-xs focus:outline-none"
            >
              <option value="xgb_ova">XGBoost One-vs-All</option>
              <option value="xgb_multi">XGBoost Multiclass</option>
              <option value="rf_ova">Random Forest One-vs-All</option>
              <option value="rf_multi">Random Forest Multiclass</option>
              <option value="svm_ovr">Linear SVM OvR</option>
              <option value="dnn_multi">PyTorch DNN Multiclass</option>
              <option value="dnn_ova">PyTorch DNN One-vs-All</option>
            </select>
          </div>

          <div className="flex items-center space-x-1.5">
            <label htmlFor="replay-rate-select" className="text-zinc-400">Rate:</label>
            <select
              id="replay-rate-select"
              value={targetRate}
              onChange={(e) => setTargetRate(Number(e.target.value))}
              disabled={replayStatus.is_running}
              className="bg-zinc-900 border border-zinc-700 rounded px-2 py-1 text-white text-xs focus:outline-none"
            >
              <option value={1}>1 flow/s</option>
              <option value={5}>5 flows/s</option>
              <option value={10}>10 flows/s</option>
              <option value={25}>25 flows/s</option>
              <option value={50}>50 flows/s</option>
            </select>
          </div>

          <div className="flex items-center space-x-1.5">
            <input
              id="auto-explain-chk"
              type="checkbox"
              checked={autoExplain}
              onChange={(e) => setAutoExplain(e.target.checked)}
              disabled={replayStatus.is_running}
              className="rounded bg-zinc-900 border-zinc-700 text-blue-600 focus:ring-0"
            />
            <label htmlFor="auto-explain-chk" className="text-zinc-400">
              Auto-explain (TreeSHAP)
            </label>
          </div>
        </div>

        <div className="flex items-center space-x-2">
          {!replayStatus.is_running ? (
            <button
              onClick={() => onStartReplay(targetRate, targetModel, autoExplain)}
              data-testid="btn-start-replay"
              className="px-3 py-1 rounded bg-blue-600 hover:bg-blue-500 text-white font-medium flex items-center space-x-1 transition-colors"
            >
              <Play className="w-3.5 h-3.5" />
              <span>Start replay</span>
            </button>
          ) : (
            <button
              onClick={onStopReplay}
              data-testid="btn-stop-replay"
              className="px-3 py-1 rounded bg-zinc-800 hover:bg-zinc-700 text-white font-medium flex items-center space-x-1 transition-colors"
            >
              <Square className="w-3.5 h-3.5 text-red-400" />
              <span>Stop replay</span>
            </button>
          )}

          <button
            onClick={() => onStepReplay(targetModel)}
            disabled={replayStatus.is_running}
            data-testid="btn-step-replay"
            className="px-2.5 py-1 rounded bg-zinc-900 hover:bg-zinc-800 border border-zinc-700 text-zinc-300 disabled:opacity-50 transition-colors flex items-center space-x-1"
            title="Step a single flow"
          >
            <StepForward className="w-3.5 h-3.5" />
            <span>Step flow</span>
          </button>

          <button
            onClick={onRefreshAlerts}
            disabled={isLoading}
            className="px-2 py-1 rounded bg-zinc-900 hover:bg-zinc-800 border border-zinc-700 text-zinc-300 transition-colors"
            title="Refresh alerts"
          >
            <RefreshCw className={`w-3.5 h-3.5 ${isLoading ? 'animate-spin' : ''}`} />
          </button>
        </div>
      </div>

      {/* Summary Line */}
      <div className="px-1 flex flex-wrap items-center justify-between text-xs text-zinc-400 gap-2">
        <div>
          <span data-testid="kpi-total-alerts" className="sr-only">{alerts.length}</span>
          Showing {filteredAlerts.length} alerts (<span className="text-red-400 font-medium">{criticalCount} critical</span>, <span className="text-orange-400 font-medium">{highCount} high</span>). Replay status: <span className="text-zinc-200">{replayStatus.is_running ? `Active (${replayStatus.rate_flows_per_sec} flows/s • ${replayStatus.flows_streamed.toLocaleString()} flows • ${replayStatus.attacks_detected} attacks)` : `Idle / ready (${replayStatus.flows_streamed.toLocaleString()} flows evaluated)`}</span>.
        </div>
        <div className="flex items-center space-x-3">
          <button
            onClick={() => setViewMode(viewMode === 'all' ? 'missed' : 'all')}
            className={`px-2 py-0.5 rounded text-xs border ${
              viewMode === 'missed'
                ? 'bg-amber-950 text-amber-300 border-amber-800'
                : 'bg-zinc-900 text-zinc-400 border-zinc-800 hover:text-white'
            }`}
          >
            {viewMode === 'missed' ? 'Show all alerts' : `Missed attacks view (${missedCount})`}
          </button>

          <button
            onClick={() => setGroupMode(groupMode === 'flat' ? 'grouped' : 'flat')}
            data-testid={groupMode === 'flat' ? 'toggle-grouped-view' : 'toggle-flat-view'}
            className="text-zinc-400 hover:text-white text-xs underline"
          >
            {groupMode === 'flat' ? 'Group by class' : 'Flat table'}
          </button>
        </div>
      </div>

      {/* Search and Filters */}
      <div className="flex flex-wrap items-center gap-2">
        <div className="relative flex-1 min-w-[200px]">
          <Search className="w-3.5 h-3.5 absolute left-3 top-2.5 text-zinc-500" />
          <input
            type="text"
            placeholder="Search by ID, class, or feature..."
            value={searchQuery}
            onChange={(e) => setSearchQuery(e.target.value)}
            className="w-full bg-zinc-950 border border-zinc-800 rounded pl-8 pr-3 py-1.5 text-xs text-white placeholder-zinc-500 focus:outline-none focus:border-zinc-700"
          />
        </div>

        <select
          value={selectedSeverity}
          onChange={(e) => setSelectedSeverity(e.target.value as SeverityLevel | 'all')}
          className="bg-zinc-950 border border-zinc-800 rounded px-2.5 py-1.5 text-xs text-zinc-300 focus:outline-none"
        >
          <option value="all">All severities</option>
          <option value="critical">Critical</option>
          <option value="high">High</option>
          <option value="medium">Medium</option>
          <option value="low">Low</option>
        </select>

        <select
          value={selectedAttackClass}
          onChange={(e) => setSelectedAttackClass(e.target.value)}
          className="bg-zinc-950 border border-zinc-800 rounded px-2.5 py-1.5 text-xs text-zinc-300 focus:outline-none"
        >
          <option value="all">All classes</option>
          <option value="DDoS">DDoS</option>
          <option value="DoS Hulk">DoS Hulk</option>
          <option value="DoS GoldenEye">DoS GoldenEye</option>
          <option value="DoS Slowhttptest">DoS Slowhttptest</option>
          <option value="DoS slowloris">DoS slowloris</option>
          <option value="PortScan">PortScan</option>
          <option value="FTP-Patator">FTP-Patator</option>
          <option value="SSH-Patator">SSH-Patator</option>
          <option value="Web Attack">Web Attack</option>
          <option value="Bot">Bot</option>
          <option value="Infiltration">Infiltration</option>
          <option value="Heartbleed">Heartbleed</option>
          <option value="BENIGN">BENIGN</option>
        </select>
      </div>

      {/* Main Table-First View */}
      {groupMode === 'grouped' ? (
        <div className="space-y-3" data-testid="grouped-alerts-container">
          {groupedAlerts.map((group) => (
            <div key={group.attack_class} className="rounded border border-zinc-800 bg-zinc-950 overflow-hidden">
              <div
                onClick={() => toggleGroup(group.attack_class)}
                className="p-3 bg-zinc-900/60 flex items-center justify-between cursor-pointer hover:bg-zinc-900 transition-colors"
              >
                <div className="flex items-center space-x-3">
                  <span className="font-semibold text-white text-xs">{group.attack_class}</span>
                  <span className="text-xs text-zinc-400">({group.alerts.length} alerts)</span>
                  {getSeverityBadge(group.highestSeverity)}
                </div>
                <div className="flex items-center space-x-2 text-xs text-zinc-400">
                  <span>Max conf: {(group.maxConfidence * 100).toFixed(1)}%</span>
                  {expandedGroups[group.attack_class] ? (
                    <ChevronUp className="w-4 h-4" />
                  ) : (
                    <ChevronDown className="w-4 h-4" />
                  )}
                </div>
              </div>
              {expandedGroups[group.attack_class] && (
                <div className="divide-y divide-zinc-900">
                  {group.alerts.map((alert) => (
                    <div
                      key={alert.alert_id}
                      onClick={() => setDrawerAlert(alert)}
                      className="p-2.5 px-4 flex items-center justify-between text-xs hover:bg-zinc-900/40 cursor-pointer"
                    >
                      <div className="flex items-center space-x-3">
                        <Id>{alert.alert_id}</Id>
                        <span className="text-zinc-400 text-[11px]">
                          {alert.alert_id.startsWith('EX-') || alert.timestamp === 'Example' || !alert.timestamp || alert.timestamp === '—'
                            ? '—'
                            : alert.timestamp.slice(11, 19)}
                        </span>
                        {getSeverityBadge(alert.severity)}
                      </div>
                      <div className="flex items-center space-x-4">
                        <span className="text-zinc-300">{(alert.confidence * 100).toFixed(1)}%</span>
                        <span className="text-zinc-400">{alert.model_name}</span>
                      </div>
                    </div>
                  ))}
                </div>
              )}
            </div>
          ))}
        </div>
      ) : (
        <div className="rounded border border-zinc-800 bg-zinc-950 overflow-hidden" data-testid="table-alerts">
        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse text-xs">
            <thead>
              <tr className="border-b border-zinc-800 bg-zinc-900/60 text-zinc-400 font-medium">
                <th className="py-2.5 px-3">Alert ID</th>
                <th className="py-2.5 px-3">Time (UTC)</th>
                <th className="py-2.5 px-3">Example status</th>
                <th className="py-2.5 px-3">Predicted class</th>
                <th className="py-2.5 px-3">Confidence</th>
                <th className="py-2.5 px-3">Severity</th>
                <th className="py-2.5 px-3">Ground truth</th>
                <th className="py-2.5 px-3">Outcome (replay only)</th>
                <th className="py-2.5 px-3">Model</th>
                <th className="py-2.5 px-3">Top feature drivers</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-zinc-900">
              {filteredAlerts.length === 0 ? (
                <tr>
                  <td colSpan={10} className="py-8 text-center text-zinc-500">
                    No alerts match the current filter.
                  </td>
                </tr>
              ) : (
                filteredAlerts.map((alert) => (
                  <tr
                    key={alert.alert_id}
                    onClick={() => setDrawerAlert(alert)}
                    className="hover:bg-zinc-900/50 cursor-pointer transition-colors"
                  >
                    <td className="py-2.5 px-3 whitespace-nowrap">
                      <Id>{alert.alert_id}</Id>
                    </td>
                    <td className="py-2.5 px-3 whitespace-nowrap text-zinc-400 text-[11px]">
                      {alert.alert_id.startsWith('EX-') || alert.timestamp === 'Example' || !alert.timestamp || alert.timestamp === '—'
                        ? '—'
                        : alert.timestamp.slice(11, 19)}
                    </td>
                    <td className="py-2.5 px-3 whitespace-nowrap">
                      {getStatusBadge(alert)}
                    </td>
                    <td className="py-2.5 px-3 whitespace-nowrap font-medium text-white">
                      {alert.attack_class}
                      {alert.out_of_distribution && (
                        <span
                          className="ml-2 text-[10px] px-1.5 py-0.2 rounded bg-amber-950 text-amber-300 border border-amber-800"
                          title="Unusual input: features beyond 5 SD of training mean"
                        >
                          Unusual input ({alert.novelty} &gt; 5 SD)
                        </span>
                      )}
                    </td>
                    <td className="py-2.5 px-3 whitespace-nowrap text-zinc-200">
                      {formatConfidence(alert.confidence)}
                    </td>
                    <td className="py-2.5 px-3 whitespace-nowrap">
                      {getSeverityBadge(alert.severity)}
                    </td>
                    <td className="py-2.5 px-3 whitespace-nowrap text-zinc-300">
                      {alert.ground_truth || '—'}
                    </td>
                    <td className="py-2.5 px-3 whitespace-nowrap">
                      {getMarkerBadge(alert.marker)}
                    </td>
                    <td className="py-2.5 px-3 whitespace-nowrap text-zinc-400 text-[11px]">
                      {alert.model_name}
                    </td>
                    <td className="py-2.5 px-3 text-zinc-400">
                      <div className="flex flex-wrap gap-1 max-w-sm">
                        {alert.top_features.slice(0, 3).map((feat, i) => (
                          <span
                            key={i}
                            className="inline-block px-1.5 py-0.5 rounded bg-zinc-900 border border-zinc-800 text-zinc-300 text-[10px] truncate max-w-[130px]"
                            title={feat}
                          >
                            {feat}
                          </span>
                        ))}
                      </div>
                    </td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>
      </div>
      )}

      {/* Slide-Over Inspection Drawer */}
      {drawerAlert && (
        <>
          <div
            className="fixed inset-x-0 bottom-0 top-[33px] bg-black/70 z-40 transition-opacity"
            onClick={() => setDrawerAlert(null)}
            aria-hidden="true"
          />

          <div
            role="dialog"
            aria-modal="true"
            aria-label={`Alert detail ${drawerAlert.alert_id}`}
            data-testid="inspection-drawer"
            className="fixed inset-y-0 right-0 top-[33px] w-full sm:max-w-xl bg-white dark:bg-zinc-950 border-l border-zinc-200 dark:border-zinc-800 shadow-drawer z-40 flex flex-col overflow-hidden text-xs"
          >
            {/* Drawer Header */}
            <div className="p-4 border-b border-zinc-800 bg-zinc-900 flex items-start justify-between">
              <div className="space-y-1">
                <div className="flex items-center space-x-2">
                  <Id className="text-sm font-bold text-white">{drawerAlert.alert_id}</Id>
                  {getSeverityBadge(drawerAlert.severity)}
                  {getMarkerBadge(drawerAlert.marker)}
                </div>
                <div className="text-[11px] text-zinc-400">
                  {drawerAlert.alert_id.startsWith('EX-') || drawerAlert.timestamp === 'Example' || !drawerAlert.timestamp || drawerAlert.timestamp === '—'
                    ? 'Time: — (Example)'
                    : `Recorded: ${drawerAlert.timestamp.replace('T', ' ').replace('Z', '')} UTC`}
                </div>
              </div>

              <div className="flex items-center space-x-1.5">
                <button
                  type="button"
                  onClick={() => copyShareableLink(drawerAlert.alert_id)}
                  className="p-1 rounded text-zinc-400 hover:text-white hover:bg-zinc-800 transition-colors"
                  title="Copy shareable link"
                >
                  {copiedAlertId === drawerAlert.alert_id ? (
                    <span className="flex items-center space-x-1 text-green-400 text-[11px]">
                      <CheckCircle2 className="w-3.5 h-3.5" />
                      <span>Copied</span>
                    </span>
                  ) : (
                    <Copy className="w-3.5 h-3.5" />
                  )}
                </button>
                <button
                  type="button"
                  onClick={() => setDrawerAlert(null)}
                  className="p-1 rounded text-zinc-400 hover:text-white hover:bg-zinc-800 transition-colors"
                  aria-label="Close drawer"
                  data-testid="btn-close-drawer"
                >
                  <X className="w-4 h-4" />
                </button>
              </div>
            </div>

            {/* Drawer Body */}
            <div className="flex-1 overflow-y-auto p-4 space-y-4">
              {/* Telemetry Box */}
              <div className="p-3.5 rounded bg-zinc-900/60 border border-zinc-800 space-y-2.5">
                <div className="grid grid-cols-2 gap-2 pb-2 border-b border-zinc-800">
                  <div>
                    <span className="text-[11px] text-zinc-400 block">Predicted class</span>
                    <span className="text-sm font-semibold text-white">{drawerAlert.attack_class}</span>
                  </div>
                  <div>
                    <span className="text-[11px] text-zinc-400 block">Confidence</span>
                    <span className="text-sm font-semibold text-white">
                      {formatConfidence(drawerAlert.confidence)}
                    </span>
                  </div>
                  <div>
                    <span className="text-[11px] text-zinc-400 block">Ground truth</span>
                    <span className="text-xs text-zinc-200">{drawerAlert.ground_truth || 'Unlabeled'}</span>
                  </div>
                  <div>
                    <span className="text-[11px] text-zinc-400 block">Model</span>
                    <span className="text-xs text-zinc-200">{drawerAlert.model_name}</span>
                  </div>
                </div>

                {drawerAlert.what_to_notice && (
                  <div className="p-2.5 rounded bg-zinc-900 border border-zinc-800 text-[11px] text-zinc-300 leading-relaxed">
                    <span className="font-semibold text-zinc-200 block mb-1">What to notice:</span>
                    {drawerAlert.what_to_notice}
                  </div>
                )}

                {drawerAlert.out_of_distribution && (
                  <div className="p-2.5 rounded bg-amber-950/40 border border-amber-800 text-[11px] text-amber-200">
                    <span className="font-semibold block mb-0.5">
                      Unusual input: {drawerAlert.novelty ?? 0} features beyond 5 SD
                    </span>
                    Values exceed 5 standard deviations from the training distribution mean. Extreme features indicate potential distribution shift.
                  </div>
                )}
              </div>

              {/* Attribution Drivers */}
              <div className="space-y-2">
                <div className="flex items-center justify-between text-zinc-300">
                  <span className="font-semibold">Key attribution drivers</span>
                  <span className="text-zinc-500 text-[11px]">Key feature drivers ({drawerAlert.top_features.length} of 78)</span>
                </div>

                <div className="space-y-1.5">
                  {drawerAlert.top_features.map((featName, idx) => {
                    const featDef = (FEATURE_DEFINITIONS as any)[featName];
                    const definition = typeof featDef === 'object' ? featDef?.description : (featDef || '');
                    const sourceUrl = typeof featDef === 'object' ? featDef?.source_url : undefined;
                    return (
                      <div
                        key={idx}
                        className="p-2.5 rounded bg-zinc-900/50 border border-zinc-800 space-y-1"
                      >
                        <div className="flex items-center justify-between">
                          <span className="font-medium text-zinc-200">
                            {idx + 1}. {featName}
                          </span>
                        </div>
                        {definition ? (
                          <p className="text-[11px] text-zinc-400 leading-normal">
                            {definition}
                            {sourceUrl ? (
                              <a
                                href={sourceUrl}
                                target="_blank"
                                rel="noreferrer"
                                className="text-[10px] text-blue-400 hover:underline block mt-0.5"
                              >
                                {sourceUrl}
                              </a>
                            ) : null}
                          </p>
                        ) : null}
                      </div>
                    );
                  })}
                </div>
              </div>
            </div>

            {/* Drawer Footer */}
            <div className="p-3 border-t border-zinc-800 bg-zinc-900 flex items-center justify-between gap-2">
              <button
                type="button"
                onClick={() => copyShareableLink(drawerAlert.alert_id)}
                className="px-3 py-1.5 rounded bg-zinc-800 hover:bg-zinc-700 text-zinc-300 text-xs transition-colors"
              >
                Copy link
              </button>

              <button
                type="button"
                onClick={() => {
                  onSelectAlert(drawerAlert);
                  setDrawerAlert(null);
                }}
                className="px-3 py-1.5 rounded bg-blue-600 hover:bg-blue-700 text-white font-medium text-xs flex items-center space-x-1.5 transition-colors"
                data-testid="btn-drawer-full-studio"
              >
                <span>Open full detail</span>
                <ArrowRight className="w-3.5 h-3.5" />
              </button>
            </div>
          </div>
        </>
      )}
    </div>
  );
};

export default LiveFeedView;
