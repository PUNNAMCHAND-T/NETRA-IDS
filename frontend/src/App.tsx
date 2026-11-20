import React, { useState, useEffect, useCallback, useRef } from 'react';
import { Navigation, TabType } from './components/Navigation';
import { LiveFeedView } from './components/LiveFeedView';
import { AttributionStudio } from './components/AttributionStudio';
import { ModelObservatory } from './components/ModelObservatory';
import { LimitsView } from './components/LimitsView';
import { SystemIntegrityView } from './components/SystemIntegrityView';
import { AlertItem, ModelName, ReplayStatusResponse } from './types';
import { api } from './api/client';
import { INITIAL_DEMO_ALERTS } from './api/demoData';
import { Hash } from './components/FormattedCode';
import buildInfo from './buildInfo.json';

export type ThemeMode = 'dark' | 'light' | 'system';

const getInitialTab = (): TabType => {
  if (typeof window !== 'undefined') {
    const params = new URLSearchParams(window.location.search);
    const tabParam = params.get('tab') as TabType;
    if (tabParam && ['live', 'attribution', 'observatory', 'limits', 'integrity'].includes(tabParam)) {
      return tabParam;
    }
    const hash = window.location.hash.replace('#', '') as TabType;
    if (hash && ['live', 'attribution', 'observatory', 'limits', 'integrity'].includes(hash)) {
      return hash;
    }
  }
  return 'live';
};

export const App: React.FC = () => {
  const [activeTab, setActiveTab] = useState<TabType>(getInitialTab);
  const [theme, setTheme] = useState<ThemeMode>(() => {
    if (typeof window !== 'undefined') {
      const params = new URLSearchParams(window.location.search);
      const themeParam = params.get('theme') as ThemeMode;
      if (themeParam && ['dark', 'light', 'system'].includes(themeParam)) return themeParam;
      const saved = localStorage.getItem('netra_theme') as ThemeMode;
      if (saved && ['dark', 'light', 'system'].includes(saved)) return saved;
    }
    return 'dark';
  });

  useEffect(() => {
    const root = document.documentElement;
    const applyTheme = (t: ThemeMode) => {
      let effective = t;
      if (t === 'system') {
        effective = window.matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light';
      }
      if (effective === 'dark') {
        root.classList.add('dark');
        root.classList.remove('light');
      } else {
        root.classList.remove('dark');
        root.classList.add('light');
      }
    };
    applyTheme(theme);
    if (typeof window !== 'undefined') {
      localStorage.setItem('netra_theme', theme);
    }
  }, [theme]);

  const [alerts, setAlerts] = useState<AlertItem[]>(INITIAL_DEMO_ALERTS);
  const [selectedAlert, setSelectedAlert] = useState<AlertItem | null>(INITIAL_DEMO_ALERTS[0]);
  const [replayStatus, setReplayStatus] = useState<ReplayStatusResponse>({
    is_running: false,
    flows_streamed: 0,
    attacks_detected: 0,
    rate_flows_per_sec: 10.0,
    current_model: 'xgb_ova',
    uptime_seconds: 0,
    current_index: 0,
  });
  const [isOnline, setIsOnline] = useState<boolean>(true);
  const [snapshotTime, setSnapshotTime] = useState<string>(
    () => new Date().toISOString().replace('T', ' ').slice(0, 19) + ' UTC'
  );
  const [autoRefresh, setAutoRefresh] = useState<boolean>(true);
  const [isLoading, setIsLoading] = useState<boolean>(false);

  // Poll alerts and replay status
  const fetchTelemetry = useCallback(async () => {
    try {
      // 1. Check health
      await api.getHealth();
      setIsOnline(true);

      // 2. Fetch Replay Status
      const rep = await api.getReplayStatus();
      setReplayStatus(rep);

      // 3. Fetch Alerts
      const alertData = await api.getAlerts({ limit: 100 });
      if (alertData && alertData.alerts && alertData.alerts.length > 0) {
        setAlerts((prev) => {
          // Merge unique alerts by alert_id, keeping the latest at the top
          const existingIds = new Set(alertData.alerts.map((a) => a.alert_id));
          const oldUnique = prev.filter((a) => !existingIds.has(a.alert_id));
          return [...alertData.alerts, ...oldUnique];
        });
      }
    } catch {
      // Offline fallback: keep existing alerts and indicate disconnected
      setIsOnline(false);
      setSnapshotTime(new Date().toISOString().replace('T', ' ').slice(0, 19) + ' UTC');
    }
  }, []);

  // Polling loop
  const pollingRef = useRef<number | null>(null);

  useEffect(() => {
    fetchTelemetry();

    if (autoRefresh) {
      pollingRef.current = window.setInterval(fetchTelemetry, 2500);
    }

    return () => {
      if (pollingRef.current) {
        clearInterval(pollingRef.current);
      }
    };
  }, [autoRefresh, fetchTelemetry]);

  // Replay handlers
  const handleStartReplay = async (rate: number, model: ModelName, autoExplain: boolean) => {
    try {
      await api.startReplay({
        rate_flows_per_sec: rate,
        model_name: model,
        auto_explain: autoExplain,
      });
      await fetchTelemetry();
    } catch (err) {
      console.error('Failed to start replay:', err);
      await fetchTelemetry();
    }
  };

  const handleStopReplay = async () => {
    try {
      await api.stopReplay();
      await fetchTelemetry();
    } catch (err) {
      console.error('Failed to stop replay:', err);
    }
  };

  const handleStepReplay = async (model: ModelName) => {
    try {
      const res = await api.stepReplay(model);
      if (res && res.alert) {
        const newAlert = res.alert as AlertItem;
        setAlerts((prev) => [newAlert, ...prev]);
        setSelectedAlert(newAlert);
      }
      await fetchTelemetry();
    } catch (err) {
      console.error('Failed to step replay:', err);
    }
  };

  const handleRefreshAlerts = async () => {
    setIsLoading(true);
    await fetchTelemetry();
    setIsLoading(false);
  };

  const handleTabChange = (tab: TabType) => {
    setActiveTab(tab);
    if (typeof window !== 'undefined' && window.history?.pushState) {
      const url = new URL(window.location.href);
      url.searchParams.set('tab', tab);
      window.history.pushState({}, '', url.toString());
    }
  };

  const handleSelectAlert = (alert: AlertItem) => {
    setSelectedAlert(alert);
    handleTabChange('attribution');
  };

  return (
    <div className="min-h-screen bg-white dark:bg-black text-zinc-900 dark:text-zinc-100 flex flex-col font-sans transition-colors">
      {/* Top Navigation */}
      <Navigation
        activeTab={activeTab}
        onTabChange={handleTabChange}
        isOnline={isOnline}
        isReplayRunning={replayStatus.is_running}
        replayRate={replayStatus.rate_flows_per_sec}
        snapshotTime={snapshotTime}
        theme={theme}
        onThemeChange={setTheme}
      />

      {/* Main Operations Canvas */}
      <main className="flex-1 max-w-7xl w-full mx-auto px-4 sm:px-6 lg:px-8 py-6">
        {activeTab === 'live' && (
          <LiveFeedView
            alerts={alerts}
            replayStatus={replayStatus}
            onStartReplay={handleStartReplay}
            onStopReplay={handleStopReplay}
            onStepReplay={handleStepReplay}
            onRefreshAlerts={handleRefreshAlerts}
            onSelectAlert={handleSelectAlert}
            autoRefresh={autoRefresh}
            onToggleAutoRefresh={() => setAutoRefresh(!autoRefresh)}
            isLoading={isLoading}
          />
        )}

        {activeTab === 'attribution' && (
          <AttributionStudio
            selectedAlert={selectedAlert}
            onSelectAnotherAlert={() => setActiveTab('live')}
          />
        )}

        {activeTab === 'observatory' && <ModelObservatory />}

        {activeTab === 'limits' && <LimitsView />}

        {activeTab === 'integrity' && (
          <SystemIntegrityView isOnline={isOnline} snapshotTime={snapshotTime} />
        )}
      </main>

      {/* Footer Strip */}
      <footer className="border-t border-zinc-200 dark:border-zinc-800 bg-zinc-50 dark:bg-zinc-950 py-3 text-xs text-zinc-600 dark:text-zinc-400 font-sans">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 flex flex-col sm:flex-row items-center justify-between gap-2">
          <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
            <span className="text-zinc-800 dark:text-zinc-300 font-semibold">NETRA-IDS dashboard</span>
            <span>•</span>
            <span>Model: <span className="text-zinc-700 dark:text-zinc-200">v1.0.0</span></span>
            <span>•</span>
            <span>Data: <span className="text-zinc-700 dark:text-zinc-200">CIC-IDS2017 test_v3 (374,892 flows)</span></span>
          </div>
          <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-zinc-500">
            <span>Numbers SHA-256: <Hash>{buildInfo.numbersSha256}</Hash></span>
            <span>•</span>
            <span>Build commit: <Hash>{buildInfo.gitCommit}</Hash></span>
            <span>•</span>
            <span>Built: {buildInfo.buildTime}</span>
          </div>
        </div>
      </footer>
    </div>
  );
};

export default App;
