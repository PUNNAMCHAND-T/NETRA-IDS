import React from 'react';

export type TabType = 'live' | 'observatory' | 'limits' | 'integrity' | 'attribution';
export type ThemeMode = 'dark' | 'light' | 'system';

interface NavigationProps {
  activeTab: TabType;
  onTabChange: (tab: TabType) => void;
  isOnline: boolean;
  isReplayRunning: boolean;
  replayRate: number;
  snapshotTime?: string;
  theme?: ThemeMode;
  onThemeChange?: (theme: ThemeMode) => void;
}

export const Navigation: React.FC<NavigationProps> = ({
  activeTab,
  onTabChange,
  isOnline,
  isReplayRunning,
  snapshotTime,
  theme = 'dark',
  onThemeChange,
}) => {
  return (
    <header className="border-b border-zinc-200 dark:border-zinc-800 bg-white dark:bg-black sticky top-0 z-40 transition-colors">
      {/* Simulation / Snapshot banner on every page */}
      <div className="bg-zinc-100 dark:bg-zinc-900 border-b border-zinc-200 dark:border-zinc-800 py-1.5 px-4 text-center">
        <p className="text-[12px] text-zinc-700 dark:text-zinc-300">
          {!isOnline ? (
            <span>
              <strong className="text-zinc-900 dark:text-zinc-200">Snapshot, backend offline</strong> (snapshot time: {snapshotTime || 'Recent'}). Offline simulation on benchmark dataset flows; not live packet capture.
            </span>
          ) : (
            'Offline simulation on benchmark dataset flows; not live packet capture.'
          )}
        </p>
      </div>

      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
        <div className="flex items-center justify-between h-14">
          {/* Brand */}
          <div className="flex items-center space-x-3">
            <span className="text-base font-semibold text-zinc-900 dark:text-white">
              NETRA-IDS
            </span>
            <span className="text-xs text-zinc-500 dark:text-zinc-400">
              Explainable intrusion detection
            </span>
          </div>

          {/* Nav Tabs (Alert detail removed per spec A7) */}
          <nav className="flex space-x-1" aria-label="Main Navigation">
            <button
              onClick={() => onTabChange('live')}
              data-testid="tab-live"
              className={`px-3 py-1.5 rounded text-xs font-medium transition-colors ${
                activeTab === 'live'
                  ? 'bg-zinc-200 dark:bg-zinc-800 text-zinc-900 dark:text-white'
                  : 'text-zinc-600 dark:text-zinc-400 hover:text-zinc-900 dark:hover:text-white hover:bg-zinc-100 dark:hover:bg-zinc-900'
              }`}
            >
              Alerts
              {isReplayRunning && (
                <span className="ml-1.5 inline-block w-1.5 h-1.5 rounded-full bg-orange-500" />
              )}
            </button>

            <button
              onClick={() => onTabChange('observatory')}
              data-testid="tab-observatory"
              className={`px-3 py-1.5 rounded text-xs font-medium transition-colors ${
                activeTab === 'observatory'
                  ? 'bg-zinc-200 dark:bg-zinc-800 text-zinc-900 dark:text-white'
                  : 'text-zinc-600 dark:text-zinc-400 hover:text-zinc-900 dark:hover:text-white hover:bg-zinc-100 dark:hover:bg-zinc-900'
              }`}
            >
              Models
            </button>

            <button
              onClick={() => onTabChange('limits')}
              data-testid="tab-limits"
              className={`px-3 py-1.5 rounded text-xs font-medium transition-colors ${
                activeTab === 'limits'
                  ? 'bg-zinc-200 dark:bg-zinc-800 text-zinc-900 dark:text-white'
                  : 'text-zinc-600 dark:text-zinc-400 hover:text-zinc-900 dark:hover:text-white hover:bg-zinc-100 dark:hover:bg-zinc-900'
              }`}
            >
              Limits
            </button>

            <button
              onClick={() => onTabChange('integrity')}
              data-testid="tab-integrity"
              className={`px-3 py-1.5 rounded text-xs font-medium transition-colors ${
                activeTab === 'integrity'
                  ? 'bg-zinc-200 dark:bg-zinc-800 text-zinc-900 dark:text-white'
                  : 'text-zinc-600 dark:text-zinc-400 hover:text-zinc-900 dark:hover:text-white hover:bg-zinc-100 dark:hover:bg-zinc-900'
              }`}
            >
              System
            </button>
          </nav>

          {/* Right Controls: Engine status + Theme toggle */}
          <div className="flex items-center space-x-4">
            {/* Theme Toggle (Light, Dark, System) */}
            {onThemeChange && (
              <div
                className="flex items-center rounded border border-zinc-200 dark:border-zinc-800 bg-zinc-100 dark:bg-zinc-900 p-0.5 text-[11px]"
                data-testid="theme-toggle"
              >
                <button
                  type="button"
                  onClick={() => onThemeChange('dark')}
                  data-testid="theme-btn-dark"
                  className={`px-2 py-0.5 rounded transition-colors ${
                    theme === 'dark'
                      ? 'bg-zinc-800 text-white font-medium'
                      : 'text-zinc-500 dark:text-zinc-400 hover:text-zinc-900 dark:hover:text-zinc-200'
                  }`}
                >
                  Dark
                </button>
                <button
                  type="button"
                  onClick={() => onThemeChange('light')}
                  data-testid="theme-btn-light"
                  className={`px-2 py-0.5 rounded transition-colors ${
                    theme === 'light'
                      ? 'bg-white text-zinc-900 font-medium border border-zinc-200'
                      : 'text-zinc-500 dark:text-zinc-400 hover:text-zinc-900 dark:hover:text-zinc-200'
                  }`}
                >
                  Light
                </button>
                <button
                  type="button"
                  onClick={() => onThemeChange('system')}
                  data-testid="theme-btn-system"
                  className={`px-2 py-0.5 rounded transition-colors ${
                    theme === 'system'
                      ? 'bg-zinc-200 dark:bg-zinc-800 text-zinc-900 dark:text-white font-medium'
                      : 'text-zinc-500 dark:text-zinc-400 hover:text-zinc-900 dark:hover:text-zinc-200'
                  }`}
                >
                  System
                </button>
              </div>
            )}

            {/* Engine status indicator */}
            <div className="flex items-center space-x-2 text-xs text-zinc-600 dark:text-zinc-400">
              <span
                className={`inline-block w-2 h-2 rounded-full ${
                  isOnline ? 'bg-green-600' : 'bg-zinc-500'
                }`}
              />
              <span>{isOnline ? 'Backend connected' : 'Snapshot, backend offline'}</span>
            </div>
          </div>
        </div>
      </div>
    </header>
  );
};

export default Navigation;
