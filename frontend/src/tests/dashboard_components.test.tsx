import { describe, it, expect, vi } from 'vitest';
import { render, screen, fireEvent } from '@testing-library/react';
import App from '../App';
import { Navigation } from '../components/Navigation';
import { LiveFeedView } from '../components/LiveFeedView';
import { ModelObservatory } from '../components/ModelObservatory';
import { SystemIntegrityView } from '../components/SystemIntegrityView';
import { LimitsView } from '../components/LimitsView';
import { INITIAL_DEMO_ALERTS } from '../api/demoData';

describe('NETRA-IDS Frontend Component Suite', () => {
  it('renders Navigation and changes tabs on click', () => {
    const handleTabChange = vi.fn();
    render(
      <Navigation
        activeTab="live"
        onTabChange={handleTabChange}
        isOnline={true}
        isReplayRunning={false}
        replayRate={10}
      />
    );

    expect(screen.getByText(/NETRA/i)).toBeInTheDocument();
    expect(screen.getByRole('button', { name: /Alerts/i })).toBeInTheDocument();
    expect(screen.getByRole('button', { name: /Models/i })).toBeInTheDocument();
    expect(screen.getByRole('button', { name: /Limits/i })).toBeInTheDocument();
    expect(screen.getByRole('button', { name: /System/i })).toBeInTheDocument();

    // Click Models tab
    fireEvent.click(screen.getByTestId('tab-observatory'));
    expect(handleTabChange).toHaveBeenCalledWith('observatory');

    // Click Limits tab
    fireEvent.click(screen.getByTestId('tab-limits'));
    expect(handleTabChange).toHaveBeenCalledWith('limits');
  });

  it('renders LiveFeedView with KPIs, replay controls, alert table, and grouping toggle', () => {
    const mockStart = vi.fn();
    const mockStop = vi.fn();
    const mockStep = vi.fn();
    const mockRefresh = vi.fn();
    const mockSelect = vi.fn();

    render(
      <LiveFeedView
        alerts={INITIAL_DEMO_ALERTS}
        replayStatus={{
          is_running: false,
          flows_streamed: 150,
          attacks_detected: 42,
          rate_flows_per_sec: 10,
          current_model: 'xgb_ova',
          uptime_seconds: 60,
          current_index: 150,
        }}
        onStartReplay={mockStart}
        onStopReplay={mockStop}
        onStepReplay={mockStep}
        onRefreshAlerts={mockRefresh}
        onSelectAlert={mockSelect}
        autoRefresh={true}
        onToggleAutoRefresh={vi.fn()}
        isLoading={false}
      />
    );

    // Verify KPI elements
    expect(screen.getByTestId('kpi-total-alerts')).toHaveTextContent(String(INITIAL_DEMO_ALERTS.length));
    expect(screen.getByText(/IDLE \/ READY/i)).toBeInTheDocument();

    // Verify Alert Table and rows
    const firstAlertId = INITIAL_DEMO_ALERTS[0].alert_id;
    expect(screen.getByTestId('table-alerts')).toBeInTheDocument();
    expect(screen.getByText(firstAlertId)).toBeInTheDocument();
    expect(screen.getAllByText('DoS Hulk').length).toBeGreaterThanOrEqual(1);

    // Click Replay start
    fireEvent.click(screen.getByTestId('btn-start-replay'));
    expect(mockStart).toHaveBeenCalled();

    // Click Step 1 Flow
    fireEvent.click(screen.getByTestId('btn-step-replay'));
    expect(mockStep).toHaveBeenCalledWith('xgb_ova');

    // Test Alert Grouping Toggle
    fireEvent.click(screen.getByTestId('toggle-grouped-view'));
    expect(screen.getByTestId('grouped-alerts-container')).toBeInTheDocument();

    // Toggle back to flat view
    fireEvent.click(screen.getByTestId('toggle-flat-view'));
    expect(screen.getByTestId('table-alerts')).toBeInTheDocument();

    // Click an alert row to open the Inspection Drawer
    fireEvent.click(screen.getByText(firstAlertId));
    expect(screen.getByTestId('inspection-drawer')).toBeInTheDocument();
    expect(screen.getByText(/Key feature drivers/i)).toBeInTheDocument();
    expect(screen.getByRole('button', { name: /Open full detail/i })).toBeInTheDocument();

    // Click full studio from drawer
    fireEvent.click(screen.getByTestId('btn-drawer-full-studio'));
    expect(mockSelect).toHaveBeenCalledWith(expect.objectContaining({ alert_id: firstAlertId }));
    expect(screen.queryByTestId('inspection-drawer')).not.toBeInTheDocument();

    // Re-open and close with close button
    fireEvent.click(screen.getByText(firstAlertId));
    expect(screen.getByTestId('inspection-drawer')).toBeInTheDocument();
    fireEvent.click(screen.getByTestId('btn-close-drawer'));
    expect(screen.queryByTestId('inspection-drawer')).not.toBeInTheDocument();
  });

  it('renders ModelObservatory with benchmark matrix, dataset toggle, and attack importance', () => {
    render(<ModelObservatory />);

    expect(screen.getByTestId('table-model-benchmarks')).toBeInTheDocument();
    expect(screen.getAllByText('XGBoost One-vs-All')[0]).toBeInTheDocument();
    expect(screen.getByText('97.12%')).toBeInTheDocument();
    expect(screen.getByText(/Always-BENIGN Baseline/i)).toBeInTheDocument();

    // Toggle to 2018 cross-dataset transfer view
    fireEvent.click(screen.getByTestId('toggle-dataset-2018'));
    expect(screen.getByTestId('table-model-benchmarks')).toBeInTheDocument();
    expect(screen.getByText(/Cross-Dataset Transfer \(CSE-CIC-IDS2018/i)).toBeInTheDocument();

    // Test tab click on attack class
    const ddosButton = screen.getByRole('button', { name: 'DDoS' });
    fireEvent.click(ddosButton);
    expect(screen.getByText(/Top Attribution Drivers for DDoS/i)).toBeInTheDocument();
  });

  it('renders LimitsView with adversarial evasion, stability, and transferability tables', () => {
    render(<LimitsView />);

    expect(screen.getByTestId('table-limits-evasion')).toBeInTheDocument();
    expect(screen.getByText(/Empirical Limitations & Adversarial Boundaries/i)).toBeInTheDocument();
    expect(screen.getByText(/Feature-vector Evasion Experiments/i)).toBeInTheDocument();

    // Click Explanation Manipulation tab
    fireEvent.click(screen.getByRole('button', { name: /2\. Explanation Manipulation/i }));
    expect(screen.getByTestId('table-limits-manipulation')).toBeInTheDocument();

    // Click Label Poisoning tab
    fireEvent.click(screen.getByRole('button', { name: /3\. Label Poisoning/i }));
    expect(screen.getByTestId('table-limits-poisoning')).toBeInTheDocument();
  });

  it('renders SystemIntegrityView with manifest 44-file audit table', async () => {
    render(<SystemIntegrityView />);

    expect(await screen.findByTestId('table-manifest-audit')).toBeInTheDocument();
    expect(screen.getByText(/44 OF 44 SHA-256 MATCHED/i)).toBeInTheDocument();
    expect(screen.getByText('cic_ids2017/xgb_multiclass.json')).toBeInTheDocument();
  });

  it('renders full App and allows end-to-end navigation across all 5 views', async () => {
    render(<App />);

    // Starts on Alerts (live)
    expect(screen.getByTestId('kpi-total-alerts')).toBeInTheDocument();

    // Navigate to Alert detail via inspection drawer
    const firstAlert = screen.getByText('EX-001-DDOS');
    fireEvent.click(firstAlert);
    expect(screen.getByTestId('inspection-drawer')).toBeInTheDocument();
    fireEvent.click(screen.getByTestId('btn-drawer-full-studio'));
    expect(await screen.findByText(/Feature contributions & waterfall/i)).toBeInTheDocument();

    // Navigate to Models
    fireEvent.click(screen.getByTestId('tab-observatory'));
    expect(await screen.findByTestId('table-model-benchmarks')).toBeInTheDocument();

    // Navigate to Limits
    fireEvent.click(screen.getByTestId('tab-limits'));
    expect(await screen.findByTestId('table-limits-evasion')).toBeInTheDocument();

    // Navigate to System
    fireEvent.click(screen.getByTestId('tab-integrity'));
    expect(await screen.findByTestId('table-manifest-audit')).toBeInTheDocument();
  });
});
