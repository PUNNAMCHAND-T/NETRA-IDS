/**
 * Sober design tokens adhering strictly to PART B specifications:
 * - Pure light background #FFFFFF / pure dark background #000000
 * - Single neutral accent: blue-600 (#2563eb)
 * - Muted functional severity colors
 * - Native system font stack
 * - Border radius <= 6px (except badges)
 * - Zero glow, gradients, neon, or uppercase
 */

export const tokens = {
  font: {
    system: 'system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif',
    mono: 'ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace',
  },
  colors: {
    // Pure dark canvas (#000000)
    dark: {
      canvas: '#000000',
      card: '#121212',
      raised: '#18181b',
      border: '#27272a',
      text: {
        primary: '#ffffff',
        secondary: '#a1a1aa',
        muted: '#71717a',
      },
    },
    // Pure light canvas (#FFFFFF)
    light: {
      canvas: '#ffffff',
      card: '#f9fafb',
      raised: '#f3f4f6',
      border: '#e4e4e7',
      text: {
        primary: '#09090b',
        secondary: '#52525b',
        muted: '#71717a',
      },
    },
    // Single restrained accent
    accent: {
      DEFAULT: '#2563eb',
      hover: '#1d4ed8',
      subtle: '#1e3a8a',
    },
    // Muted functional severity palette
    severity: {
      critical: {
        solid: '#dc2626',
        bg: '#450a0a',
        text: '#fca5a5',
        border: '#7f1d1d',
      },
      high: {
        solid: '#ea580c',
        bg: '#431407',
        text: '#fdba74',
        border: '#7c2d12',
      },
      medium: {
        solid: '#d97706',
        bg: '#451a03',
        text: '#fcd34d',
        border: '#78350f',
      },
      low: {
        solid: '#64748b',
        bg: '#1e293b',
        text: '#cbd5e1',
        border: '#334155',
      },
      info: {
        solid: '#2563eb',
        bg: '#172554',
        text: '#93c5fd',
        border: '#1e40af',
      },
    },
  },
  radii: {
    sm: '2px',
    md: '4px',
    lg: '6px',
    badge: '9999px',
  },
} as const;

export function formatConfidence(conf: number): string {
  const pct = conf * 100;
  if (pct >= 99.9) {
    return pct.toFixed(2) + '%';
  }
  return pct.toFixed(1) + '%';
}

export function formatZScore(z: number | null): string {
  if (z === null) return '—';
  const val = Math.abs(z) < 0.005 ? 0 : z;
  return `${val > 0 ? '+' : ''}${val.toFixed(2)} σ`;
}

export default tokens;
