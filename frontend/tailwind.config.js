/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{js,ts,jsx,tsx}'],
  darkMode: 'class',
  theme: {
    extend: {
      colors: {
        canvas: {
          DEFAULT: '#000000',
          card: '#121212',
          raised: '#18181b',
          border: '#27272a',
          light: '#ffffff',
          'card-light': '#f9fafb',
          'raised-light': '#f3f4f6',
          'border-light': '#e4e4e7',
        },
        accent: {
          DEFAULT: '#2563eb',
          hover: '#1d4ed8',
          subtle: '#1e3a8a',
        },
        severity: {
          critical: '#dc2626',
          high: '#ea580c',
          medium: '#d97706',
          low: '#64748b',
          info: '#2563eb',
        },
      },
      fontFamily: {
        sans: [
          'system-ui',
          '-apple-system',
          'BlinkMacSystemFont',
          '"Segoe UI"',
          'Roboto',
          '"Helvetica Neue"',
          'Arial',
          'sans-serif',
        ],
        mono: [
          'ui-monospace',
          'SFMono-Regular',
          'Menlo',
          'Monaco',
          'Consolas',
          'monospace',
        ],
      },
      borderRadius: {
        DEFAULT: '4px',
        sm: '2px',
        md: '4px',
        lg: '6px',
        badge: '9999px',
      },
      boxShadow: {
        drawer: '-4px 0 24px rgba(0, 0, 0, 0.7)',
      },
    },
  },
  plugins: [],
};
