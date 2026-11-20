import { defineConfig, loadEnv } from 'vite';
import react from '@vitejs/plugin-react';
import path from 'path';

export default defineConfig(({ mode }) => {
  const env = loadEnv(mode, path.resolve(__dirname, '..'), '');
  const viewerKey = env.NETRA_VIEWER_API_KEY || env.VIEWER_API_KEY || '';
  const adminKey = env.NETRA_ADMIN_API_KEY || env.ADMIN_API_KEY || '';

  return {
    plugins: [react()],
    server: {
      port: 3000,
      proxy: {
        '/api': {
          target: 'http://127.0.0.1:8000',
          changeOrigin: true,
          rewrite: (p) => p.replace(/^\/api/, ''),
          configure: (proxy) => {
            proxy.on('proxyReq', (proxyReq, req) => {
              if (!proxyReq.getHeader('x-api-key')) {
                const isAdmin = req.url && (req.url.includes('/replay') || req.url.includes('/verify-models'));
                const key = isAdmin ? adminKey : viewerKey;
                if (key) {
                  proxyReq.setHeader('x-api-key', key);
                }
              }
            });
          },
        },
      },
    },
    test: {
      globals: true,
      environment: 'jsdom',
      setupFiles: './src/test/setup.ts',
    },
  };
});
