import { defineConfig } from 'vitest/config';
import { weft } from '@portalverse/weft/vite';
import { resolve } from 'node:path';

export default defineConfig({
  plugins: [weft({ types: false })],
  test: {
    environment: 'node',
    include: ['packages/core/src/__tests__/**/*.test.ts', 'worlds/**/*.test.ts', 'app/**/*.test.ts'],
  },
  resolve: {
    alias: {
      '@portalverse/core': resolve(__dirname, 'packages/core/src'),
      '@portalverse/worlds': resolve(__dirname, 'worlds'),
    },
  },
});
