import { defineConfig } from 'vite';
import { weft } from '@portalverse/weft/vite';
import { resolve } from 'node:path';
import { roomBuildBudget } from './scripts/roomBuildBudget';

export default defineConfig({
  // (relative asset paths: the built site works from any folder, such as a GitHub Pages project path)
  base: './',
  plugins: [weft(), roomBuildBudget()],
  resolve: {
    alias: {
      '@portalverse/core': resolve(__dirname, 'packages/core/src'),
      '@portalverse/worlds': resolve(__dirname, 'worlds'),
    },
  },
  build: {
    target: 'es2022',
    outDir: 'dist',
    // (the app, and the Room Gate page that `pnpm run gate` drives)
    rollupOptions: { input: { main: resolve(__dirname, 'index.html'), gate: resolve(__dirname, 'gate.html') } },
  },
});
