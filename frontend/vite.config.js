import { rename } from 'node:fs/promises'
import { defineConfig } from 'vite'
import { svelte } from '@sveltejs/vite-plugin-svelte'

// The built page ships inside the Python package, so `ai-congress serve` needs no Node.
const packaged = { outDir: '../src/ai_congress/web', emptyOutDir: true }

// `npm run build:site` builds the public page of recorded sessions instead.
const site = { outDir: 'dist-site', emptyOutDir: true, rollupOptions: { input: 'demo.html' } }
const asIndex = {
  name: 'site-index',
  closeBundle: () => rename('dist-site/demo.html', 'dist-site/index.html'),
}

export default defineConfig(({ mode }) => ({
  plugins: mode === 'site' ? [svelte(), asIndex] : [svelte()],
  base: mode === 'site' ? './' : '/',
  build: mode === 'site' ? site : packaged,
  server: {
    port: 3000,
    proxy: {
      '/api': 'http://127.0.0.1:8000',
      '/ws': { target: 'ws://127.0.0.1:8000', ws: true }
    }
  }
}))
