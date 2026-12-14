import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// Served at https://www.omkarthombre.com/cyberllm/ — the portfolio's Vercel
// project proxies /cyberllm/* to this project. Building into dist/cyberllm
// (Vercel's output directory stays "dist") means the files really live under
// /cyberllm/ here too, so the proxy needs no path rewriting.
export default defineConfig({
  plugins: [react()],
  base: '/cyberllm/',
  build: { outDir: 'dist/cyberllm', emptyOutDir: true },
})
