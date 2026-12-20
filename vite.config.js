import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';
import tailwindcss from '@tailwindcss/vite';

export default defineConfig({
  plugins: [react(), tailwindcss()],
  // During development, API calls go to the FastAPI backend on port 8000.
  server: { proxy: { '/api': 'http://localhost:8000' } },
});
