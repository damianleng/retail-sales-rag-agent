import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// The UI calls the agent at /api/*. In development Vite forwards that to the agent on :8080;
// in Docker, nginx does the same (see nginx.conf). Same origin either way, so no CORS needed.
export default defineConfig({
  plugins: [react()],
  server: {
    port: 3000,
    strictPort: true,
    proxy: {
      "/api": {
        target: process.env.AGENT_URL ?? "http://localhost:8080",
        changeOrigin: true,
        rewrite: (path) => path.replace(/^\/api/, ""),
      },
    },
  },
});
