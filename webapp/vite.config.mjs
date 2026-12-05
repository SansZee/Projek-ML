import { defineConfig } from "vite";

// Saat dev, Vite melayani UI di :5173 dan mem-proxy API ke server Python di :8765.
// Saat build, aset masuk ke static/ dan dilayani langsung oleh server.py di /static.
export default defineConfig(({ command }) => ({
  base: command === "build" ? "/static/" : "/",
  build: {
    outDir: "static",
    emptyOutDir: true,
  },
  server: {
    host: "127.0.0.1",
    port: 5173,
    proxy: {
      "/api": "http://127.0.0.1:8765",
      "/sessions": "http://127.0.0.1:8765",
    },
  },
}));
