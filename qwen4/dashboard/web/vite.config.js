// Vite config. `npm run dev` serves the app with hot reload and sends /api to the backend on :8790;
// `npm run build` writes dist/, which dashboard/server.py serves.
import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig({
  plugins: [react()],
  server: { proxy: { "/api": "http://127.0.0.1:8790" } },
  build: { outDir: "dist", emptyOutDir: true },
});
