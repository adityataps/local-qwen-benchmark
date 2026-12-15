// Vite config. `npm run dev` serves the app with hot reload and sends /api to the backend on :8790;
// `npm run build` writes dist/, which dashboard/server.py serves.
import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// `npm run build:static` (VITE_STATIC=1) builds the public results-only page into dist-static/ with relative
// asset paths, so it works under GitHub Pages' /<repo>/ prefix; dashboard/export.py adds its data.
const STATIC = process.env.VITE_STATIC === "1";

export default defineConfig({
  plugins: [react()],
  base: STATIC ? "./" : "/",
  server: { proxy: { "/api": "http://127.0.0.1:8790" } },
  build: { outDir: STATIC ? "dist-static" : "dist", emptyOutDir: true },
});
