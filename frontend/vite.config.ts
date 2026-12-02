import react from "@vitejs/plugin-react";
import { defineConfig } from "vitest/config";

// In development the UI is served by Vite and /api is proxied to the backend, so the browser sees ONE origin
// (needed for the PDF viewer iframe, which the API only allows from the same origin).
export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: { "/api": { target: process.env.VITE_DEV_API_TARGET ?? "http://localhost:8000", changeOrigin: false } },
  },
  test: {
    environment: "jsdom",
    globals: true,
    setupFiles: ["./src/test/setup.ts"],
    css: false,
  },
});
