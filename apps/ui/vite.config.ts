import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// Tauri's dev server expects the Vite output on port 1420 by default.
// Locking the port keeps `npm run tauri dev` from racing against
// random port allocation on slow boots.
export default defineConfig({
  plugins: [react()],
  clearScreen: false,
  server: {
    port: 1420,
    strictPort: true,
    host: "127.0.0.1",
  },
  envPrefix: ["VITE_", "TAURI_"],
  build: {
    target: "es2022",
    minify: "esbuild",
    sourcemap: true,
  },
});
