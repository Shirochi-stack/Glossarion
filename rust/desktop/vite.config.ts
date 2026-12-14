import { defineConfig } from "vitest/config";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";
import type { Declaration } from "postcss";
import { scaleFontSizeValue } from "./src/lib/guiScale";

/** "GUI Font Scale" (gui_font_scale): every CSS font size times `--gui-font-scale` (src/lib/guiScale.ts). */
const guiFontScale = {
  postcssPlugin: "gl-gui-font-scale",
  Declaration: {
    "font-size"(decl: Declaration) {
      decl.value = scaleFontSizeValue(decl.value);
    },
  },
};

export default defineConfig({
  plugins: [react(), tailwindcss()],
  css: { postcss: { plugins: [guiFontScale] } },
  clearScreen: false,
  server: {
    port: 5173,
    strictPort: true,
    host: "127.0.0.1",
    watch: {
      ignored: ["**/src-tauri/**", "**/target/**"],
    },
  },
  optimizeDeps: {
    include: [
      "react",
      "react-dom",
      "react-dom/client",
      "zustand",
      "lucide-react",
      "@tanstack/react-virtual",
      "cmdk",
    ],
  },
  build: { target: "es2022", chunkSizeWarningLimit: 800 },
  test: { environment: "jsdom", globals: true, setupFiles: ["./src/test-setup.ts"], css: { include: [/tokens\.css/] } },
});
