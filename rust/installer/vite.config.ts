import { defineConfig } from "vitest/config";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";
import { fileURLToPath } from "node:url";

const here = (p: string) => fileURLToPath(new URL(p, import.meta.url));

// Glossarion Setup reuses the Rust desktop app's styles (tokens.css, Tailwind theme) and controls
// (Toggle, ConfirmModal) through the @desktop alias, so the installer looks like the app. React and
// lucide always come from this project's node_modules (one copy of React).
export default defineConfig({
  plugins: [react(), tailwindcss()],
  clearScreen: false,
  publicDir: "../desktop/public",
  resolve: {
    alias: [
      { find: "@desktop", replacement: here("../desktop/src") },
      { find: /^react$/, replacement: here("./node_modules/react") },
      { find: /^react\/(.*)$/, replacement: here("./node_modules/react/$1") },
      { find: /^react-dom$/, replacement: here("./node_modules/react-dom") },
      { find: /^react-dom\/(.*)$/, replacement: here("./node_modules/react-dom/$1") },
      { find: /^lucide-react$/, replacement: here("./node_modules/lucide-react") },
    ],
    dedupe: ["react", "react-dom"],
  },
  server: {
    port: 5174,
    strictPort: true,
    host: "127.0.0.1",
    fs: { allow: [".."] },
    watch: { ignored: ["**/src-tauri/**", "**/target/**"] },
  },
  build: { target: "es2022", chunkSizeWarningLimit: 800 },
  test: { environment: "jsdom", globals: true, setupFiles: ["./src/test-setup.ts"], css: { include: [/tokens\.css/] } },
});
