import { StrictMode, useEffect } from "react";
import { createRoot } from "react-dom/client";
import "@fontsource-variable/inter";
import "@fontsource-variable/jetbrains-mono";
import "./styles/tokens.css";
import { AppShell } from "./components/AppShell";
import { FloatingProgressPill } from "./features/translate/FloatingProgressPill";
import { isMacTauri } from "./lib/platform";
import { useSettings } from "./state/settings";
import { useWorkspace, type WorkspaceId } from "./state/workspace";

if (isMacTauri()) {
  document.documentElement.dataset.platform = "macos";
}

const isPillWindow = new URLSearchParams(window.location.search).get("pill") === "1";

// Suppress browser context menu on app chrome; allow native Cut/Copy/Paste inside editable fields.
window.addEventListener("contextmenu", (e) => {
  const el = e.target as HTMLElement | null;
  if (el && (el.tagName === "INPUT" || el.tagName === "TEXTAREA" || el.isContentEditable)) return;
  e.preventDefault();
});

function App() {
  const init = useSettings((s) => s.init);
  const initWorkspace = useWorkspace((s) => s.initWorkspace);

  useEffect(() => {
    const q = new URLSearchParams(window.location.search);
    void init().then(() => {
      const category = q.get("category");
      if (category) {
        useWorkspace.getState().setWorkspace("settings");
        useSettings.getState().setCategory(category, q.get("subtab") ?? undefined);
      }
    });
    void initWorkspace().then(() => {
      const ws = q.get("workspace") as WorkspaceId | null;
      if (ws) useWorkspace.getState().setWorkspace(ws);
      if (q.get("palette") === "1") useWorkspace.getState().setPaletteOpen(true);
    });
  }, [init, initWorkspace]);

  return isPillWindow ? <FloatingProgressPill standalone /> : <AppShell />;
}

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <App />
  </StrictMode>,
);
