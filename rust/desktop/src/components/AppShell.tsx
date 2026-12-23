import { useEffect, useState } from "react";
import { useShallow } from "zustand/react/shallow";
import {
  Activity, BookMarked, BookOpen, Image, KeyRound, Languages, Library, Moon,
  ScanSearch, Search, Settings, Sun, User,
} from "lucide-react";
import type { ComponentType } from "react";
import { clearRemoteConfig, getRemoteConfig, isMacTauri, setMinimizeToTray, setShowCmd, showCmdEnabled, subscribeMenuActions } from "../lib/platform";
import { UpdateBanner, useUpdates } from "../features/updates/UpdatePanel";
import { CommandPalette } from "../features/command-palette/CommandPalette";
import { DependencyWelcome } from "../features/deps/DependencyWelcome";
import { GlossaryNamesDialogHost } from "../features/glossary-names/GlossaryNameCheck";
import { DownloadConfirm } from "../features/deps/DownloadConfirm";
import { VideoQuestions } from "../features/video/VideoQuestions";
import { EpubStudioWorkspace } from "../features/epub-studio/EpubStudioWorkspace";
import { GlossaryWorkspace } from "../features/glossary/GlossaryWorkspace";
import { LibraryWorkspace } from "../features/library/LibraryWorkspace";
import { MangaWorkspace } from "../features/manga/MangaWorkspace";
import { ProgressWorkspace } from "../features/progress/ProgressWorkspace";
import { QAWorkspace } from "../features/qa/QAWorkspace";
import { SettingsWorkspace } from "../features/settings/SettingsWorkspace";
import { TranslateWorkspace } from "../features/translate/TranslateWorkspace";
import { useSettings } from "../state/settings";
import { useWorkspace, type WorkspaceId } from "../state/workspace";

const WORKSPACES: Array<{ id: WorkspaceId; label: string; Icon: ComponentType<{ size?: number; strokeWidth?: number }> }> = [
  { id: "translate", label: "Translate", Icon: Languages },
  { id: "library", label: "Library", Icon: Library },
  { id: "glossary", label: "Glossary", Icon: BookMarked },
  { id: "manga", label: "Manga", Icon: Image },
  { id: "qa", label: "QA Scan", Icon: ScanSearch },
  { id: "epub", label: "EPUB Studio", Icon: BookOpen },
];

function useTheme(): [string, () => void] {
  const [theme, setTheme] = useState(() => document.documentElement.dataset.theme ?? "dark");
  useEffect(() => {
    document.documentElement.dataset.theme = theme;
  }, [theme]);
  useEffect(() => {
    const mq = window.matchMedia?.("(prefers-color-scheme: light)");
    if (!mq?.addEventListener) return;
    const onChange = (e: MediaQueryListEvent) => {
      try {
        if (!localStorage.getItem("gl-theme")) setTheme(e.matches ? "light" : "dark");
      } catch { /* ignore */ }
    };
    mq.addEventListener("change", onChange);
    return () => mq.removeEventListener("change", onChange);
  }, []);
  const toggle = () => {
    const next = theme === "dark" ? "light" : "dark";
    try { localStorage.setItem("gl-theme", next); } catch { /* private mode */ }
    setTheme(next);
  };
  return [theme, toggle];
}

function NavButton({ active, onClick, children }: { active: boolean; onClick: () => void; children: React.ReactNode }) {
  return (
    <button
      onClick={onClick}
      aria-current={active ? "page" : undefined}
      className={`flex w-full items-center gap-2.5 rounded-[8px] px-2.5 py-2 text-left text-[13.5px] font-medium transition-colors ${
        active ? "bg-accent-soft text-fg [&>svg]:text-accent" : "text-fg/80 hover:bg-[var(--hairline)]"
      }`}
    >
      {children}
    </button>
  );
}

export function AppShell() {
  const { loading, error, init, setCategory, config } = useSettings();
  useEffect(() => {
    void setMinimizeToTray(Boolean(config.minimize_to_tray ?? config.close_to_tray ?? false));
  }, [config.minimize_to_tray, config.close_to_tray]);
  useEffect(() => {
    if (loading) return;
    void setShowCmd(showCmdEnabled(config));
  }, [loading, config.show_cmd]);
  const {
    workspace, lastWorkspace, setWorkspace, activeProfile, setPaletteOpen,
    currentJob, runJob, activeBookPath,
  } = useWorkspace(
    useShallow((s) => ({
      workspace: s.workspace,
      lastWorkspace: s.lastWorkspace,
      setWorkspace: s.setWorkspace,
      activeProfile: s.activeProfile,
      setPaletteOpen: s.setPaletteOpen,
      currentJob: s.currentJob,
      runJob: s.runJob,
      activeBookPath: s.activeBookPath,
    })),
  );
  const [theme, toggleTheme] = useTheme();

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key === ",") {
        e.preventDefault();
        setWorkspace("settings");
      } else if ((e.metaKey || e.ctrlKey) && e.key === "Enter" && activeBookPath && workspace === "translate") {
        e.preventDefault();
        void runJob("translate");
      }
    };
    window.addEventListener("keydown", onKey);
    let unlisten = () => {};
    void subscribeMenuActions((action) => {
      if (action === "open_settings") setWorkspace("settings");
      else if (action === "command_palette") setPaletteOpen(true);
      else if (action === "run_translation" && activeBookPath) void runJob("translate");
    }).then((fn) => { unlisten = fn; });
    return () => {
      window.removeEventListener("keydown", onKey);
      unlisten();
    };
  }, [activeBookPath, runJob, setPaletteOpen, setWorkspace, workspace]);

  if (loading) {
    return <div className="flex h-full items-center justify-center text-muted" role="status">Connecting to engine…</div>;
  }
  if (error) {
    return (
      <div className="flex h-full flex-col items-center justify-center gap-3" role="alert">
        <div className="text-[15px] font-semibold tracking-tight">Can't reach the Glossarion engine</div>
        <div className="max-w-md text-center text-[13px] text-muted">{error}</div>
        <div className="flex items-center gap-2">
          <button onClick={() => void init()} className="rounded-[7px] bg-accent px-4 py-1.5 text-[13px] font-medium text-[var(--accent-fg)]">Retry</button>
          {(getRemoteConfig().enabled || getRemoteConfig().url) && (
            <button
              onClick={() => { clearRemoteConfig(); void init(); }}
              className="rounded-[7px] border border-hairline px-4 py-1.5 text-[13px] font-medium text-fg hover:bg-[var(--hairline)]"
            >
              Use the built-in engine
            </button>
          )}
        </div>
      </div>
    );
  }

  if (workspace === "settings") {
    return (
      <>
        <SettingsWorkspace
          onBack={() => setWorkspace(lastWorkspace)}
          theme={theme}
          onToggleTheme={toggleTheme}
        />
        <CommandPalette />
        <DependencyWelcome />
        <VideoQuestions />
        <DownloadConfirm />
      </>
    );
  }

  const isJobRunning = !!currentJob && ["queued", "running", "waiting", "stopping"].includes(currentJob.state);
  const doneCh = currentJob?.progress?.completed ?? 0;
  const totCh = currentJob?.progress?.total ?? 0;

  return (
    <div className="flex h-full">
      <aside
        className={`flex w-[216px] shrink-0 flex-col border-r border-hairline bg-sidebar p-3 ${isMacTauri() ? "pt-9" : ""}`}
        data-tauri-drag-region
      >
        <div className="mb-3 flex items-center justify-between px-2 pt-1" data-tauri-drag-region>
          <span className="text-[15px] font-semibold tracking-[-0.025em] text-fg" data-tauri-drag-region>
            Glossarion Rust
          </span>
          <button
            aria-label="Command Palette"
            onClick={() => setPaletteOpen(true)}
            className="rounded-[6px] border border-hairline bg-field px-1.5 py-0.5 text-[11px] font-medium text-muted hover:text-fg"
          >
            <span className="inline-flex items-center gap-1"><Search size={11} /> ⌘K</span>
          </button>
        </div>

        <nav className="space-y-0.5" aria-label="Workspaces">
          {WORKSPACES.map(({ id, label, Icon }) => (
            <NavButton key={id} active={workspace === id} onClick={() => setWorkspace(id)}>
              <Icon size={16} strokeWidth={1.75} />
              <span className="flex-1 truncate">{label}</span>
              {id === "translate" && isJobRunning && (
                <span className="inline-flex items-center gap-1 rounded-full bg-ok/15 px-1.5 py-0.5 font-mono text-[10px] font-semibold text-ok tabular-nums">
                  <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-ok" />
                  {totCh > 0 ? `${Math.round((doneCh / totCh) * 100)}%` : "Live"}
                </span>
              )}
            </NavButton>
          ))}
        </nav>

        <div className="mt-auto space-y-0.5 border-t border-hairline pt-2.5">
          <NavButton active={workspace === "progress"} onClick={() => setWorkspace("progress")}>
            <Activity size={16} strokeWidth={1.75} className={isJobRunning ? "text-ok" : undefined} />
            <span className="flex-1 truncate">Progress</span>
            {isJobRunning && totCh > 0 && (
              <span className="rounded bg-ok/15 px-1.5 py-0.5 font-mono text-[10.5px] text-ok tabular-nums">
                {doneCh}/{totCh}
              </span>
            )}
          </NavButton>
          <NavButton active={false} onClick={() => { setWorkspace("settings"); setCategory("network", "Keys & Endpoints"); }}>
            <KeyRound size={16} strokeWidth={1.75} /> Key Pools
          </NavButton>
          <NavButton active={false} onClick={() => setPaletteOpen(true)}>
            <User size={16} strokeWidth={1.75} />
            <span className="truncate">Profiles{activeProfile ? `: ${activeProfile}` : ""}</span>
          </NavButton>
          <div className="flex items-center gap-1">
            <NavButton active={false} onClick={() => setWorkspace("settings")}>
              <Settings size={16} strokeWidth={1.75} /> Settings
            </NavButton>
            <button
              onClick={toggleTheme}
              title={theme === "dark" ? "Switch to light mode" : "Switch to dark mode"}
              aria-label={`Switch to ${theme === "dark" ? "light" : "dark"} theme`}
              className="flex h-8.5 w-8.5 shrink-0 items-center justify-center rounded-[8px] text-muted transition-colors hover:bg-[var(--hairline)] hover:text-fg"
            >
              {theme === "dark" ? <Sun size={15} strokeWidth={1.75} /> : <Moon size={15} strokeWidth={1.75} />}
            </button>
          </div>
        </div>
      </aside>

      <div className="flex min-w-0 flex-1 flex-col">
        <UpdateBanner onOpen={() => { useUpdates.getState().setAboutOpen(true); setWorkspace("settings"); }} />
        <div className="min-h-0 flex-1">
          {workspace === "translate" ? (
            <TranslateWorkspace />
          ) : workspace === "library" ? (
            <LibraryWorkspace />
          ) : workspace === "glossary" ? (
            <GlossaryWorkspace />
          ) : workspace === "qa" ? (
            <QAWorkspace />
          ) : workspace === "epub" ? (
            <EpubStudioWorkspace />
          ) : workspace === "manga" ? (
            <MangaWorkspace />
          ) : (
            <ProgressWorkspace />
          )}
        </div>

        {/* Clean in-app live status bar when a job runs while viewing another tab */}
        {isJobRunning && workspace !== "translate" && (
          <div className="flex items-center justify-between border-t border-hairline bg-card px-5 py-2 text-[12.5px]">
            <span className="flex items-center gap-2 font-medium text-fg tabular-nums">
              <span className="h-2 w-2 rounded-full bg-ok" />
              <span>{currentJob?.phase || "Translating"}</span>
              {totCh > 0 && <span className="text-muted">· Chapter {doneCh} / {totCh}</span>}
            </span>
            <button
              onClick={() => setWorkspace("translate")}
              className="rounded-[6px] bg-accent-soft px-2.5 py-1 text-[12px] font-medium text-accent hover:bg-accent hover:text-white"
            >
              View Live Activity
            </button>
          </div>
        )}
      </div>

      <CommandPalette />
      <DependencyWelcome />
      <VideoQuestions />
      <DownloadConfirm />
      <GlossaryNamesDialogHost />
    </div>
  );
}
