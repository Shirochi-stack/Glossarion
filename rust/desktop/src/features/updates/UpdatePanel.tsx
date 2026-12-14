// About & Updates: the app version (Glossarion's, from src/app_version.py) and the in-app updater.
// The Rust side (src-tauri/src/updater.rs + engine/crates/glossarion-update) picks this platform's
// R_Glossarion_Rust_v<ver>[_hotfixN] file from the GitHub releases, downloads it with progress,
// checks its size and SHA-256 and installs it.
import { useEffect } from "react";
import { create } from "zustand";
import { Download, RefreshCw, RotateCcw, X } from "lucide-react";
import { Api } from "../../lib/api";
import { getConnection, isTauri } from "../../lib/platform";

export interface AppInfo {
  version: string;
  hotfix: number;
  platform: "windows" | "macos" | "linux" | null;
  identifier: string;
  data_dir: string;
}

export interface UpdateInfo {
  version: string;
  hotfix: number;
  tag: string;
  title: string;
  notes: string;
  html_url: string;
  published_at: string;
  asset_name: string;
  download_url: string;
  size: number;
  sha256: string | null;
}

type Status =
  | "idle" | "checking" | "none" | "available" | "downloading" | "downloaded"
  | "installing" | "restart" | "opened" | "error";

interface UpdatesStore {
  appInfo: AppInfo | null;
  status: Status;
  info: UpdateInfo | null;
  progress: { downloaded: number; total: number };
  message: string;
  aboutOpen: boolean;
  bannerDismissed: boolean;
  setAboutOpen: (open: boolean) => void;
  dismissBanner: () => void;
  loadAppInfo: () => Promise<void>;
  check: () => Promise<void>;
  downloadAndInstall: () => Promise<void>;
  restart: () => Promise<void>;
}

const LAST_CHECK_KEY = "gl-update-last-check";
/** update_core._check_cache_duration: a startup check is skipped within 30 minutes of the last one. */
export const CHECK_CACHE_SECS = 1800;

/** The last check (epoch seconds): Glossarion's `last_update_check_time`, else this window's own record. */
export function lastUpdateCheckSecs(config: Record<string, unknown>, storedMs: number): number {
  const saved = Number(config.last_update_check_time ?? 0);
  return Math.max(Number.isFinite(saved) ? saved : 0, storedMs > 0 ? storedMs / 1000 : 0);
}

/** `time.time() - last_update_check_time < 1800`: too soon for another automatic check. */
export function checkedRecently(config: Record<string, unknown>, storedMs: number, nowMs: number): boolean {
  return nowMs / 1000 - lastUpdateCheckSecs(config, storedMs) < CHECK_CACHE_SECS;
}

/** _save_last_check_time: every performed check is recorded in `last_update_check_time`. */
async function recordCheckTime(): Promise<void> {
  try { localStorage.setItem(LAST_CHECK_KEY, String(Date.now())); } catch { /* private mode */ }
  try {
    const api = new Api(await getConnection());
    await api.patch({ last_update_check_time: Date.now() / 1000 });
  } catch { /* not worth surfacing */ }
}

async function invokeCmd<T>(cmd: string, args?: Record<string, unknown>): Promise<T> {
  const { invoke } = await import("@tauri-apps/api/core");
  return invoke<T>(cmd, args);
}

function errText(err: unknown): string {
  return err instanceof Error ? err.message : String(err);
}

export const useUpdates = create<UpdatesStore>((set, get) => ({
  appInfo: null,
  status: "idle",
  info: null,
  progress: { downloaded: 0, total: 0 },
  message: "",
  aboutOpen: false,
  bannerDismissed: false,
  setAboutOpen: (open) => set({ aboutOpen: open }),
  dismissBanner: () => set({ bannerDismissed: true }),

  async loadAppInfo() {
    if (!isTauri() || get().appInfo) return;
    try {
      set({ appInfo: await invokeCmd<AppInfo>("app_info") });
    } catch { /* not fatal */ }
  },

  async check() {
    if (!isTauri()) return;
    const busy: Status[] = ["checking", "downloading", "installing"];
    if (busy.includes(get().status)) return;
    set({ status: "checking", message: "" });
    try {
      const info = await invokeCmd<UpdateInfo | null>("check_for_updates");
      void recordCheckTime();
      set(info ? { status: "available", info, bannerDismissed: false } : { status: "none", info: null });
    } catch (err) {
      set({ status: "error", message: errText(err) });
    }
  },

  async downloadAndInstall() {
    const { info } = get();
    if (!info) return;
    set({ status: "downloading", message: "", progress: { downloaded: 0, total: info.size } });
    let unlisten = () => {};
    try {
      const { listen } = await import("@tauri-apps/api/event");
      unlisten = await listen<{ downloaded: number; total: number }>("gl-update-progress", (e) => {
        set({ progress: e.payload });
      });
      await invokeCmd<string>("download_update", { info });
      set({ status: "installing" });
      const outcome = await invokeCmd<{ action: "restart" | "opened"; message: string }>("install_update");
      set({ status: outcome.action === "restart" ? "restart" : "opened", message: outcome.message });
    } catch (err) {
      set({ status: "error", message: errText(err) });
    } finally {
      unlisten();
    }
  },

  async restart() {
    try {
      await invokeCmd("restart_after_update");
    } catch (err) {
      set({ status: "error", message: errText(err) });
    }
  },
}));

/** Check on start unless the last check was under 30 minutes ago (the Settings button checks any time). Honors "Check on Startup"
 *  (`auto_update_check`, on by default) and records `last_update_check_time` like Glossarion does. */
export async function runStartupUpdateCheck(): Promise<void> {
  if (!isTauri()) return;
  let config: Record<string, unknown> = {};
  try {
    const api = new Api(await getConnection());
    config = (await api.config()).config;
    if (shouldSkipStartupCheck(config)) return;
  } catch { /* engine not reachable yet: fall back to the default (check) */ }
  let stored = 0;
  try { stored = Number(localStorage.getItem(LAST_CHECK_KEY) ?? 0) || 0; } catch { /* private mode */ }
  if (checkedRecently(config, stored, Date.now())) return;
  await useUpdates.getState().check();
}

/** `auto_update_check` is on unless the user turned it off. */
export function shouldSkipStartupCheck(config: Record<string, unknown>): boolean {
  return config.auto_update_check === false;
}

function formatBytes(n: number): string {
  if (!n) return "0 MB";
  return `${(n / (1024 * 1024)).toFixed(1)} MB`;
}

function versionLabel(version: string, hotfix: number): string {
  return hotfix > 0 ? `${version} (hotfix ${hotfix})` : version;
}

/** A thin bar above the workspaces when a newer version is out. */
export function UpdateBanner({ onOpen }: { onOpen: () => void }) {
  const { status, info, bannerDismissed, dismissBanner, loadAppInfo } = useUpdates();
  useEffect(() => {
    void loadAppInfo();
    void runStartupUpdateCheck();
  }, [loadAppInfo]);
  if (!info || bannerDismissed || !["available", "downloading", "installing", "restart"].includes(status)) return null;
  return (
    <div className="flex items-center justify-between gap-3 border-b border-hairline bg-accent-soft px-5 py-1.5 text-[12.5px]" role="status">
      <span className="font-medium text-fg">
        Glossarion Rust {versionLabel(info.version, info.hotfix)} is available.
      </span>
      <span className="flex items-center gap-1.5">
        <button
          onClick={onOpen}
          className="rounded-[6px] bg-accent px-2.5 py-0.5 text-[12px] font-medium text-[var(--accent-fg)] hover:opacity-95"
        >
          View update
        </button>
        <button aria-label="Dismiss" onClick={dismissBanner} className="rounded-[6px] p-1 text-muted hover:text-fg">
          <X size={13} />
        </button>
      </span>
    </div>
  );
}

/** Settings › About & Updates. */
export function AboutPanel() {
  const { appInfo, status, info, progress, message, loadAppInfo, check, downloadAndInstall, restart } = useUpdates();
  useEffect(() => { void loadAppInfo(); }, [loadAppInfo]);

  const btn = "inline-flex items-center gap-1.5 rounded-[8px] border border-hairline bg-field px-3 py-1.5 text-[12.5px] font-medium text-fg hover:bg-card-hover disabled:opacity-40";
  const primary = "inline-flex items-center gap-1.5 rounded-[8px] bg-accent px-3 py-1.5 text-[12.5px] font-medium text-[var(--accent-fg)] hover:opacity-95 disabled:opacity-40";
  const pct = progress.total > 0 ? Math.min(100, Math.round((progress.downloaded / progress.total) * 100)) : 0;
  const busy = status === "checking" || status === "downloading" || status === "installing";

  return (
    <div className="space-y-4">
      <section className="surface-card rounded-[12px] px-5 py-4">
        <div className="text-[15px] font-semibold tracking-[-0.01em] text-fg">Glossarion Rust (experimental)</div>
        <div className="mt-1 text-[13px] text-muted" data-testid="app-version">
          Version {appInfo ? versionLabel(appInfo.version, appInfo.hotfix) : isTauri() ? "…" : "(browser preview)"}
        </div>
        {appInfo?.data_dir && (
          <div className="mt-1 break-all text-[12px] text-muted">Data folder: {appInfo.data_dir}</div>
        )}
        <div className="mt-1 text-[12px] text-muted">Licensed under the GNU AGPL v3.</div>
      </section>

      <section className="surface-card rounded-[12px] px-5 py-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="min-w-0 flex-1">
            <div className="text-[13.5px] font-medium text-fg">Updates</div>
            <div className="mt-0.5 text-[12.5px] text-muted" role="status">
              {!isTauri() ? "Updates install in the desktop app."
                : status === "checking" ? "Checking GitHub releases…"
                : status === "none" ? "You have the newest version."
                : status === "available" && info ? `Glossarion Rust ${versionLabel(info.version, info.hotfix)} is available (${formatBytes(info.size)}).`
                : status === "downloading" ? `Downloading… ${formatBytes(progress.downloaded)} of ${formatBytes(progress.total)}`
                : status === "installing" ? "Installing…"
                : status === "error" ? <span className="text-danger">{message}</span>
                : message || "Checks once a day when the app starts."}
            </div>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <button type="button" className={btn} disabled={!isTauri() || busy} onClick={() => void check()}>
              <RefreshCw size={13} className={status === "checking" ? "animate-spin" : undefined} /> Check for updates
            </button>
            {info && (status === "available" || status === "error") && (
              <button type="button" className={primary} onClick={() => void downloadAndInstall()}>
                <Download size={13} /> Download and install
              </button>
            )}
            {status === "restart" && (
              <button type="button" className={primary} onClick={() => void restart()}>
                <RotateCcw size={13} /> Restart now
              </button>
            )}
          </div>
        </div>
        {status === "downloading" && (
          <div className="mt-3 h-1.5 w-full overflow-hidden rounded-full bg-[var(--hairline)]" role="progressbar" aria-valuenow={pct} aria-valuemin={0} aria-valuemax={100}>
            <div className="h-full bg-accent transition-[width]" style={{ width: `${pct}%` }} />
          </div>
        )}
        {(status === "restart" || status === "opened") && message && (
          <div className="mt-2 text-[12.5px] font-medium text-ok">{message}</div>
        )}
        {info && status !== "none" && (
          <div className="mt-3 border-t border-hairline pt-3">
            <div className="text-[12.5px] font-medium text-fg">
              {info.title} · {info.asset_name}
            </div>
            {info.notes.trim() && (
              <pre className="mt-2 max-h-[320px] overflow-auto whitespace-pre-wrap break-words font-sans text-[12.5px] leading-relaxed text-muted">
                {info.notes}
              </pre>
            )}
          </div>
        )}
      </section>
    </div>
  );
}
