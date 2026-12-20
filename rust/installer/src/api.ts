// The Tauri commands and events of Glossarion Setup (src-tauri/src/lib.rs). Outside the Tauri window (a plain
// browser, for screenshots and design work) a built-in sample stands in, so every screen can be opened.
import { invoke } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";

export type AppId = "pyside6" | "flet" | "rust";

export interface ExistingInstall {
  app: AppId;
  folder: string;
  version: string;
  packages: string[];
  exe_exists: boolean;
}

export interface SetupInfo {
  version: string;
  base: string;
  gpu_name: string | null;
  existing: ExistingInstall[];
  uninstall_folder: string | null;
  test_source: boolean;
  windows: boolean;
  /** the system Setup runs on: shortcut choices and folder words differ */
  os: Os;
}

export type Os = "windows" | "macos" | "linux";

export interface AppChoice {
  id: AppId;
  title: string;
  available: boolean;
  reason: string;
  version: string;
  tag: string;
  file: string;
  size: number;
  size_text: string;
  default_folder: string;
}

export interface PackageChoice {
  id: string;
  title: string;
  purpose: string;
  group: "mandatory" | "recommended" | "optional";
  size: number;
  size_text: string;
  approx: boolean;
  ticked: boolean;
  locked: boolean;
  needs_any: string[];
  replaces: string[];
  items: { name: string; size: number }[];
  installed: boolean;
  note: string;
  /** Another build of that package (`gpu` of `pytorch`): one entry with a CPU / GPU choice. */
  variant_of?: string;
}

export interface PackageList {
  app: AppId;
  app_size: number;
  packages: PackageChoice[];
  groups: [string, string][];
  gpu_name: string | null;
  note: string;
}

export interface Resolution {
  ids: string[];
  notes: string[];
  total: number;
  total_text: string;
}

export interface FolderCheck {
  ok: boolean;
  kind: "new" | "same_app" | "other_app" | "not_empty" | "bad";
  message: string;
}

export interface StartRequest {
  app: AppId;
  folder: string;
  packages: string[];
  desktop_shortcut: boolean;
  start_menu_shortcut: boolean;
  packages_only: boolean;
}

export interface Progress {
  stage: "release" | "download" | "verify" | "extract" | "packages" | "shortcuts" | "done";
  step: number;
  steps: number;
  title: string;
  file: string;
  done: number;
  total: number;
  speed: number;
  note: string;
  retrying: boolean;
}

export interface InstallDone {
  app: AppId;
  folder: string;
  exe: string;
  version: string;
  tag: string;
  packages: string[];
  shortcuts: string[];
  warnings: string[];
  restart_note: string;
}

export interface Finished {
  ok: boolean;
  cancelled: boolean;
  error: string | null;
  done: InstallDone | null;
}

export interface UninstallPreview {
  folder: string;
  files: number;
  bytes: number;
  app: AppId | null;
  shortcuts: string[];
}

export interface UninstallOutcome {
  removed_folder: boolean;
  self_exe_left: string | null;
  warnings: string[];
}

export interface Api {
  setupInfo(): Promise<SetupInfo>;
  listApps(): Promise<AppChoice[]>;
  listPackages(app: AppId, installed?: string[]): Promise<PackageList>;
  resolveSelection(app: AppId, chosen: string[], installed?: string[]): Promise<Resolution>;
  defaultFolder(app: AppId): Promise<string>;
  checkFolder(app: AppId, path: string): Promise<FolderCheck>;
  startInstall(request: StartRequest): Promise<void>;
  cancelInstall(): Promise<void>;
  launchApp(folder: string): Promise<void>;
  openFolder(folder: string): Promise<void>;
  uninstallPreview(folder: string): Promise<UninstallPreview>;
  runUninstall(folder: string): Promise<UninstallOutcome>;
  exitApp(): Promise<void>;
  pickFolder(current: string): Promise<string | null>;
  onProgress(handler: (p: Progress) => void): Promise<() => void>;
  onFinished(handler: (f: Finished) => void): Promise<() => void>;
}

export function isTauri(): boolean {
  return typeof window !== "undefined" && "__TAURI_INTERNALS__" in window;
}

/** "9.5 MB", "1.2 GB": the engine's `format_size`, for sizes the screen computes itself. */
export function formatSize(bytes: number): string {
  const value = Math.max(0, bytes || 0);
  for (const [unit, step] of [["GB", 1024 ** 3], ["MB", 1024 ** 2], ["KB", 1024]] as const) {
    if (value >= step) {
      const scaled = value / step;
      return scaled < 10 ? `${scaled.toFixed(1)} ${unit}` : `${Math.round(scaled)} ${unit}`;
    }
  }
  return `${Math.round(value)} B`;
}

const tauriApi: Api = {
  setupInfo: () => invoke("setup_info"),
  listApps: () => invoke("list_apps"),
  listPackages: (app, installed) => invoke("list_packages", { app, installed: installed ?? null }),
  resolveSelection: (app, chosen, installed) => invoke("resolve_selection", { app, chosen, installed: installed ?? null }),
  defaultFolder: (app) => invoke("default_folder", { app }),
  checkFolder: (app, path) => invoke("check_folder", { app, path }),
  startInstall: (request) => invoke("start_install", { request }),
  cancelInstall: () => invoke("cancel_install"),
  launchApp: (folder) => invoke("launch_app", { folder }),
  openFolder: (folder) => invoke("open_folder", { folder }),
  uninstallPreview: (folder) => invoke("uninstall_preview", { folder }),
  runUninstall: (folder) => invoke("run_uninstall", { folder }),
  exitApp: () => invoke("exit_app"),
  pickFolder: async (current) => {
    const { open } = await import("@tauri-apps/plugin-dialog");
    const picked = await open({ directory: true, multiple: false, defaultPath: current || undefined });
    return typeof picked === "string" ? picked : null;
  },
  onProgress: (handler) => listen<Progress>("setup://progress", (e) => handler(e.payload)),
  onFinished: (handler) => listen<Finished>("setup://finished", (e) => handler(e.payload)),
};

let current: Api | null = null;

/** The API the screens use: Tauri's commands, or the sample outside Tauri. Tests call `setApi`. */
export async function getApi(): Promise<Api> {
  if (current) return current;
  if (isTauri()) {
    current = tauriApi;
  } else {
    current = (await import("./sampleApi")).sampleApi;
  }
  return current;
}

export function setApi(api: Api | null): void {
  current = api;
}
