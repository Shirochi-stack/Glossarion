// Platform adapter: the same UI runs inside Tauri (the engine runs in-process in the shell)
// and in a plain browser tab against an engine server that is already running (`?sidecar=<url>&token=<token>`).

export interface Connection {
  baseUrl: string;
  token: string;
  remote?: boolean;
}

export interface RemoteConfig {
  enabled: boolean;
  url: string;
  token: string;
}

const REMOTE_ENABLED_KEY = "gl-remote-enabled";
const REMOTE_URL_KEY = "gl-remote-url";
const REMOTE_TOKEN_KEY = "gl-remote-token";

export function getRemoteConfig(): RemoteConfig {
  if (typeof localStorage === "undefined") {
    return { enabled: false, url: "", token: "" };
  }
  return {
    enabled: localStorage.getItem(REMOTE_ENABLED_KEY) === "1",
    url: localStorage.getItem(REMOTE_URL_KEY) ?? "",
    token: localStorage.getItem(REMOTE_TOKEN_KEY) ?? "",
  };
}

/** Forget a stored remote engine (URL, token, switch): the app then uses its built-in engine. */
export function clearRemoteConfig(): void {
  if (typeof localStorage === "undefined") return;
  for (const key of [REMOTE_ENABLED_KEY, REMOTE_URL_KEY, REMOTE_TOKEN_KEY]) localStorage.removeItem(key);
}

export function setRemoteConfig(cfg: RemoteConfig): void {
  if (typeof localStorage === "undefined") return;
  localStorage.setItem(REMOTE_ENABLED_KEY, cfg.enabled ? "1" : "0");
  localStorage.setItem(REMOTE_URL_KEY, cfg.url.trim().replace(/\/$/, ""));
  localStorage.setItem(REMOTE_TOKEN_KEY, cfg.token.trim());
}

type TauriWindow = Window & { __TAURI_INTERNALS__?: unknown };

export const isTauri = (): boolean =>
  typeof window !== "undefined" && "__TAURI_INTERNALS__" in (window as TauriWindow);

export const isMac = (): boolean =>
  typeof navigator !== "undefined" && /Mac|iPhone|iPad/i.test(navigator.platform || navigator.userAgent);

export const isMacTauri = (): boolean => isTauri() && isMac();

/**
 * Remote mode is off in the desktop app: its CSP only lets the webview reach 127.0.0.1, so a
 * remote URL could never connect and every launch would stop at "Can't reach the engine".
 * Browser-tab development (`npm run dev` against `glossarion-server`) keeps it.
 */
export const remoteModeAvailable = (): boolean => !isTauri();

export async function getConnection(): Promise<Connection> {
  if (!remoteModeAvailable()) clearRemoteConfig();
  const remote = getRemoteConfig();
  if (remoteModeAvailable() && remote.enabled && remote.url) {
    return {
      baseUrl: remote.url.replace(/\/$/, ""),
      token: remote.token,
      remote: true,
    };
  }
  if (isTauri()) {
    const { invoke } = await import("@tauri-apps/api/core");
    const info = await invoke<{ port: number; token: string }>("get_sidecar_connection");
    return { baseUrl: `http://127.0.0.1:${info.port}`, token: info.token, remote: false };
  }
  const params = new URLSearchParams(window.location.search);
  const env = import.meta.env as Record<string, string | undefined>;
  const baseUrl =
    params.get("sidecar") ?? env.VITE_SIDECAR_URL ?? localStorage.getItem("gl-sidecar") ?? "http://127.0.0.1:8765";
  const token = params.get("token") ?? env.VITE_SIDECAR_TOKEN ?? localStorage.getItem("gl-token") ?? "dev";
  return { baseUrl: baseUrl.replace(/\/$/, ""), token, remote: false };
}

/** The video and audio files a run takes (engine `video_media.rs`): their subtitles or their speech are translated. */
export const VIDEO_AUDIO_EXTENSIONS = [
  "mp4", "mkv", "webm", "mov", "avi", "m4v", "ts", "m2ts", "mpg", "mpeg", "wmv", "flv", "ogv", "3gp", "mp3",
  "wav", "m4a", "flac", "ogg", "opus", "aac", "mka", "wma",
];

export const isVideoOrAudio = (path: string): boolean =>
  VIDEO_AUDIO_EXTENSIONS.includes(path.slice(path.lastIndexOf(".") + 1).toLowerCase());

export async function pickFiles(): Promise<string[]> {
  if (!isTauri()) return [];
  try {
    const { open } = await import("@tauri-apps/plugin-dialog");
    const picked = await open({
      multiple: true,
      filters: [
        { name: "Books & Glossaries", extensions: ["epub", "pdf", "txt", "md", "html", "htm", "xhtml", "zip", "cbz", "srt", "vtt", "ass", "ssa", "sbv", "lrc", "sdlxliff", "csv", "json"] },
        { name: "Video & Audio", extensions: VIDEO_AUDIO_EXTENSIONS },
        // single pictures (engine image_job.rs): each file is translated as one request
        { name: "Images", extensions: ["png", "jpg", "jpeg", "gif", "bmp", "webp", "tif", "tiff", "svg", "ico", "heic", "heif", "avif", "jxl"] },
        { name: "RPG Maker MV / MZ game", extensions: ["exe"] },
      ],
    });
    return picked ? ([] as string[]).concat(picked) : [];
  } catch {
    return [];
  }
}

/** Native open dialog for files or folders with your own filters; [] when cancelled or outside Tauri. */
export async function pickPaths(options: {
  directory?: boolean;
  multiple?: boolean;
  title?: string;
  filters?: Array<{ name: string; extensions: string[] }>;
  /** The folder the dialog starts in. */
  defaultPath?: string;
}): Promise<string[]> {
  if (!isTauri()) return [];
  try {
    const { open } = await import("@tauri-apps/plugin-dialog");
    const picked = await open({
      directory: options.directory ?? false,
      multiple: options.multiple ?? false,
      title: options.title,
      filters: options.directory ? undefined : options.filters,
      ...(options.defaultPath ? { defaultPath: options.defaultPath } : {}),
    });
    return picked ? ([] as string[]).concat(picked) : [];
  } catch {
    return [];
  }
}

/** Native save dialog: the chosen path, null when cancelled or outside Tauri. A dialog that cannot open throws. */
export async function pickSavePath(options: {
  title?: string;
  defaultPath?: string;
  filters?: Array<{ name: string; extensions: string[] }>;
}): Promise<string | null> {
  if (!isTauri()) return null;
  const { save } = await import("@tauri-apps/plugin-dialog");
  return save(options);
}

export async function pickGlossaryFile(): Promise<string | null> {
  if (!isTauri()) return null;
  try {
    const { open } = await import("@tauri-apps/plugin-dialog");
    const picked = await open({
      multiple: false,
      filters: [{ name: "Glossary Files", extensions: ["csv", "json"] }],
    });
    if (!picked) return null;
    return Array.isArray(picked) ? picked[0] ?? null : picked;
  } catch {
    return null;
  }
}

export async function toggleFloatingPill(show?: boolean): Promise<boolean> {
  if (!isTauri()) return false;
  try {
    const { invoke } = await import("@tauri-apps/api/core");
    return await invoke<boolean>("toggle_floating_pill", { show });
  } catch {
    return false;
  }
}

export async function updateTrayStatus(text: string): Promise<void> {
  if (!isTauri()) return;
  try {
    const { invoke } = await import("@tauri-apps/api/core");
    await invoke("update_tray_status", { text });
  } catch {
    /* ignore */
  }
}

export async function notifyOS(title: string, body: string): Promise<void> {
  if (isTauri()) {
    try {
      const { isPermissionGranted, requestPermission, sendNotification } = await import("@tauri-apps/plugin-notification");
      let granted = await isPermissionGranted();
      if (!granted) granted = (await requestPermission()) === "granted";
      if (granted) sendNotification({ title, body });
      return;
    } catch {
      /* fallback */
    }
  }
  if (typeof Notification !== "undefined" && Notification.permission === "granted") {
    new Notification(title, { body });
  }
}

export async function subscribeMenuActions(cb: (action: string) => void): Promise<() => void> {
  if (!isTauri()) return () => {};
  try {
    const { listen } = await import("@tauri-apps/api/event");
    return await listen<string>("gl-menu-action", (e) => cb(e.payload));
  } catch {
    return () => {};
  }
}

/** Native (Tauri) file drops. `position` is where the drop happened, in physical pixels. */
export async function subscribeNativeFileDrop(
  cb: (paths: string[], position?: { x: number; y: number }) => void,
): Promise<() => void> {
  if (!isTauri()) return () => {};
  try {
    const { getCurrentWebview } = await import("@tauri-apps/api/webview");
    return await getCurrentWebview().onDragDropEvent((event) => {
      if (event.payload.type === "drop" && event.payload.paths?.length) {
        const pos = event.payload.position;
        cb(event.payload.paths, pos ? { x: pos.x, y: pos.y } : undefined);
      }
    });
  } catch {
    return () => {};
  }
}

export async function revealPath(path: string): Promise<void> {
  if (!isTauri() || !path) return;
  try {
    const { invoke } = await import("@tauri-apps/api/core");
    await invoke("reveal_path", { path });
  } catch {
    /* ignore */
  }
}

export async function openFile(path: string): Promise<void> {
  if (!isTauri() || !path) return;
  try {
    const { invoke } = await import("@tauri-apps/api/core");
    await invoke("open_file", { path });
  } catch {
    /* ignore */
  }
}

export async function setMinimizeToTray(enabled: boolean): Promise<void> {
  if (!isTauri()) return;
  try {
    const { invoke } = await import("@tauri-apps/api/core");
    await invoke("set_minimize_to_tray", { enabled });
  } catch {
    /* ignore */
  }
}

/** "Show CMD" (`show_cmd`): open / hide the console window of the Windows build (Glossarion's
 *  console_window). Off unless the user turned it on. */
export function showCmdEnabled(config: Record<string, unknown>): boolean {
  return config.show_cmd === true;
}

export async function setShowCmd(enabled: boolean): Promise<void> {
  if (!isTauri()) return;
  try {
    const { invoke } = await import("@tauri-apps/api/core");
    await invoke("set_show_cmd", { enabled });
  } catch {
    /* ignore */
  }
}