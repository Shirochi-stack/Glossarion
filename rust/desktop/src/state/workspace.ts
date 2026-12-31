import { create } from "zustand";
import {
  Api,
  isVideoQuestion,
  type BookCard,
  type GlossarySummary,
  type JobInfo,
  type ModelItem,
  type ProfileItem,
  type ProviderSummary,
  type RouteReadiness,
} from "../lib/api";
import { routeNativeDrop } from "../lib/dropTargets";
import { EtaTracker, formatEta } from "../lib/eta";
import { getConnection, notifyOS, pickFiles, subscribeNativeFileDrop, updateTrayStatus } from "../lib/platform";
import { useSettings } from "./settings";

export type WorkspaceId = "translate" | "library" | "glossary" | "manga" | "qa" | "epub" | "progress" | "settings";

export interface LogLine {
  id?: number;
  seq: number;
  ts: number;
  job_id?: string | null;
  book_id?: string | null;
  stage?: string;
  level?: string;
  category?: string;
  text: string;
  detail?: unknown;
}

export interface LiveStreamState {
  chapterKey: string;
  content: string;
  thinking: string;
  active: boolean;
}

export interface ApiWatchdog {
  in_flight: number;
  backlog: number;
  waiting: number;
  last_model?: string | null;
  last_context?: string | null;
}

interface WorkspaceStore {
  api: Api | null;
  workspace: WorkspaceId;
  lastWorkspace: WorkspaceId;
  books: BookCard[];
  activeBookPath: string;
  epubBookPath: string;
  /** The chapter the EPUB Studio shall open (a progress key); "" once it is shown. */
  epubChapterKey: string;
  progressBookPath: string;
  models: string[];
  modelItems: ModelItem[];
  providers: ProviderSummary[];
  routeReadiness: RouteReadiness | null;
  polledTotal: number;
  lastPollTs: number | null;
  cacheTtlSecs: number;
  pollingModels: boolean;
  pollSummary: string;
  profiles: string[];
  profileItems: ProfileItem[];
  activeProfile: string;
  promptText: string;
  glossaryProfiles: string[];
  glossaryProfileItems: ProfileItem[];
  glossaryBucket: "balanced_full" | "minimal";
  activeGlossaryProfile: string;
  glossaryPromptText: string;
  glossary: GlossarySummary | null;
  currentJob: JobInfo | null;
  history: JobInfo[];
  logs: LogLine[];
  logsTotal: number;
  logsHasMore: boolean;
  loadingMoreLogs: boolean;
  liveStream: LiveStreamState;
  apiState: ApiWatchdog;
  paletteOpen: boolean;
  pillVisible: boolean;
  logsExpanded: boolean;
  etaText: string;
  glossaryVersion: number;
  progressVersion: number;
  wsConnected: boolean;

  setWorkspace: (id: WorkspaceId) => void;
  setPaletteOpen: (open: boolean) => void;
  setPillVisible: (visible: boolean) => void;
  setLogsExpanded: (expanded: boolean) => void;
  selectBook: (book: BookCard) => void;
  openBookInEpubStudio: (book: BookCard) => void;
  openChapterInEpubStudio: (folder: string, key: string) => void;
  openBookInProgress: (book: BookCard) => void;
  syncGlossaryForActiveBook: () => Promise<void>;
  attachManualGlossary: (path: string) => Promise<void>;
  deleteBook: (bookId: string) => Promise<void>;
  initWorkspace: (api?: Api) => Promise<void>;
  loadEarlierLogs: () => Promise<void>;
  refreshLibrary: () => Promise<void>;
  refreshModels: () => Promise<void>;
  pollModels: (provider?: string, apiKey?: string) => Promise<void>;
  addCustomModel: (name: string) => Promise<void>;
  restoreModels: () => Promise<void>;
  refreshProfiles: () => Promise<void>;
  switchProfile: (name: string) => Promise<void>;
  switchGlossaryProfile: (name: string, bucket?: string) => Promise<void>;
  saveGlossaryProfile: (name: string, content: string, bucket?: string, sourceName?: string) => Promise<void>;
  deleteGlossaryProfile: (name: string, bucket?: string) => Promise<void>;
  saveProfile: (name: string, content: string, sourceName?: string) => Promise<void>;
  deleteProfile: (name: string) => Promise<void>;
  updatePrompt: (text: string) => void;
  importPickedFiles: () => Promise<void>;
  importPathsDirect: (paths: string[]) => Promise<void>;
  importDroppedFiles: (files: FileList) => Promise<void>;
  runJob: (
    kind:
      | "translate"
      | "refine"
      | "retranslate"
      | "glossary"
      | "qa"
      | "compile"
      | "manga"
      | "metadata"
      | "translate_headers"
      | "async_batch"
      | "rpgmaker"
      | "interactive_images"
      | "review",
    inputs?: string[],
    params?: Record<string, unknown>,
  ) => Promise<void>;
  stopJob: (force?: boolean) => Promise<void>;
  answerQuestion: (answer: unknown) => Promise<void>;
  clearLogs: () => Promise<void>;
}

let ws: WebSocket | null = null;
let reconnectTimer: ReturnType<typeof setTimeout> | null = null;
let pollSummaryTimer: ReturnType<typeof setTimeout> | null = null;
let unsubDrop: (() => void) | null = null;
let lastSeq = 0;
let serverBootId = "";
const etaTracker = new EtaTracker(12);

// Coalesce high-frequency stream_delta and replayed WS log frames into at most one React state
// commit per frame (~40-60fps) so bursts/replays never look like high-speed playback flicker.
let streamDeltaTimer: ReturnType<typeof setTimeout> | null = null;
let pendingStreamDeltas: Array<{ chapterKey: string; deltaType: string; text: string; reset: boolean }> = [];
let logFlushTimer: ReturnType<typeof setTimeout> | null = null;
let pendingLogLines: LogLine[] = [];

function normalizeModels(raw: ModelItem[] | string[] | undefined): ModelItem[] {
  if (!Array.isArray(raw)) return [];
  return raw.map((m) =>
    typeof m === "string"
      ? { id: m, provider: "other", polled: false, custom: false }
      : m,
  );
}

type WsFrame = {
  seq?: number;
  kind: string;
  ts?: number;
  replayed?: boolean;
  boot_id?: string;
  latest_seq?: number;
  data?: Record<string, unknown>;
};

function connectWs(api: Api, onFrame: (frame: WsFrame) => void, onStatus: (ok: boolean) => void) {
  if (reconnectTimer) {
    clearTimeout(reconnectTimer);
    reconnectTimer = null;
  }
  if (ws) {
    const prev = ws;
    ws = null;
    prev.onopen = null;
    prev.onclose = null;
    prev.onmessage = null;
    prev.onerror = null;
    try { prev.close(); } catch { /* ignore */ }
  }
  const url = `${api.conn.baseUrl.replace(/^http/, "ws")}/ws/events?token=${encodeURIComponent(api.conn.token)}&since=${lastSeq}&boot_id=${encodeURIComponent(serverBootId)}`;
  let sock: WebSocket;
  try {
    sock = new WebSocket(url);
  } catch {
    onStatus(false);
    return;
  }
  ws = sock;
  sock.onopen = () => {
    if (ws !== sock) return;
    onStatus(true);
  };
  sock.onclose = () => {
    if (ws !== sock) return;
    ws = null;
    onStatus(false);
    if (reconnectTimer) clearTimeout(reconnectTimer);
    reconnectTimer = setTimeout(() => connectWs(api, onFrame, onStatus), 2500);
  };
  sock.onmessage = (ev) => {
    if (ws !== sock) return;
    try {
      const frame = JSON.parse(ev.data) as WsFrame;
      if (frame.kind === "hello") {
        if (frame.boot_id && frame.boot_id !== serverBootId) {
          serverBootId = frame.boot_id;
          lastSeq = 0;
        }
        onFrame(frame);
        return;
      }
      // Ephemeral stream_delta frames have seq=0; never drop or advance lastSeq on them.
      if (typeof frame.seq === "number" && frame.seq > 0) {
        if (frame.seq <= lastSeq) return;
        lastSeq = frame.seq;
      }
      onFrame(frame);
    } catch { /* ignore */ }
  };
}

function saved<T extends string>(key: string, fallback: T): T {
  try {
    return (localStorage.getItem(key) as T) || fallback;
  } catch {
    return fallback;
  }
}

/** The job of ✨ Expand Art style reference. */
export const EXPAND_STYLE_JOB = "interactive_images_expand_style";

/** The job of 📋 Create Reference sheet. */
export const CREATE_SHEET_JOB = "interactive_images_create_sheet";

/** The engine added the picture one of these jobs drew to the Expanded references: the shown settings follow. */
export async function adoptExpandedPicture(api: Api, kind: string) {
  const { items, settings } = await api.interactiveExpandedReferences();
  useSettings.setState((s) => ({
    config: { ...s.config, ...settings, ...(kind === EXPAND_STYLE_JOB ? { interactive_images_style_reference: "expanded" } : {}) },
  }));
  return items;
}

export const useWorkspace = create<WorkspaceStore>((set, get) => ({
  api: null,
  workspace: saved<WorkspaceId>("gl-workspace", "translate"),
  lastWorkspace: saved<WorkspaceId>("gl-last-workspace", "translate"),
  books: [],
  activeBookPath: saved("gl-active-book", ""),
  epubBookPath: saved("gl-epub-book", ""),
  epubChapterKey: "",
  progressBookPath: saved("gl-progress-book", ""),
  models: [],
  modelItems: [],
  providers: [],
  routeReadiness: null,
  polledTotal: 0,
  lastPollTs: null,
  cacheTtlSecs: 86400,
  pollingModels: false,
  pollSummary: "",
  profiles: [],
  profileItems: [],
  activeProfile: "",
  promptText: "",
  glossaryProfiles: [],
  glossaryProfileItems: [],
  glossaryBucket: "balanced_full",
  activeGlossaryProfile: "Default",
  glossaryPromptText: "",
  glossary: null,
  currentJob: null,
  history: [],
  logs: [],
  logsTotal: 0,
  logsHasMore: false,
  loadingMoreLogs: false,
  liveStream: { chapterKey: "", content: "", thinking: "", active: false },
  apiState: { in_flight: 0, backlog: 0, waiting: 0 },
  paletteOpen: false,
  pillVisible: false,
  logsExpanded: saved<string>("gl-logs-expanded", "1") !== "0",
  etaText: "",
  glossaryVersion: 0,
  progressVersion: 0,
  wsConnected: false,

  setWorkspace(id) {
    try {
      localStorage.setItem("gl-workspace", id);
      if (id !== "settings") localStorage.setItem("gl-last-workspace", id);
    } catch { /* ignore */ }
    set((s) => ({
      workspace: id,
      lastWorkspace: id === "settings" ? s.lastWorkspace : id,
    }));
  },
  setPaletteOpen: (paletteOpen) => set({ paletteOpen }),
  setPillVisible: (pillVisible) => set({ pillVisible }),
  setLogsExpanded(logsExpanded) {
    try {
      localStorage.setItem("gl-logs-expanded", logsExpanded ? "1" : "0");
    } catch { /* ignore */ }
    set({ logsExpanded });
  },

  async deleteBook(bookId) {
    const { api } = get();
    if (!api) return;
    const res = await api.deleteBook(bookId);
    set((s) => {
      const stillExists = res.books.some(
        (b) => b.path === s.activeBookPath || b.source_path === s.activeBookPath || b.output_folder === s.activeBookPath,
      );
      const nextActive = stillExists ? s.activeBookPath : (res.books[0]?.source_path || res.books[0]?.path || "");
      try {
        localStorage.setItem("gl-active-book", nextActive);
      } catch { /* ignore */ }
      return { books: res.books, activeBookPath: nextActive };
    });
  },

  selectBook(book) {
    const path = book.source_path || book.path || book.output_folder;
    try {
      localStorage.setItem("gl-active-book", path);
      localStorage.setItem("gl-workspace", "translate");
      localStorage.removeItem("gl-progress-book");
    } catch { /* ignore */ }
    set({
      activeBookPath: path,
      progressBookPath: "",
      workspace: "translate",
      lastWorkspace: "translate",
    });
    const { api } = get();
    if (api && typeof api.syncBookGlossary === "function" && path) {
      const bookRef = book.source_path || book.path || book.output_folder;
      void api.syncBookGlossary(bookRef).then((glossary) => {
        set((s) => ({ glossary, glossaryVersion: s.glossaryVersion + 1 }));
        useSettings.setState((st) => ({
          config: { ...st.config, manual_glossary_path: glossary.path },
        }));
      }).catch(() => {});
    }
  },

  async syncGlossaryForActiveBook() {
    const { api, activeBookPath } = get();
    if (!api || !activeBookPath || typeof api.syncBookGlossary !== "function") return;
    try {
      const glossary = await api.syncBookGlossary(activeBookPath);
      set((s) => ({ glossary, glossaryVersion: s.glossaryVersion + 1 }));
      useSettings.setState((st) => ({
        config: { ...st.config, manual_glossary_path: glossary.path },
      }));
    } catch { /* ignore */ }
  },

  async attachManualGlossary(glossaryPath) {
    const { api, activeBookPath } = get();
    if (!api || typeof api.attachBookGlossary !== "function") return;
    try {
      const glossary = await api.attachBookGlossary(activeBookPath, glossaryPath);
      set((s) => ({ glossary, glossaryVersion: s.glossaryVersion + 1 }));
      useSettings.setState((st) => ({
        config: { ...st.config, manual_glossary_path: glossary.path },
      }));
    } catch { /* ignore */ }
  },

  openChapterInEpubStudio(folder, key) {
    set({ epubChapterKey: key });
    get().openBookInEpubStudio({ output_folder: folder } as BookCard);
  },

  openBookInEpubStudio(book) {
    const target = book.output_folder || book.source_path || book.path;
    try {
      localStorage.setItem("gl-epub-book", target);
      localStorage.setItem("gl-workspace", "epub");
      localStorage.setItem("gl-last-workspace", "epub");
    } catch { /* ignore */ }
    set({ epubBookPath: target, workspace: "epub", lastWorkspace: "epub" });
  },

  openBookInProgress(book) {
    const target = book.output_folder || book.source_path || book.path;
    try {
      localStorage.setItem("gl-progress-book", target);
      localStorage.setItem("gl-workspace", "progress");
      localStorage.setItem("gl-last-workspace", "progress");
    } catch { /* ignore */ }
    set({ progressBookPath: target, workspace: "progress", lastWorkspace: "progress" });
  },

  async initWorkspace(injected) {
    const api = injected ?? new Api(await getConnection());
    set({ api });
    const initialBook = get().activeBookPath;
    const [libRes, modRes, profRes, glosRes, glosProfRes, jobsRes, logsRes] = await Promise.allSettled([
      api.library(),
      api.models(),
      api.profiles(),
      api.glossarySummary(initialBook || undefined),
      typeof api.glossaryProfiles === "function" ? api.glossaryProfiles() : Promise.resolve(null),
      api.jobs(),
      typeof api.logs === "function" ? api.logs({ limit: 5000 }) : Promise.resolve(null),
    ]);

    const books = libRes.status === "fulfilled" ? libRes.value.books : [];
    const currentJob = jobsRes.status === "fulfilled" ? jobsRes.value.current : null;
    const history = jobsRes.status === "fulfilled" ? jobsRes.value.history : [];
    const storedBook = get().activeBookPath;
    const bookMatches = (p: string) =>
      Boolean(p) && books.some((b) => b.path === p || b.source_path === p || b.output_folder === p);
    const activeBookPath =
      (bookMatches(storedBook) ? storedBook : "") ||
      currentJob?.inputs[0] ||
      books.find((b) => b.status === "translating")?.path ||
      books[0]?.path ||
      "";
    if (!activeBookPath) {
      try { localStorage.removeItem("gl-active-book"); } catch { /* ignore */ }
    }

    const modVal = modRes.status === "fulfilled" ? modRes.value : null;
    const modelItems = normalizeModels(modVal?.models);
    const profVal = profRes.status === "fulfilled" ? profRes.value : null;
    const glosProfVal = glosProfRes.status === "fulfilled" ? glosProfRes.value : null;
    const logsVal = logsRes.status === "fulfilled" ? logsRes.value : null;
    if (logsVal?.boot_id) {
      serverBootId = logsVal.boot_id;
    }
    const hydratedLogs: LogLine[] = logsVal?.logs
      ? logsVal.logs.map((l) => ({
          id: l.id,
          seq: l.seq,
          ts: l.ts,
          job_id: l.job_id,
          book_id: l.book_id,
          stage: l.stage,
          level: l.level,
          category: l.category,
          text: l.text,
          detail: l.detail,
        }))
      : get().logs;
    if (typeof logsVal?.latest_seq === "number") {
      lastSeq = logsVal.latest_seq;
    } else if (logsVal?.logs?.length) {
      const maxHydratedSeq = logsVal.logs.reduce((m, l) => (l.seq > m ? l.seq : m), 0);
      if (maxHydratedSeq > lastSeq) lastSeq = maxHydratedSeq;
    }

    set({
      books,
      activeBookPath,
      modelItems,
      models: modelItems.map((m) => m.id),
      providers: modVal?.providers ?? [],
      routeReadiness: modVal?.route ?? null,
      polledTotal: modVal?.polled_total ?? 0,
      lastPollTs: modVal?.last_poll_ts ?? null,
      cacheTtlSecs: modVal?.cache_ttl_secs ?? 86400,
      profiles: profVal?.profiles ?? [],
      profileItems: profVal?.items ?? [],
      activeProfile: profVal?.active ?? "",
      promptText: profVal?.prompt ?? "",
      glossaryProfiles: glosProfVal?.profiles ?? [],
      glossaryProfileItems: glosProfVal?.items ?? [],
      glossaryBucket: glosProfVal?.active_bucket ?? "balanced_full",
      activeGlossaryProfile: glosProfVal?.active ?? "Default",
      glossaryPromptText: glosProfVal?.prompt ?? "",
      glossary: glosRes.status === "fulfilled" ? glosRes.value : null,
      currentJob,
      history,
      logs: hydratedLogs,
      logsTotal: logsVal?.total ?? hydratedLogs.length,
      logsHasMore: logsVal?.has_more ?? false,
    });

    if (!injected) {
      if (unsubDrop) unsubDrop();
      void subscribeNativeFileDrop((paths, position) => {
        if (routeNativeDrop(paths, position)) return;
        void get().importPathsDirect(paths);
      }).then((fn) => { unsubDrop = fn; });
    }

    if (typeof WebSocket !== "undefined" && !injected) {
      connectWs(
        api,
        (frame) => {
          const data = frame.data ?? {};
          if (frame.kind === "hello") {
            return;
          }
          if (frame.kind === "log") {
            const line: LogLine = {
              seq: frame.seq ?? Date.now(),
              ts: frame.ts ?? Date.now() / 1000,
              job_id: typeof data.job_id === "string" ? data.job_id : null,
              book_id: typeof data.book_id === "string" ? data.book_id : null,
              stage: typeof data.stage === "string" ? data.stage : undefined,
              level: typeof data.level === "string" ? data.level : undefined,
              category: typeof data.category === "string" ? data.category : undefined,
              text: String(data.text ?? ""),
              detail: data.detail ?? null,
            };
            pendingLogLines.push(line);
            if (logFlushTimer === null) {
              logFlushTimer = setTimeout(() => {
                logFlushTimer = null;
                const batch = pendingLogLines;
                pendingLogLines = [];
                if (batch.length === 0) return;
                set((s) => {
                  // Deduplicate against recent hydrated/appended tail by seq+text
                  const recent = new Set<string>();
                  const tailStart = Math.max(0, s.logs.length - 128);
                  for (let i = tailStart; i < s.logs.length; i++) {
                    recent.add(`${s.logs[i].seq}:${s.logs[i].text}`);
                  }
                  const fresh: LogLine[] = [];
                  for (const item of batch) {
                    const k = `${item.seq}:${item.text}`;
                    if (recent.has(k)) continue;
                    recent.add(k);
                    fresh.push(item);
                  }
                  if (fresh.length === 0) return {};
                  return {
                    logs: [...s.logs, ...fresh],
                    logsTotal: Math.max(s.logsTotal + fresh.length, s.logs.length + fresh.length),
                  };
                });
              }, 24);
            }
          } else if (frame.kind === "stream_delta") {
            const chapterKey = String(data.chapter_key ?? "");
            const deltaType = String(data.channel ?? data.delta_type ?? "content");
            const text = String(data.delta ?? data.text ?? "");
            const reset = Boolean(data.reset);
            pendingStreamDeltas.push({ chapterKey, deltaType, text, reset });
            if (streamDeltaTimer === null) {
              streamDeltaTimer = setTimeout(() => {
                streamDeltaTimer = null;
                const batch = pendingStreamDeltas;
                pendingStreamDeltas = [];
                if (batch.length === 0) return;
                set((s) => {
                  let cur = s.liveStream;
                  let content = cur.content;
                  let thinking = cur.thinking;
                  let key = cur.chapterKey;
                  for (const item of batch) {
                    if (item.reset || (item.chapterKey && key !== item.chapterKey)) {
                      key = item.chapterKey;
                      content = "";
                      thinking = "";
                    } else if (item.chapterKey) {
                      key = item.chapterKey;
                    }
                    if (item.deltaType === "thinking") thinking += item.text;
                    else content += item.text;
                  }
                  return { liveStream: { chapterKey: key, content, thinking, active: true } };
                });
              }, 32);
            }
          } else if (frame.kind === "glossary_updated") {
            set((s) => ({ glossaryVersion: s.glossaryVersion + 1 }));
            const activePath = get().activeBookPath;
            void api.glossarySummary(activePath || undefined).then((glossary) => set({ glossary })).catch(() => {});
          } else if (frame.kind === "chapter_updated") {
            set((s) => ({ progressVersion: s.progressVersion + 1 }));
          } else if (frame.kind === "state" && data.job) {
            const job = data.job as JobInfo;
            const isActive = ["queued", "running", "waiting", "stopping"].includes(job.state);
            if (!isActive) etaTracker.reset("");
            // (a Stop that came after its picture: "stopped", with the picture)
            if ([EXPAND_STYLE_JOB, CREATE_SHEET_JOB].includes(job.kind) && job.outputs?.length) void adoptExpandedPicture(api, job.kind).catch(() => {});
            set((s) => ({
              currentJob: isActive ? job : null,
              etaText: isActive ? s.etaText : "",
              apiState: isActive ? s.apiState : { in_flight: 0, backlog: 0, waiting: 0 },
              liveStream: isActive ? s.liveStream : { ...s.liveStream, active: false },
              history: isActive ? s.history : [job, ...s.history.filter((h) => h.id !== job.id)].slice(0, 50),
            }));
          } else if (frame.kind === "phase") {
            set((s) => (s.currentJob ? { currentJob: { ...s.currentJob, phase: String(data.phase ?? "") } } : {}));
          } else if (frame.kind === "progress") {
            const total = Number(data.total ?? 0);
            const completed = Number(data.completed ?? 0);
            const pct = total > 0 ? Math.round((completed / total) * 1000) / 10 : 0;
            void updateTrayStatus(total > 0 ? `${completed}/${total} · ${pct}%` : "Glossarion");
            set((s) => {
              if (!s.currentJob) return {};
              const serverEta =
                typeof data.eta_seconds === "number" && Number.isFinite(data.eta_seconds) && data.eta_seconds > 0
                  ? formatEta(data.eta_seconds)
                  : "";
              const nextEta =
                total > 0 && completed >= total
                  ? ""
                  : formatEta(etaTracker.update(s.currentJob.id, completed, total)) || serverEta;
              return {
                currentJob: { ...s.currentJob, progress: data as JobInfo["progress"] },
                etaText: total > 0 && completed >= total ? "" : (nextEta || s.etaText),
                glossaryVersion: s.currentJob.kind === "glossary" ? s.glossaryVersion + 1 : s.glossaryVersion,
                progressVersion: s.progressVersion + 1,
              };
            });
          } else if (frame.kind === "api_state") {
            set({ apiState: data as unknown as ApiWatchdog });
          } else if (frame.kind === "question") {
            set((s) =>
              s.currentJob
                ? {
                    currentJob: {
                      ...s.currentJob,
                      state: "waiting",
                      question: isVideoQuestion(data)
                        ? s.currentJob.question ?? data
                        : {
                            type: typeof data.type === "string" ? data.type : "glossary_review",
                            path: typeof data.path === "string" ? data.path : undefined,
                          },
                    },
                  }
                : {},
            );
            if (!frame.replayed) {
              if (isVideoQuestion(data)) void notifyOS(`Glossarion — ${String(data.title)}`, "The translation waits for your answer.");
              else void notifyOS("Glossarion — Review Required", "Glossary extraction finished and is waiting for your approval.");
            }
          } else if (frame.kind === "result") {
            const st = String(data.state ?? "");
            etaTracker.reset("");
            set((s) => ({
              etaText: "",
              apiState: { in_flight: 0, backlog: 0, waiting: 0 },
              liveStream: { ...s.liveStream, active: false },
              glossaryVersion: s.glossaryVersion + 1,
              progressVersion: s.progressVersion + 1,
            }));
            void updateTrayStatus("Glossarion");
            if (!frame.replayed) {
              void get().refreshLibrary();
              const activePath = get().activeBookPath;
              void api.glossarySummary(activePath || undefined).then((glossary) => set({ glossary })).catch(() => {});
              if (st === "done") void notifyOS("Translation Complete", "Your book finished processing.");
              else if (st === "failed") void notifyOS("Translation Stopped", String(data.error ?? "Job failed."));
            }
          }
        },
        (wsConnected) => set({ wsConnected }),
      );
    }
  },

  async loadEarlierLogs() {
    const { api, logs, loadingMoreLogs, logsHasMore } = get();
    if (!api || typeof api.logs !== "function" || loadingMoreLogs || !logsHasMore) return;
    const earliestId = logs.find((l) => typeof l.id === "number")?.id;
    if (earliestId == null) return;
    set({ loadingMoreLogs: true });
    try {
      const res = await api.logs({ before_id: earliestId, limit: 5000 });
      const older: LogLine[] = res.logs.map((l) => ({
        id: l.id,
        seq: l.seq,
        ts: l.ts,
        job_id: l.job_id,
        book_id: l.book_id,
        stage: l.stage,
        level: l.level,
        category: l.category,
        text: l.text,
        detail: l.detail,
      }));
      set((s) => {
        const merged = [...older, ...s.logs];
        return {
          logs: merged,
          logsTotal: Math.max(res.total, merged.length),
          logsHasMore: res.has_more && older.length > 0,
          loadingMoreLogs: false,
        };
      });
    } catch {
      set({ loadingMoreLogs: false });
    }
  },

  async refreshLibrary() {
    const { api } = get();
    if (!api) return;
    const res = await api.library();
    set((s) => ({
      books: res.books,
      activeBookPath: s.activeBookPath || res.books[0]?.path || "",
    }));
  },

  async refreshModels() {
    const { api } = get();
    if (!api) return;
    const res = await api.models();
    const modelItems = normalizeModels(res.models);
    set({
      modelItems,
      models: modelItems.map((m) => m.id),
      providers: res.providers ?? [],
      routeReadiness: res.route ?? null,
      polledTotal: res.polled_total ?? 0,
      lastPollTs: res.last_poll_ts ?? null,
      cacheTtlSecs: res.cache_ttl_secs ?? 86400,
    });
  },

  async pollModels(provider, apiKey) {
    const { api } = get();
    if (!api) return;
    if (pollSummaryTimer !== null) {
      clearTimeout(pollSummaryTimer);
      pollSummaryTimer = null;
    }
    set({ pollingModels: true, pollSummary: provider ? `Polling ${provider}…` : "Polling providers…" });
    try {
      const res = await api.pollModels(provider, apiKey);
      const modelItems = normalizeModels(res.models);
      set({
        modelItems,
        models: modelItems.map((m) => m.id),
        providers: res.providers ?? [],
        routeReadiness: res.route ?? null,
        polledTotal: res.polled_total ?? 0,
        lastPollTs: res.last_poll_ts ?? null,
        cacheTtlSecs: res.cache_ttl_secs ?? 86400,
        pollSummary: res.poll_summary || "Providers refreshed",
        pollingModels: false,
      });
    } catch (e) {
      set({ pollingModels: false, pollSummary: e instanceof Error ? e.message : "Poll failed" });
    } finally {
      pollSummaryTimer = setTimeout(() => {
        pollSummaryTimer = null;
        set((s) => (s.pollingModels ? {} : { pollSummary: "" }));
      }, 4500);
    }
  },

  async addCustomModel(name) {
    const { api } = get();
    if (!api || !name.trim()) return;
    const res = await api.addCustomModel(name.trim(), true);
    const modelItems = normalizeModels(res.models);
    set({
      modelItems,
      models: modelItems.map((m) => m.id),
      providers: res.providers ?? [],
      routeReadiness: res.route ?? null,
    });
  },

  async restoreModels() {
    const { api } = get();
    if (!api) return;
    const res = await api.restoreModels();
    const modelItems = normalizeModels(res.models);
    set({ modelItems, models: modelItems.map((m) => m.id), providers: res.providers ?? [] });
  },

  async refreshProfiles() {
    const { api } = get();
    if (!api) return;
    const res = await api.profiles();
    set({ profiles: res.profiles, profileItems: res.items ?? [], activeProfile: res.active, promptText: res.prompt });
  },

  async switchProfile(name) {
    const { api } = get();
    if (!api) return;
    const res = await api.switchProfile(name);
    set({ activeProfile: res.active, promptText: res.prompt });
    useSettings.setState((st) => ({
      config: { ...st.config, active_profile: res.active, system_prompt: res.prompt },
    }));
  },

  async switchGlossaryProfile(name, bucket) {
    const { api } = get();
    if (!api || typeof api.switchGlossaryProfile !== "function") return;
    const res = await api.switchGlossaryProfile(name, bucket);
    set({
      glossaryProfiles: res.profiles,
      glossaryProfileItems: res.items ?? [],
      glossaryBucket: res.active_bucket,
      activeGlossaryProfile: res.active,
      glossaryPromptText: res.prompt ?? "",
    });
  },

  async saveGlossaryProfile(name, content, bucket, sourceName) {
    const { api } = get();
    if (!api || typeof api.saveGlossaryProfile !== "function") return;
    const res = await api.saveGlossaryProfile(name, content, bucket, sourceName);
    set({
      glossaryProfiles: res.profiles,
      glossaryProfileItems: res.items ?? [],
      glossaryBucket: res.active_bucket,
      activeGlossaryProfile: res.active,
      glossaryPromptText: res.prompt ?? "",
    });
  },

  async deleteGlossaryProfile(name, bucket) {
    const { api } = get();
    if (!api || typeof api.deleteGlossaryProfile !== "function") return;
    const res = await api.deleteGlossaryProfile(name, bucket);
    set({
      glossaryProfiles: res.profiles,
      glossaryProfileItems: res.items ?? [],
      glossaryBucket: res.active_bucket,
      activeGlossaryProfile: res.active,
      glossaryPromptText: res.prompt ?? "",
    });
  },

  async saveProfile(name, content, sourceName) {
    const { api } = get();
    if (!api) return;
    const res = await api.saveProfile(name, content, sourceName);
    set({ profiles: res.profiles, profileItems: res.items ?? [], activeProfile: res.active, promptText: res.prompt });
    useSettings.setState((st) => ({
      config: { ...st.config, active_profile: res.active, system_prompt: res.prompt },
    }));
  },

  async deleteProfile(name) {
    const { api } = get();
    if (!api) return;
    const res = await api.deleteProfile(name);
    set({ profiles: res.profiles, profileItems: res.items ?? [], activeProfile: res.active, promptText: res.prompt });
    useSettings.setState((st) => ({
      config: { ...st.config, active_profile: res.active, system_prompt: res.prompt },
    }));
  },

  updatePrompt(promptText) {
    set({ promptText });
  },

  async importPathsDirect(paths) {
    const { api } = get();
    if (!api || !paths.length) return;
    const prevActive = get().activeBookPath;
    const hasBookFile = paths.some((p) => !/\.(csv|json)$/i.test(p));
    const directBookTarget = !hasBookFile && prevActive ? prevActive : undefined;
    const res = await api.importPaths(paths, directBookTarget);
    const [libRes, glossary] = await Promise.all([
      api.library(),
      api.glossarySummary().catch(() => get().glossary),
    ]);
    const bookTarget =
      res.selected_path ||
      [...res.imported].reverse().find((p) => !/\.(csv|json)$/i.test(p)) ||
      [...paths].reverse().find((p) => !/\.(csv|json)$/i.test(p)) ||
      "";
    let nextActive = prevActive;
    if (bookTarget) {
      const base = bookTarget.split(/[\\/]/).pop()?.toLowerCase() ?? "";
      const stem = base.replace(/\.[^.]+$/, "");
      const matched = libRes.books.find(
        (b) =>
          b.path === bookTarget ||
          b.source_path === bookTarget ||
          b.output_folder === bookTarget ||
          (base && (b.name.toLowerCase() === base || b.path.split(/[\\/]/).pop()?.toLowerCase() === base)) ||
          (stem && b.name.replace(/\.[^.]+$/, "").toLowerCase() === stem),
      );
      nextActive = matched ? (matched.source_path || matched.path || matched.output_folder) : bookTarget;
      try {
        localStorage.setItem("gl-active-book", nextActive);
      } catch { /* ignore */ }
    }
    const importedGlossary = paths.some((p) => /\.(csv|json)$/i.test(p));
    let finalGlossary = glossary;
    if (bookTarget && !importedGlossary && typeof api.syncBookGlossary === "function" && nextActive !== prevActive) {
      try {
        finalGlossary = await api.syncBookGlossary(nextActive);
        useSettings.setState((st) => ({
          config: { ...st.config, manual_glossary_path: finalGlossary?.path ?? "" },
        }));
      } catch { /* ignore */ }
    } else if (importedGlossary) {
      if (directBookTarget && nextActive === directBookTarget) {
        if (typeof api.syncBookGlossary === "function") {
          try {
            finalGlossary = await api.syncBookGlossary(nextActive);
          } catch { /* ignore */ }
        }
      } else if (glossary?.path && nextActive && typeof api.attachBookGlossary === "function") {
        try {
          finalGlossary = await api.attachBookGlossary(nextActive, glossary.path);
        } catch { /* ignore */ }
      }
      if (finalGlossary?.path || glossary?.path) {
        useSettings.setState((st) => ({
          config: { ...st.config, manual_glossary_path: finalGlossary?.path ?? glossary?.path ?? "" },
        }));
      }
    }
    set((s) => ({
      books: libRes.books,
      glossary: finalGlossary,
      glossaryVersion: s.glossaryVersion + 1,
      activeBookPath: nextActive || libRes.books[0]?.path || "",
    }));
  },

  async importPickedFiles() {
    const paths = await pickFiles();
    if (paths.length) await get().importPathsDirect(paths);
  },

  async importDroppedFiles(fileList) {
    const { api } = get();
    if (!api || !fileList.length) return;
    const prevActive = get().activeBookPath;
    const payload: Array<{ name: string; data_base64: string }> = [];
    for (const file of Array.from(fileList)) {
      const buf = await file.arrayBuffer();
      const bytes = new Uint8Array(buf);
      let bin = "";
      for (let i = 0; i < bytes.length; i += 8192) {
        bin += String.fromCharCode(...bytes.subarray(i, i + 8192));
      }
      payload.push({ name: file.name, data_base64: btoa(bin) });
    }
    const hasBookFile = payload.some((p) => !/\.(csv|json)$/i.test(p.name));
    const directBookTarget = !hasBookFile && prevActive ? prevActive : undefined;
    const res = await api.importFiles(payload, directBookTarget);
    const [libRes, glossary] = await Promise.all([
      api.library(),
      api.glossarySummary().catch(() => get().glossary),
    ]);
    const bookTarget =
      res.selected_path ||
      [...res.imported].reverse().find((p) => !/\.(csv|json)$/i.test(p)) ||
      "";
    let nextActive = prevActive;
    if (bookTarget) {
      const base = bookTarget.split(/[\\/]/).pop()?.toLowerCase() ?? "";
      const stem = base.replace(/\.[^.]+$/, "");
      const matched = libRes.books.find(
        (b) =>
          b.path === bookTarget ||
          b.source_path === bookTarget ||
          b.output_folder === bookTarget ||
          (base && (b.name.toLowerCase() === base || b.path.split(/[\\/]/).pop()?.toLowerCase() === base)) ||
          (stem && b.name.replace(/\.[^.]+$/, "").toLowerCase() === stem),
      );
      nextActive = matched ? (matched.source_path || matched.path || matched.output_folder) : bookTarget;
      try {
        localStorage.setItem("gl-active-book", nextActive);
      } catch { /* ignore */ }
    }
    const importedGlossary = payload.some((p) => /\.(csv|json)$/i.test(p.name));
    let finalGlossary = glossary;
    if (bookTarget && !importedGlossary && typeof api.syncBookGlossary === "function" && nextActive !== prevActive) {
      try {
        finalGlossary = await api.syncBookGlossary(nextActive);
        useSettings.setState((st) => ({
          config: { ...st.config, manual_glossary_path: finalGlossary?.path ?? "" },
        }));
      } catch { /* ignore */ }
    } else if (importedGlossary) {
      if (directBookTarget && nextActive === directBookTarget) {
        if (typeof api.syncBookGlossary === "function") {
          try {
            finalGlossary = await api.syncBookGlossary(nextActive);
          } catch { /* ignore */ }
        }
      } else if (glossary?.path && nextActive && typeof api.attachBookGlossary === "function") {
        try {
          finalGlossary = await api.attachBookGlossary(nextActive, glossary.path);
        } catch { /* ignore */ }
      }
      if (finalGlossary?.path || glossary?.path) {
        useSettings.setState((st) => ({
          config: { ...st.config, manual_glossary_path: finalGlossary?.path ?? glossary?.path ?? "" },
        }));
      }
    }
    set((s) => ({
      books: libRes.books,
      glossary: finalGlossary,
      glossaryVersion: s.glossaryVersion + 1,
      activeBookPath: nextActive || libRes.books[0]?.path || "",
    }));
  },

  async runJob(kind, inputs, params = {}) {
    const { api, activeBookPath, promptText } = get();
    if (!api) return;
    // Flush any debounced settings edits AND ensure the visible system prompt is persisted
    // before the backend reads SQLite config for the new job.
    const settingsState = useSettings.getState();
    if (
      promptText &&
      typeof settingsState.config.system_prompt === "string" &&
      settingsState.config.system_prompt !== promptText
    ) {
      settingsState.setValue("system_prompt", promptText);
    }
    if (typeof settingsState.flushNow === "function") {
      await settingsState.flushNow();
    }
    const target = inputs?.length ? inputs : activeBookPath ? [activeBookPath] : [];
    const job = await api.submitJob(kind, target, params);
    etaTracker.reset(job.id);
    try {
      localStorage.removeItem("gl-progress-book");
    } catch { /* ignore */ }
    set({
      currentJob: job,
      etaText: "",
      apiState: { in_flight: 0, backlog: 0, waiting: 0 },
      liveStream: { chapterKey: "", content: "", thinking: "", active: false },
      progressBookPath: "",
      workspace: "translate",
      lastWorkspace: "translate",
    });
  },

  async stopJob(force = false) {
    const { api, currentJob } = get();
    if (!api || !currentJob) return;
    try {
      const job = await api.stopJob(currentJob.id, force);
      const isActive = Boolean(job && job.id && ["queued", "running", "waiting", "stopping"].includes(job.state));
      set({ currentJob: isActive ? job : null });
    } catch {
      set({ currentJob: null });
    }
  },

  async answerQuestion(answer) {
    const { api, currentJob } = get();
    if (!api || !currentJob) return;
    await api.answerJob(currentJob.id, answer);
  },

  async clearLogs() {
    const { api } = get();
    try {
      localStorage.removeItem("gl-recent-logs");
    } catch { /* ignore */ }
    if (api && typeof api.clearLogs === "function") {
      await api.clearLogs().catch(() => {});
    }
    set({ logs: [], logsTotal: 0, logsHasMore: false });
  },
}));
