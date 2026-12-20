import { memo, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import {
  Check, ChevronLeft, ChevronRight, Copy, Flag, FolderOpen, Globe, Maximize2, Minimize2, RefreshCw, RotateCcw, Save, Search, Settings, Sparkles,
} from "lucide-react";
import type {
  Api, SdlxliffMtSettings, SdlxliffMtSettingsPatch, SdlxliffPieceDetail, SdlxliffPieceSummary, SdlxliffReviewRow,
} from "../../lib/api";
import { revealPath } from "../../lib/platform";
import { initialReviewView, twoColumnLayoutEnabled, TWO_COLUMN_LAYOUT_KEY } from "../../lib/reviewLayout";
import { htmlCounterLabel, htmlCounterParts } from "../../lib/reviewHtmlCounter";
import { useSettings } from "../../state/settings";

function escapeRegExp(s: string): string {
  return s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

const HighlightedSource = memo(function HighlightedSource({ text, tokens }: { text: string; tokens: string[] }) {
  const tokenKey = tokens.join("\0");
  const unique = useMemo(() => {
    const set = Array.from(new Set(tokens.map((t) => t.trim()).filter(Boolean)));
    set.sort((a, b) => b.length - a.length);
    return set;
  }, [tokenKey]);

  if (!text) return <span className="italic text-muted">(no source text)</span>;
  if (unique.length === 0) return <>{text}</>;

  const re = new RegExp(`(${unique.map(escapeRegExp).join("|")})`, "g");
  const parts = text.split(re);
  const tokenSet = new Set(unique);
  return (
    <>
      {parts.map((part, idx) =>
        tokenSet.has(part) ? (
          <mark
            key={idx}
            className="rounded-[3px] bg-rose-500/20 px-1 py-0.5 font-medium text-rose-300 ring-1 ring-rose-500/35"
          >
            {part}
          </mark>
        ) : (
          <span key={idx}>{part}</span>
        ),
      )}
    </>
  );
});

const AutoGrowTextarea = memo(function AutoGrowTextarea({
  value,
  onChange,
  onBlur,
  onSaveShortcut,
  compact,
  className,
}: {
  value: string;
  onChange: (next: string) => void;
  onBlur: () => void;
  onSaveShortcut?: () => void;
  compact: boolean;
  className: string;
}) {
  const ref = useRef<HTMLTextAreaElement>(null);
  const lastWidthRef = useRef<number>(0);

  const resize = () => {
    const el = ref.current;
    if (!el) return;
    el.style.height = "auto";
    const minH = compact ? 34 : 44;
    const nextH = `${Math.max(minH, el.scrollHeight + 2)}px`;
    if (el.style.height !== nextH) el.style.height = nextH;
  };

  useLayoutEffect(() => {
    resize();
    if (ref.current) lastWidthRef.current = ref.current.clientWidth;
  }, [value, compact]);

  useEffect(() => {
    const el = ref.current;
    if (!el || typeof ResizeObserver === "undefined") return;
    const ro = new ResizeObserver(() => {
      // Only reflow on horizontal width changes — never loop on our own height updates
      if (el.clientWidth !== lastWidthRef.current) {
        lastWidthRef.current = el.clientWidth;
        resize();
      }
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, [compact]);

  return (
    <textarea
      ref={ref}
      rows={1}
      value={value}
      onChange={(e) => onChange(e.target.value)}
      onBlur={onBlur}
      onKeyDown={(e) => {
        if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "s") {
          e.preventDefault();
          onSaveShortcut?.();
        }
      }}
      className={className}
    />
  );
});

/** The Machine Translation provider, its credentials and the Flag Inaccurate threshold (Python's MT button menu). */
function MtSettingsPanel({ api, onStatus }: { api: Api; onStatus: (message: string) => void }) {
  const [open, setOpen] = useState(false);
  const [settings, setSettings] = useState<SdlxliffMtSettings | null>(null);
  const [threshold, setThreshold] = useState("");
  const [keys, setKeys] = useState({ deepl: "", bing: "", bingRegion: "", yandex: "", yandexFolder: "" });
  const [busy, setBusy] = useState(false);

  const load = async () => {
    try {
      const s = await api.sdlxliffMtSettings();
      setSettings(s);
      setThreshold(String(s.threshold));
      setKeys({ deepl: "", bing: "", bingRegion: s.bing_region, yandex: "", yandexFolder: s.yandex_folder_id });
    } catch (err) {
      onStatus(err instanceof Error ? err.message : "Could not load the Machine Translation settings");
    }
  };

  useEffect(() => {
    if (open && !settings) void load();
  }, [open]);

  const save = async (patch: SdlxliffMtSettingsPatch, done: string) => {
    setBusy(true);
    try {
      const s = await api.sdlxliffSetMtSettings(patch);
      setSettings(s);
      setThreshold(String(s.threshold));
      setKeys((k) => ({ ...k, deepl: "", bing: "", yandex: "" }));
      onStatus(done);
    } catch (err) {
      onStatus(err instanceof Error ? err.message : "Could not save the Machine Translation settings");
    } finally {
      setBusy(false);
    }
  };

  const inputCls =
    "h-7 w-full rounded-[6px] border border-hairline bg-field px-2 text-[12px] text-fg outline-none focus:border-accent";
  const saveBtn =
    "rounded-[6px] border border-hairline bg-field px-2 py-1 text-[11.5px] font-medium text-fg hover:bg-card-hover disabled:opacity-40";

  return (
    <div className="relative">
      <button
        type="button"
        onClick={() => setOpen((o) => !o)}
        title="Machine Translation provider, credentials and the Flag Inaccurate threshold"
        className="flex items-center justify-center rounded-[7px] border border-hairline bg-field p-1.5 text-fg hover:bg-card-hover"
      >
        <Settings size={13} />
      </button>
      {open && (
        <div className="absolute right-0 top-9 z-20 w-[320px] space-y-2.5 rounded-[10px] border border-hairline-strong bg-card p-3 shadow-[var(--shadow-lg)]">
          <div className="text-[11px] font-semibold uppercase tracking-wider text-muted">Machine Translation</div>
          {!settings ? (
            <div className="text-[12px] text-muted">Loading…</div>
          ) : (
            <>
              <label className="block text-[11.5px] text-muted">
                Provider
                <select
                  value={settings.provider}
                  disabled={busy}
                  onChange={(e) => void save({ provider: e.target.value }, `Machine translation provider: ${e.target.value}`)}
                  className={`${inputCls} mt-1`}
                >
                  {settings.providers.map((p) => (
                    <option key={p.id} value={p.id}>
                      {p.label}
                    </option>
                  ))}
                </select>
              </label>
              <label className="block text-[11.5px] text-muted">
                Flag Inaccurate threshold (default {settings.default_threshold})
                <div className="mt-1 flex gap-1.5">
                  <input
                    type="number"
                    min={1}
                    max={1000}
                    value={threshold}
                    onChange={(e) => setThreshold(e.target.value)}
                    className={inputCls}
                  />
                  <button
                    type="button"
                    disabled={busy}
                    className={saveBtn}
                    onClick={() => void save({ threshold: Number(threshold) }, "MT inaccuracy threshold saved")}
                  >
                    Save
                  </button>
                  <button
                    type="button"
                    disabled={busy}
                    className={saveBtn}
                    onClick={() => void save({ threshold: settings.default_threshold }, "MT inaccuracy threshold reset")}
                  >
                    Reset
                  </button>
                </div>
              </label>
              <div className="space-y-1.5 border-t border-hairline pt-2">
                <div className="text-[11.5px] text-muted">
                  DeepL API key {settings.has_deepl_key && <span className="text-emerald-500">(saved)</span>}
                </div>
                <div className="flex gap-1.5">
                  <input
                    type="password"
                    autoComplete="off"
                    placeholder={settings.has_deepl_key ? "Enter a new key to replace it" : "API key"}
                    value={keys.deepl}
                    onChange={(e) => setKeys({ ...keys, deepl: e.target.value })}
                    className={inputCls}
                  />
                  <button
                    type="button"
                    disabled={busy}
                    className={saveBtn}
                    onClick={() => void save({ deepl_api_key: keys.deepl }, "DeepL key saved")}
                  >
                    Save
                  </button>
                </div>
                <div className="text-[11.5px] text-muted">
                  Microsoft Translator key {settings.has_bing_key && <span className="text-emerald-500">(saved)</span>}
                </div>
                <div className="flex gap-1.5">
                  <input
                    type="password"
                    autoComplete="off"
                    placeholder={settings.has_bing_key ? "Enter a new key to replace it" : "API key"}
                    value={keys.bing}
                    onChange={(e) => setKeys({ ...keys, bing: e.target.value })}
                    className={inputCls}
                  />
                  <input
                    type="text"
                    placeholder="Region"
                    value={keys.bingRegion}
                    onChange={(e) => setKeys({ ...keys, bingRegion: e.target.value })}
                    className={`${inputCls} w-24`}
                  />
                  <button
                    type="button"
                    disabled={busy}
                    className={saveBtn}
                    onClick={() =>
                      void save(
                        keys.bing ? { bing_api_key: keys.bing, bing_region: keys.bingRegion } : { bing_region: keys.bingRegion },
                        "Microsoft Translator settings saved",
                      )
                    }
                  >
                    Save
                  </button>
                </div>
                <div className="text-[11.5px] text-muted">
                  Yandex key and folder id {settings.has_yandex_key && <span className="text-emerald-500">(key saved)</span>}
                </div>
                <div className="flex gap-1.5">
                  <input
                    type="password"
                    autoComplete="off"
                    placeholder={settings.has_yandex_key ? "Enter a new key to replace it" : "API key"}
                    value={keys.yandex}
                    onChange={(e) => setKeys({ ...keys, yandex: e.target.value })}
                    className={inputCls}
                  />
                  <input
                    type="text"
                    placeholder="Folder id"
                    value={keys.yandexFolder}
                    onChange={(e) => setKeys({ ...keys, yandexFolder: e.target.value })}
                    className={`${inputCls} w-24`}
                  />
                  <button
                    type="button"
                    disabled={busy}
                    className={saveBtn}
                    onClick={() =>
                      void save(
                        keys.yandex
                          ? { yandex_api_key: keys.yandex, yandex_folder_id: keys.yandexFolder }
                          : { yandex_folder_id: keys.yandexFolder },
                        "Yandex settings saved",
                      )
                    }
                  >
                    Save
                  </button>
                </div>
              </div>
            </>
          )}
        </div>
      )}
    </div>
  );
}

/** The words of the untagged text badge (the engine's issue label, `UNTAGGED_TEXT_LABEL`). */
const UNTAGGED_TEXT = "untagged text";

/** PySide6's per-entry HTML counter in the side column, its `(N)` ordinal drawn smaller. */
function HtmlCounter({ row }: { row: SdlxliffReviewRow }) {
  const label = htmlCounterLabel(row);
  return (
    <span
      data-testid="sdl-html-counter"
      title={`HTML: ${label}`}
      className="mt-1 max-w-full truncate font-mono text-[10.5px] font-medium leading-none"
    >
      {htmlCounterParts(label).map((part, i) =>
        part.ordinal ? (
          <span key={i} className="text-[8.5px]">
            {part.text}
          </span>
        ) : (
          <span key={i}>{part.text}</span>
        ),
      )}
    </span>
  );
}

type ViewMode = "cards" | "compact" | "notepad";
type StatusFilter = "all" | "green" | "yellow" | "purple" | "red";

const STATUS_TEXT: Record<string, string> = {
  green: "text-emerald-500",
  yellow: "text-amber-500",
  purple: "text-violet-400",
  red: "text-rose-500",
  // An ignored QA failure (treated as completed)
  pink: "text-qa-ignored",
};

const STATUS_BORDER: Record<string, string> = {
  green: "border-hairline",
  yellow: "border-amber-500/45",
  purple: "border-violet-500/50",
  red: "border-rose-500/50",
};

const STATUS_DOT: Record<string, string> = {
  green: "bg-emerald-500",
  yellow: "bg-amber-500",
  purple: "bg-violet-500",
  red: "bg-rose-500",
};

export function SdlxliffReviewModal({
  api,
  folder,
  initialChapterKey,
  onClose,
}: {
  api: Api;
  folder: string;
  initialChapterKey?: string;
  onClose: () => void;
}) {
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [statusMsg, setStatusMsg] = useState("");
  const [pieces, setPieces] = useState<SdlxliffPieceSummary[]>([]);
  const [activeIndex, setActiveIndex] = useState(0);
  const [piece, setPiece] = useState<SdlxliffPieceDetail | null>(null);
  // Opens in the layout PySide6 remembers: Compact (sdlxliff_two_column_layout on, the default) or Notepad
  const settingsConfig = useSettings((st) => st.config);
  const setSetting = useSettings((st) => st.setValue);
  const [viewMode, setViewModeState] = useState<ViewMode>(() => initialReviewView(settingsConfig));
  const setViewMode = (m: ViewMode) => {
    setViewModeState(m);
    if (m !== "cards" && (m === "compact") !== twoColumnLayoutEnabled(settingsConfig)) {
      setSetting(TWO_COLUMN_LAYOUT_KEY, m === "compact");
    }
  };
  const [statusFilter, setStatusFilter] = useState<StatusFilter>("all");
  const [chapterQuery, setChapterQuery] = useState("");
  const [maximized, setMaximized] = useState(false);

  // Local draft map for rows being edited (row_index -> draft text)
  const [rowDrafts, setRowDrafts] = useState<Record<number, string>>({});
  const [savingRow, setSavingRow] = useState<number | null>(null);
  const [mtBusyRow, setMtBusyRow] = useState<number | "all" | null>(null);
  const [flagBusy, setFlagBusy] = useState(false);
  const [refreshBusy, setRefreshBusy] = useState(false);

  // Notepad draft state
  const [notepadDraft, setNotepadDraft] = useState("");
  const [notepadSaving, setNotepadSaving] = useState(false);
  const [notepadSaved, setNotepadSaved] = useState(false);
  const [copiedTerm, setCopiedTerm] = useState<string | null>(null);

  const copyTerm = (term: string, key: string) => {
    if (!term) return;
    void navigator.clipboard?.writeText(term);
    setCopiedTerm(key);
    setTimeout(() => setCopiedTerm((prev) => (prev === key ? null : prev)), 1400);
  };

  const applyPiece = (nextPiece: SdlxliffPieceDetail | null, updatedSummary?: SdlxliffPieceSummary) => {
    setPiece(nextPiece);
    setRowDrafts({});
    setNotepadDraft(nextPiece?.notepad_text ?? "");
    setNotepadSaved(false);
    if (updatedSummary) {
      setPieces((prev) => prev.map((p) => (p.index === updatedSummary.index ? updatedSummary : p)));
    }
  };

  const openSession = async (forceRefresh = false) => {
    if (forceRefresh) setRefreshBusy(true);
    else setLoading(true);
    setError(null);
    try {
      const res = await api.sdlxliffOpen(folder, forceRefresh ? undefined : initialChapterKey, forceRefresh);
      setPieces(res.pieces);
      setActiveIndex(res.active_index);
      applyPiece(res.piece);
      setStatusMsg(res.status || `Loaded ${res.pieces.length} SDLXLIFF sidecar(s)`);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to open SDLXLIFF Review.");
    } finally {
      setLoading(false);
      setRefreshBusy(false);
    }
  };

  useEffect(() => {
    void openSession(false);
  }, [folder, initialChapterKey]);

  const selectChapter = async (idx: number) => {
    setActiveIndex(idx);
    setStatusFilter("all");
    try {
      const res = await api.sdlxliffPiece(folder, idx);
      applyPiece(res.piece);
      if (res.status) setStatusMsg(res.status);
    } catch (err) {
      setStatusMsg(err instanceof Error ? err.message : "Could not load chapter.");
    }
  };

  const commitRow = async (row: SdlxliffReviewRow) => {
    const draft = rowDrafts[row.row_index];
    if (draft === undefined || draft === row.target) return;
    setSavingRow(row.row_index);
    try {
      const res = await api.sdlxliffSaveRow(folder, activeIndex, row.row_index, draft);
      applyPiece(res.piece, res.summary);
      setStatusMsg(res.message || "Saved");
    } catch (err) {
      setStatusMsg(err instanceof Error ? err.message : "Save failed");
    } finally {
      setSavingRow(null);
    }
  };

  const undoRow = async (row: SdlxliffReviewRow) => {
    setSavingRow(row.row_index);
    try {
      const res = await api.sdlxliffUndoRow(folder, activeIndex, row.row_index);
      applyPiece(res.piece, res.summary);
      setStatusMsg(res.message || "Reverted row edits");
    } catch (err) {
      setStatusMsg(err instanceof Error ? err.message : "Undo failed");
    } finally {
      setSavingRow(null);
    }
  };

  const generateMtPreview = async (rowIndex?: number) => {
    setMtBusyRow(rowIndex === undefined ? "all" : rowIndex);
    try {
      const res = await api.sdlxliffMtPreview(folder, activeIndex, rowIndex);
      applyPiece(res.piece, res.summary);
      setStatusMsg(res.message || "Machine Translation preview updated");
    } catch (err) {
      setStatusMsg(err instanceof Error ? err.message : "Machine Translation preview failed");
    } finally {
      setMtBusyRow(null);
    }
  };

  const injectMt = async (rowIndex: number) => {
    setSavingRow(rowIndex);
    try {
      const res = await api.sdlxliffMtInject(folder, activeIndex, rowIndex);
      applyPiece(res.piece, res.summary);
      setStatusMsg(res.message || "Injected Machine Translation");
    } catch (err) {
      setStatusMsg(err instanceof Error ? err.message : "Inject failed");
    } finally {
      setSavingRow(null);
    }
  };

  const flagInaccurate = async () => {
    setFlagBusy(true);
    try {
      const res = await api.sdlxliffFlagInaccurate(folder, activeIndex);
      applyPiece(res.piece, res.summary);
      setStatusMsg(res.message || "Flagged inaccurate rows");
    } catch (err) {
      setStatusMsg(err instanceof Error ? err.message : "Flag Inaccurate failed");
    } finally {
      setFlagBusy(false);
    }
  };

  const saveNotepad = async () => {
    if (!piece) return;
    setNotepadSaving(true);
    try {
      const res = await api.sdlxliffSaveNotepad(folder, activeIndex, notepadDraft);
      applyPiece(res.piece, res.summary);
      setNotepadSaved(true);
      setStatusMsg(res.message || "Saved Notepad edits");
      setTimeout(() => setNotepadSaved(false), 1800);
    } catch (err) {
      setStatusMsg(err instanceof Error ? err.message : "Failed to save Notepad");
    } finally {
      setNotepadSaving(false);
    }
  };

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "s" && viewMode === "notepad") {
        e.preventDefault();
        void saveNotepad();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [viewMode, notepadDraft, activeIndex, piece]);

  const visibleRows = useMemo(() => {
    const all = piece?.rows ?? [];
    if (statusFilter === "all") return all;
    return all.filter((r) => r.status === statusFilter);
  }, [piece, statusFilter]);

  const statusCounts = useMemo(() => {
    const counts = { all: 0, green: 0, yellow: 0, purple: 0, red: 0 };
    for (const r of piece?.rows ?? []) {
      counts.all += 1;
      if (r.status === "green") counts.green += 1;
      else if (r.status === "yellow") counts.yellow += 1;
      else if (r.status === "purple") counts.purple += 1;
      else if (r.status === "red") counts.red += 1;
    }
    return counts;
  }, [piece]);

  const filteredPieces = useMemo(() => {
    const q = chapterQuery.trim().toLowerCase();
    if (!q) return pieces;
    return pieces.filter(
      (p) =>
        p.label.toLowerCase().includes(q) ||
        (p.sidebar_label || "").toLowerCase().includes(q) ||
        (p.output_name || "").toLowerCase().includes(q),
    );
  }, [pieces, chapterQuery]);

  const notepadDirty = !!piece && notepadDraft !== piece.notepad_text;

  // Untagged text (outside any paragraph/heading tag) is flagged above the Notepad's plain text
  const untaggedRows = useMemo(() => (piece?.rows ?? []).filter((r) => r.untagged), [piece]);
  const notepadRef = useRef<HTMLTextAreaElement>(null);
  const selectInNotepad = (text: string) => {
    const el = notepadRef.current;
    if (!el || !text) return;
    const at = notepadDraft.indexOf(text);
    if (at < 0) return;
    el.focus();
    el.setSelectionRange(at, at + text.length);
  };

  return (
    <div
      className={`fixed inset-0 z-50 flex items-center justify-center bg-black/65 backdrop-blur-sm ${maximized ? "p-0" : "p-2"}`}
      onMouseDown={(e) => e.target === e.currentTarget && onClose()}
    >
      <div
        className={`flex flex-col overflow-hidden border border-hairline-strong bg-canvas shadow-[var(--shadow-lg)] ${
          maximized ? "h-screen w-screen rounded-none" : "h-[96vh] w-[98vw] max-w-[1800px] rounded-[12px]"
        }`}
      >
        {/* Top Window Bar */}
        <div className="flex items-center justify-between gap-3 border-b border-hairline bg-card px-5 py-2.5">
          <div className="flex min-w-0 items-center gap-3">
            <div className="min-w-0">
              <div className="truncate text-[14.5px] font-semibold text-fg">
                SDLXLIFF Source → Output Review
              </div>
              {piece && (
                <div className="mt-0.5 truncate font-mono text-[12px] text-accent">
                  {piece.header || `${piece.label} · ${piece.output_name}`}
                </div>
              )}
            </div>
            {pieces.length > 1 && (
              <div className="ml-2 flex items-center gap-1">
                <button
                  type="button"
                  disabled={activeIndex <= 0}
                  onClick={() => void selectChapter(Math.max(0, activeIndex - 1))}
                  title="Previous chapter"
                  className="inline-flex items-center gap-0.5 rounded-[6px] border border-hairline bg-field px-2 py-1 text-[11.5px] font-medium text-fg hover:bg-card-hover disabled:opacity-35"
                >
                  <ChevronLeft size={13} /> Prev
                </button>
                <button
                  type="button"
                  disabled={activeIndex >= pieces.length - 1}
                  onClick={() => void selectChapter(Math.min(pieces.length - 1, activeIndex + 1))}
                  title="Next chapter"
                  className="inline-flex items-center gap-0.5 rounded-[6px] border border-hairline bg-field px-2 py-1 text-[11.5px] font-medium text-fg hover:bg-card-hover disabled:opacity-35"
                >
                  Next <ChevronRight size={13} />
                </button>
              </div>
            )}
          </div>
          <div className="flex items-center gap-2">
            {piece?.output_path && (
              <button
                type="button"
                onClick={() => void revealPath(piece.output_path)}
                className="flex items-center gap-1.5 rounded-[7px] border border-hairline bg-field px-2.5 py-1.5 text-[12px] font-medium text-fg hover:bg-card-hover"
              >
                <FolderOpen size={13} /> Reveal File
              </button>
            )}
            <button
              type="button"
              onClick={() => setMaximized((m) => !m)}
              title={maximized ? "Restore window size" : "Maximize"}
              className="flex items-center justify-center rounded-[7px] border border-hairline bg-field p-1.5 text-fg hover:bg-card-hover"
            >
              {maximized ? <Minimize2 size={13} /> : <Maximize2 size={13} />}
            </button>
            <button
              type="button"
              onClick={onClose}
              className="rounded-[7px] border border-hairline bg-field px-3 py-1.5 text-[12px] font-medium text-fg hover:bg-card-hover"
            >
              Close
            </button>
          </div>
        </div>

        {/* Main Body: Left Chapter Sidebar + Right Review Workspace */}
        <div className="flex min-h-0 flex-1">
          {/* Left Chapter Sidebar */}
          <aside className="flex w-[220px] shrink-0 flex-col border-r border-hairline bg-sidebar">
            <div className="border-b border-hairline px-3 py-2 space-y-1.5">
              <div className="text-[11px] font-semibold uppercase tracking-wider text-muted">
                Chapters ({pieces.length})
              </div>
              <div className="relative">
                <Search size={12} className="pointer-events-none absolute left-2.5 top-1/2 -translate-y-1/2 text-muted" />
                <input
                  type="text"
                  value={chapterQuery}
                  onChange={(e) => setChapterQuery(e.target.value)}
                  placeholder="Jump to chapter…"
                  className="h-7 w-full rounded-[6px] border border-hairline bg-field pl-7 pr-2 text-[11.5px] text-fg outline-none focus:border-accent"
                />
              </div>
            </div>
            <div className="flex-1 overflow-y-auto p-1.5 space-y-0.5">
              {filteredPieces.map((p) => {
                const active = p.index === activeIndex;
                return (
                  <button
                    key={p.index}
                    type="button"
                    onClick={() => void selectChapter(p.index)}
                    data-testid="sdl-chapter-entry"
                    title={p.sidebar_label ? `${p.sidebar_label} ${p.label}` : p.label}
                    className={`flex w-full flex-col items-stretch gap-0 rounded-[7px] px-2.5 py-1.5 text-left font-mono text-[11.5px] transition-colors ${
                      active
                        ? "bg-accent-soft font-semibold ring-1 ring-accent/40"
                        : "hover:bg-card-hover"
                    } ${STATUS_TEXT[p.status_color] ?? "text-fg"}`}
                  >
                    {/* PySide6's list entry: [OPF position] Ch.N | source units -> output units */}
                    {p.sidebar_label ? (
                      <>
                        <span className="truncate" data-testid="sdl-chapter-counter">{p.sidebar_label}</span>
                        <span className="truncate text-[10.5px] font-normal opacity-70">{p.label}</span>
                      </>
                    ) : (
                      <span className="truncate">{p.label}</span>
                    )}
                  </button>
                );
              })}
            </div>
            <div className="border-t border-hairline px-3.5 py-2 text-[11px] text-muted truncate">
              {statusMsg || `${pieces.length} SDLXLIFF sidecar(s)`}
            </div>
          </aside>

          {/* Right Review Pane */}
          <div className="flex min-w-0 flex-1 flex-col">
            {/* Toolbar: Status Legend + MT Preview + Flag Inaccurate + Mode + Refresh */}
            <div className="flex flex-wrap items-center justify-between gap-2.5 border-b border-hairline bg-card/60 px-4 py-2.5">
              <div className="flex flex-wrap items-center gap-1.5 text-[11.5px]">
                {([
                  ["all", "All", statusCounts.all, "text-fg", ""],
                  ["green", "Ok", statusCounts.green, "text-emerald-500", "bg-emerald-500"],
                  ["yellow", "Density / Tag", statusCounts.yellow, "text-amber-500", "bg-amber-500"],
                  ["purple", "MT", statusCounts.purple, "text-violet-400", "bg-violet-500"],
                  ["red", "Flagged / Empty", statusCounts.red, "text-rose-500", "bg-rose-500"],
                ] as Array<[StatusFilter, string, number, string, string]>).map(([id, label, count, cls, dotCls]) => (
                  <button
                    key={id}
                    type="button"
                    onClick={() => setStatusFilter(id)}
                    className={`inline-flex items-center gap-1.5 rounded-[6px] px-2.5 py-1 font-medium tabular-nums transition-colors ${cls} ${
                      statusFilter === id ? "bg-card ring-1 ring-hairline-strong shadow-sm" : "opacity-80 hover:opacity-100 hover:bg-card-hover"
                    }`}
                  >
                    {dotCls && <span className={`h-2 w-2 shrink-0 rounded-full ${dotCls}`} />}
                    <span>{label}</span>
                    <span className="opacity-75">({count})</span>
                  </button>
                ))}
              </div>

              <div className="flex flex-wrap items-center gap-2">
                <button
                  type="button"
                  disabled={!piece || mtBusyRow !== null}
                  onClick={() => void generateMtPreview()}
                  className="flex items-center gap-1.5 rounded-[7px] border border-sky-500/35 bg-sky-500/12 px-2.5 py-1.5 text-[12px] font-medium text-sky-400 hover:bg-sky-500/20 disabled:opacity-40"
                >
                  {mtBusyRow === "all" ? <RefreshCw size={12} className="animate-spin" /> : <Globe size={12} />}
                  Generate Machine Translation Preview
                </button>
                <MtSettingsPanel api={api} onStatus={setStatusMsg} />
                <button
                  type="button"
                  disabled={!piece || flagBusy}
                  onClick={() => void flagInaccurate()}
                  className="flex items-center gap-1.5 rounded-[7px] border border-violet-500/35 bg-violet-500/12 px-2.5 py-1.5 text-[12px] font-medium text-violet-400 hover:bg-violet-500/20 disabled:opacity-40"
                >
                  {flagBusy ? <RefreshCw size={12} className="animate-spin" /> : <Flag size={12} />}
                  Flag Inaccurate
                </button>

                <div role="tablist" className="inline-flex rounded-[7px] border border-hairline bg-field p-0.5">
                  {([
                    ["cards", "Cards"],
                    ["compact", "Compact"],
                    ["notepad", "Notepad"],
                  ] as Array<[ViewMode, string]>).map(([m, label]) => (
                    <button
                      key={m}
                      type="button"
                      role="tab"
                      aria-selected={viewMode === m}
                      onClick={() => setViewMode(m)}
                      className={`rounded-[5px] px-2.5 py-1 text-[11.5px] font-medium transition-colors ${
                        viewMode === m ? "bg-card text-fg shadow-sm" : "text-muted hover:text-fg"
                      }`}
                    >
                      {label}
                    </button>
                  ))}
                </div>

                <button
                  type="button"
                  disabled={refreshBusy}
                  onClick={() => void openSession(true)}
                  className="flex items-center gap-1.5 rounded-[7px] border border-hairline bg-card px-2.5 py-1.5 text-[12px] font-medium text-fg hover:bg-card-hover disabled:opacity-40"
                >
                  <RefreshCw size={12} className={refreshBusy ? "animate-spin" : ""} /> Refresh
                </button>
              </div>
            </div>

            {/* Content Area */}
            <div className="flex min-h-0 flex-1 flex-col overflow-hidden">
              {loading ? (
                <div className="flex flex-1 flex-col items-center justify-center gap-2 text-muted">
                  <RefreshCw size={20} className="animate-spin text-accent" />
                  <div className="text-[13px]">Loading / generating SDLXLIFF sidecars…</div>
                </div>
              ) : error ? (
                <div className="flex flex-1 flex-col items-center justify-center gap-2 p-6 text-center">
                  <div className="text-[14px] font-medium text-danger">{error}</div>
                </div>
              ) : !piece ? (
                <div className="flex flex-1 items-center justify-center text-[13px] text-muted">
                  No translated chapters found in this output folder yet.
                </div>
              ) : viewMode === "notepad" ? (
                <div className="flex min-h-0 flex-1 flex-col gap-3 p-4">
                  <div className="flex items-center justify-between text-[12px] text-muted">
                    <span>
                      Notepad Mode — edit flowing prose cleanly (blank lines separate paragraphs). Saves to both SDLXLIFF &amp; HTML.
                    </span>
                    <button
                      type="button"
                      disabled={!notepadDirty || notepadSaving}
                      onClick={() => void saveNotepad()}
                      className="flex items-center gap-1.5 rounded-[7px] bg-accent px-3 py-1.5 text-[12px] font-medium text-[var(--accent-fg)] hover:opacity-95 disabled:opacity-40"
                    >
                      {notepadSaved ? <Check size={13} /> : <Save size={13} />}
                      {notepadSaving ? "Saving…" : notepadSaved ? "Saved" : "Save Notepad (⌘S)"}
                    </button>
                  </div>
                  {untaggedRows.length > 0 && (
                    <div
                      data-testid="sdl-notepad-untagged"
                      className="flex flex-col gap-1.5 rounded-[8px] border border-amber-500/35 bg-amber-500/8 px-3 py-2 text-[12px]"
                    >
                      <span className="text-amber-400">
                        Text outside any tag in this chapter (click to select it below):
                      </span>
                      {untaggedRows.map((row) => (
                        <button
                          key={row.row_index}
                          type="button"
                          onClick={() => selectInNotepad(row.target)}
                          className="flex min-w-0 items-center gap-2 text-left hover:opacity-90"
                        >
                          <span className="shrink-0 font-mono text-[11.5px] font-semibold text-rose-500">
                            {row.tag_label} {htmlCounterLabel(row)}
                          </span>
                          <span className="shrink-0 rounded-[6px] border border-amber-500/35 bg-amber-500/10 px-2 py-0.5 text-[11.5px] font-semibold text-amber-400">
                            {UNTAGGED_TEXT}
                          </span>
                          <span className="truncate text-fg/85">{row.target}</span>
                        </button>
                      ))}
                    </div>
                  )}
                  <textarea
                    ref={notepadRef}
                    value={notepadDraft}
                    onChange={(e) => setNotepadDraft(e.target.value)}
                    className="h-full w-full flex-1 resize-none rounded-[10px] border border-hairline bg-field p-5 text-[14.5px] leading-[1.8] text-fg outline-none focus:border-accent"
                  />
                </div>
              ) : (
                <div className="flex-1 overflow-y-auto p-4 space-y-2.5">
                  {visibleRows.length === 0 ? (
                    <div className="py-16 text-center text-[13px] text-muted">
                      No rows match the selected status filter.
                    </div>
                  ) : (
                    visibleRows.map((row) => {
                      const val = rowDrafts[row.row_index] ?? row.target;
                      const isDirty = val !== row.target;
                      const canUndo = val !== row.target_original || row.target !== row.target_original;
                      const compact = viewMode === "compact";
                      return (
                        <div
                          key={row.row_index}
                          className={`flex items-stretch gap-3 rounded-[10px] border bg-card transition-colors ${
                            STATUS_BORDER[row.status] ?? "border-hairline"
                          } ${compact ? "px-3 py-2" : "px-4 py-3"}`}
                        >
                          {/* Tag Badge */}
                          <div
                            title={row.reason || row.status}
                            className={`flex w-16 shrink-0 flex-col items-center justify-center font-mono text-[12px] font-semibold ${
                              STATUS_TEXT[row.status] ?? "text-muted"
                            }`}
                          >
                            <span>{row.tag_label}</span>
                            <HtmlCounter row={row} />
                            <span className={`mt-1.5 h-2 w-2 rounded-full ${STATUS_DOT[row.status] ?? "bg-muted"}`} />
                          </div>

                          {/* Source + Editable Target + MT Preview */}
                          <div className="flex min-w-0 flex-1 flex-col gap-2">
                            <div className="whitespace-pre-wrap text-[13px] leading-relaxed text-fg/85">
                              {row.untagged && !row.source ? (
                                <span className="italic text-muted">
                                  (no source text: this output text sits outside any tag)
                                </span>
                              ) : (
                                <HighlightedSource
                                  text={row.source}
                                  tokens={(row.issues ?? [])
                                    .filter((i) => i.category === "glossary" && i.token)
                                    .map((i) => i.token)}
                                />
                              )}
                            </div>
                            <AutoGrowTextarea
                              compact={compact}
                              value={val}
                              onChange={(next) =>
                                setRowDrafts((prev) => ({ ...prev, [row.row_index]: next }))
                              }
                              onBlur={() => void commitRow(row)}
                              onSaveShortcut={() => void commitRow(row)}
                              className={`w-full overflow-hidden resize-none rounded-[7px] border border-hairline bg-field px-3 text-[13.5px] leading-relaxed text-fg outline-none focus:border-accent ${
                                compact ? "py-1.5" : "py-2"
                              }`}
                            />
                            {row.mt_preview && (
                              <div className="rounded-[6px] border border-sky-500/25 bg-sky-500/8 px-3 py-1.5 text-[12px] leading-relaxed text-fg/85">
                                <span className="mr-1.5 font-semibold text-sky-400">MT Preview:</span>
                                {row.mt_preview}
                              </div>
                            )}
                            {row.mt_error && !row.mt_preview && (
                              <div className="text-[11.5px] text-warn">MT Preview: {row.mt_error}</div>
                            )}
                            {(row.issues?.length ?? 0) > 0 ? (
                              <div className="flex flex-wrap items-center gap-1.5">
                                {(row.issues ?? []).map((iss) => {
                                  const isGlossary = iss.category === "glossary";
                                  const copyKey = `${row.row_index}:${iss.id}`;
                                  return (
                                    <span
                                      key={iss.id}
                                      className={`inline-flex items-center gap-1.5 rounded-[6px] border px-2 py-0.5 text-[11.5px] ${
                                        isGlossary
                                          ? "border-rose-500/35 bg-rose-500/10 text-fg"
                                          : "border-amber-500/35 bg-amber-500/10 text-amber-400"
                                      }`}
                                    >
                                      <span className={`font-semibold ${isGlossary ? "text-rose-400" : "text-amber-400"}`}>
                                        {isGlossary ? "Glossary" : iss.label}
                                      </span>
                                      {iss.token && (
                                        <span className="rounded bg-rose-500/20 px-1 font-mono text-[11px] text-rose-300">
                                          {iss.token}
                                        </span>
                                      )}
                                      {iss.expected && (
                                        <>
                                          <span className="text-muted">→</span>
                                          <span className="font-medium text-emerald-400">{iss.expected}</span>
                                          <button
                                            type="button"
                                            title={`Copy "${iss.expected}"`}
                                            onClick={() => copyTerm(iss.expected, copyKey)}
                                            className="ml-0.5 rounded p-0.5 text-muted hover:bg-card-hover hover:text-fg"
                                          >
                                            {copiedTerm === copyKey ? <Check size={10} className="text-ok" /> : <Copy size={10} />}
                                          </button>
                                        </>
                                      )}
                                    </span>
                                  );
                                })}
                              </div>
                            ) : row.reason && row.status !== "green" ? (
                              <div className={`text-[11.5px] ${STATUS_TEXT[row.status] ?? "text-muted"}`}>
                                {row.reason}
                              </div>
                            ) : null}
                          </div>

                          {/* Per-Row Actions Column (matches legacy right buttons) */}
                          <div className="flex w-[190px] shrink-0 flex-col justify-center gap-1.5">
                            {isDirty && (
                              <button
                                type="button"
                                disabled={savingRow === row.row_index}
                                onClick={() => void commitRow(row)}
                                className="flex items-center justify-center gap-1.5 rounded-[6px] bg-accent px-2.5 py-1 text-[11.5px] font-medium text-[var(--accent-fg)] hover:opacity-95"
                              >
                                <Save size={11} /> Save Row
                              </button>
                            )}
                            <button
                              type="button"
                              disabled={!canUndo || savingRow === row.row_index}
                              onClick={() => void undoRow(row)}
                              className="flex items-center justify-center gap-1.5 rounded-[6px] border border-hairline bg-field px-2.5 py-1 text-[11.5px] font-medium text-fg hover:bg-card-hover disabled:opacity-40"
                            >
                              <RotateCcw size={11} /> Undo All Edits
                            </button>
                            <button
                              type="button"
                              disabled={mtBusyRow !== null}
                              onClick={() => void generateMtPreview(row.row_index)}
                              className="flex items-center justify-center gap-1.5 rounded-[6px] border border-sky-500/30 bg-sky-500/10 px-2.5 py-1 text-[11.5px] font-medium text-sky-400 hover:bg-sky-500/20 disabled:opacity-40"
                            >
                              {mtBusyRow === row.row_index ? (
                                <RefreshCw size={11} className="animate-spin" />
                              ) : (
                                <Globe size={11} />
                              )}
                              Generate Preview
                            </button>
                            <button
                              type="button"
                              disabled={!row.mt_preview || savingRow === row.row_index}
                              onClick={() => void injectMt(row.row_index)}
                              className="flex items-center justify-center gap-1.5 rounded-[6px] border border-hairline bg-field px-2.5 py-1 text-[11.5px] font-medium text-fg hover:border-accent/50 hover:text-accent disabled:opacity-40"
                            >
                              <Sparkles size={11} /> Inject Machine Translation
                            </button>
                          </div>
                        </div>
                      );
                    })
                  )}
                </div>
              )}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
