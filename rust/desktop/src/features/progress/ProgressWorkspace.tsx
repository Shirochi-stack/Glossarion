import { memo, useCallback, useDeferredValue, useEffect, useMemo, useRef, useState } from "react";
import { useVirtualizer } from "@tanstack/react-virtual";
import { AlertCircle, BookMarked, BookOpen, Check, CheckCircle2, Clock, Eye, EyeOff, FileEdit, FolderOpen, Replace, RotateCcw, Save, Search, Sparkles, Star, X } from "lucide-react";
import { useShallow } from "zustand/react/shallow";
import type { ProgressChapter, ProgressChunkRow, ProgressFileData, ProgressView, SdlxliffSegment, VideoProgress } from "../../lib/api";
import { isVideoOrAudio, revealPath } from "../../lib/platform";
import { useSettings } from "../../state/settings";
import { useWorkspace } from "../../state/workspace";
import { canUpdateEpub } from "../library/UpdateEpub";
import { VideoPage } from "../video/VideoPage";
import { SdlxliffReviewModal } from "./SdlxliffReviewModal";
import { HALGAKOS_ICON, UPDATE_TAB_TITLE, UpdateEpubTab } from "./UpdateEpubTab";

type Filter = "all" | "completed" | "ignored" | "refined" | "glossary" | "failed" | "pending";
type EditorMode = "notepad" | "bilingual" | "raw";
type PmTab = "translation" | "update";

const VIRTUALIZE_THRESHOLD = 100;
const CHAPTER_ROW_HEIGHT = 58;

/** An ignored QA failure: still qa_failed (its issues kept), but treated as completed. */
export function isQaIgnored(ch: ProgressChapter): boolean {
  return Boolean(ch.qa_ignored) && ch.status === "qa_failed";
}

/** QA-failed and not ignored: what "Ignore QA failure" and Fix QA act on. */
export function isQaFailedNotIgnored(ch: ProgressChapter): boolean {
  return (ch.status === "qa_failed" || ch.qa_failed) && !isQaIgnored(ch);
}

function formatChapterStatus(raw?: string): string {
  const s = (raw || "pending").trim().toLowerCase();
  if (s === "qa_failed") return "QA Failed";
  if (s === "in_progress" || s === "running" || s === "translating") return "In Progress";
  if (s === "pending" || s === "queued") return "Pending";
  if (s === "skipped") return "Skipped";
  if (s === "completed") return "Done";
  if (s === "failed" || s === "error") return "Failed";
  return s.replace(/_/g, " ").replace(/\b\w/g, (m) => m.toUpperCase());
}

function StatusBadge({ status, qaFailed = false }: { status: string; qaFailed?: boolean }) {
  if (status === "completed" && !qaFailed) {
    return (
      <span className="inline-flex items-center gap-1 rounded-full bg-ok/15 px-2.5 py-0.5 text-[11.5px] font-medium text-ok">
        <CheckCircle2 size={11} /> Done
      </span>
    );
  }
  if (status === "failed" || status === "qa_failed" || qaFailed) {
    return (
      <span className="inline-flex items-center gap-1 rounded-full bg-danger/15 px-2.5 py-0.5 text-[11.5px] font-medium text-danger">
        <AlertCircle size={11} /> {status === "qa_failed" || qaFailed ? "QA Failed" : "Failed"}
      </span>
    );
  }
  return (
    <span className="inline-flex items-center gap-1 rounded-full bg-warn/15 px-2.5 py-0.5 text-[11.5px] font-medium text-warn">
      <Clock size={11} /> {formatChapterStatus(status)}
    </span>
  );
}

/** One request of a game file, below the file's row. */
const ChunkRow = memo(function ChunkRow({
  chunk,
  isSel,
  showModel,
  onToggle,
}: {
  chunk: ProgressChunkRow;
  isSel: boolean;
  showModel: boolean;
  onToggle: (key: string) => void;
}) {
  return (
    <div
      onClick={() => onToggle(chunk.key)}
      className={`grid grid-cols-[36px_1.8fr_148px_1fr_72px_124px] items-center border-t border-[var(--hairline)] px-4 py-1.5 text-[12px] transition-colors ${
        isSel ? "bg-accent-soft" : "bg-field/40 hover:bg-card-hover"
      }`}
    >
      <span />
      <label className="flex min-w-0 items-center gap-2 pl-3 text-muted" onClick={(e) => e.stopPropagation()}>
        <input
          type="checkbox"
          checked={isSel}
          onChange={() => onToggle(chunk.key)}
          className="h-3.5 w-3.5 accent-[var(--accent)]"
        />
        <span className="truncate">{`Chunk ${chunk.number}/${chunk.total}`}</span>
      </label>
      <div className="flex items-center">
        <StatusBadge status={chunk.status} />
      </div>
      <div className="truncate pr-3 text-muted">{(showModel && chunk.model) || "—"}</div>
    </div>
  );
});

const ChapterRow = memo(function ChapterRow({
  ch,
  isSel,
  filter,
  showModel,
  onToggle,
  onEdit,
  onRead,
}: {
  ch: ProgressChapter;
  isSel: boolean;
  filter: Filter;
  /** Show model info in the chapter list (retranslation_show_model_info) */
  showModel: boolean;
  onToggle: (key: string) => void;
  onEdit: (ch: ProgressChapter) => void;
  onRead: (ch: ProgressChapter) => void;
}) {
  const ignored = isQaIgnored(ch);
  return (
    <div
      onClick={() => onToggle(ch.key)}
      data-qa-ignored={ignored ? "true" : undefined}
      className={`grid grid-cols-[36px_1.8fr_148px_1fr_72px_124px] items-center px-4 py-3 text-[13px] transition-colors ${
        isSel ? "bg-accent-soft" : ignored ? "bg-qa-ignored/10 hover:bg-qa-ignored/15" : "hover:bg-card-hover"
      }`}
    >
      <input
        type="checkbox"
        checked={isSel}
        onChange={() => onToggle(ch.key)}
        onClick={(e) => e.stopPropagation()}
        className="h-4 w-4 accent-[var(--accent)]"
      />
      <div className="min-w-0 pr-3">
        <div className="flex items-center gap-1.5">
          <span className="truncate font-medium text-fg">{ch.title}</span>
          {ch.refinement_status === "refined" && (
            <span title="Refined via Multipass" className="inline-flex shrink-0 text-amber-400">
              <Star size={13} fill="currentColor" />
            </span>
          )}
        </div>
        <div className="truncate font-mono text-[11px] text-muted">{ch.subtitle || ch.key}</div>
      </div>
      <div className="flex items-center">
        {filter === "glossary" ? (
          <span
            title={[
              ch.glossary_terms && ch.glossary_terms > 0
                ? `Glossary extracted (${ch.glossary_terms} terms)`
                : "Glossary extracted",
              ch.glossary_model ? `Model: ${ch.glossary_model}` : "",
            ]
              .filter(Boolean)
              .join(" · ")}
            className="inline-flex items-center gap-1 rounded-full bg-sky-500/15 px-2.5 py-0.5 text-[11.5px] font-medium text-sky-500"
          >
            <BookMarked size={11} /> Glossary
          </span>
        ) : filter === "refined" ? (
          ch.refinement_status === "failed" ? (
            <span
              title={ch.refinement_error || "Refinement failed"}
              className="inline-flex items-center gap-1 rounded-full bg-danger/15 px-2.5 py-0.5 text-[11.5px] font-medium text-danger"
            >
              <AlertCircle size={11} /> Refine Err
            </span>
          ) : (
            <span className="inline-flex items-center gap-1 rounded-full bg-amber-500/15 px-2.5 py-0.5 text-[11.5px] font-medium text-amber-500">
              <Star size={11} fill="currentColor" /> Refined
            </span>
          )
        ) : ignored ? (
          <span
            title={ch.qa_issues.length > 0 ? `QA failed (ignored): ${ch.qa_issues.join(" · ")}` : "QA failed (ignored)"}
            className="inline-flex items-center gap-1 whitespace-nowrap rounded-full bg-qa-ignored/15 px-2 py-0.5 text-[11px] font-medium text-qa-ignored"
          >
            <EyeOff size={11} /> QA failed (ignored)
          </span>
        ) : (
          <StatusBadge status={ch.status} qaFailed={ch.qa_failed} />
        )}
      </div>
      <div className="truncate pr-3 text-[12px] text-muted">
        {filter === "glossary"
          ? (showModel && ch.glossary_model) || "—"
          : filter === "refined"
            ? (showModel && (ch.refinement_model || ch.model)) || "—"
            : ch.qa_issues.length > 0
              ? ch.qa_issues.join(" · ")
              : ["pending", "queued", "not_started"].includes((ch.status || "pending").trim().toLowerCase())
                ? "—"
                : (showModel && ch.model) || "—"}
      </div>
      <div className="text-right font-mono text-[12px] text-muted tabular-nums">
        {ch.chunks > 0 ? ch.chunks : "1"}
      </div>
      <div className="flex justify-end gap-1.5">
        {/\.x?html?$/i.test(ch.output_file) && (
          <button
            type="button"
            aria-label={`Open ${ch.title} in EPUB Studio`}
            title="Open in EPUB Studio (the original page while there is no translated file)"
            onClick={(e) => {
              e.stopPropagation();
              onRead(ch);
            }}
            className="inline-flex items-center rounded-[6px] border border-hairline bg-card px-1.5 py-1 text-fg hover:border-accent/50 hover:text-accent"
          >
            <BookOpen size={13} />
          </button>
        )}
        <button
          type="button"
          onClick={(e) => {
            e.stopPropagation();
            onEdit(ch);
          }}
          title={/\.js(on)?$/.test(ch.output_file) ? "Open the translated file" : "Open SDLXLIFF Source → Output Review"}
          className="inline-flex items-center gap-1 rounded-[6px] border border-hairline bg-card px-2.5 py-1 text-[11.5px] font-medium text-fg hover:border-accent/50 hover:text-accent"
        >
          <FileEdit size={12} /> Edit
        </button>
      </div>
    </div>
  );
});

export function ProgressWorkspace() {
  const { api, books, activeBookPath, progressBookPath, jobState, progressVersion, runJob } = useWorkspace(
    useShallow((s) => ({
      api: s.api,
      books: s.books,
      activeBookPath: s.activeBookPath,
      progressBookPath: s.progressBookPath,
      jobState: s.currentJob?.state ?? null,
      progressVersion: s.progressVersion,
      runJob: s.runJob,
    })),
  );
  const [data, setData] = useState<ProgressView | null>(null);
  const [filter, setFilter] = useState<Filter>("all");
  const [query, setQuery] = useState("");
  const [selected, setSelected] = useState<Set<string>>(() => new Set());
  const [busy, setBusy] = useState(false);
  const [notice, setNotice] = useState("");
  const [reviewOpenKey, setReviewOpenKey] = useState<string | null>(null);
  const [replaceOpen, setReplaceOpen] = useState(false);
  const [findText, setFindText] = useState("");
  const [replaceText, setReplaceText] = useState("");
  const [replaceRegex, setReplaceRegex] = useState(false);
  const [replaceCase, setReplaceCase] = useState(false);
  const [replaceBusy, setReplaceBusy] = useState(false);
  const [replacePreview, setReplacePreview] = useState("");
  // "Show model info" (retranslation_show_model_info, on by default) and "Manual editing"
  // (retranslation_manual_editing, off by default): PySide6's Progress Manager checkboxes, saved across sessions.
  const settingsConfig = useSettings((st) => st.config);
  const setSetting = useSettings((st) => st.setValue);
  const showModelInfo = settingsConfig.retranslation_show_model_info === undefined || Boolean(settingsConfig.retranslation_show_model_info);
  const manualEditing = Boolean(settingsConfig.retranslation_manual_editing ?? false);

  // Translation / SDLXLIFF / Notepad Editor Modal
  const [editingChapter, setEditingChapter] = useState<ProgressChapter | null>(null);
  const [editorFile, setEditorFile] = useState<ProgressFileData | null>(null);
  const [editorMode, setEditorMode] = useState<EditorMode>("notepad");
  const [editorContent, setEditorContent] = useState("");
  const [notepadText, setNotepadText] = useState("");
  const [segments, setSegments] = useState<SdlxliffSegment[]>([]);
  const [editorLoading, setEditorLoading] = useState(false);
  const [editorSaving, setEditorSaving] = useState(false);
  const [editorSaved, setEditorSaved] = useState(false);
  const [editorError, setEditorError] = useState<string | null>(null);

  const progressTarget = progressBookPath || activeBookPath;
  const progressBook = useMemo(
    () =>
      books.find(
        (b) => b.path === progressTarget || b.source_path === progressTarget || b.output_folder === progressTarget,
      ),
    [books, progressTarget],
  );
  // A video or audio file has a page of its own (its steps) and one per language (that language's batches).
  const bookPath = progressBook?.source_path || progressBook?.path || "";
  const videoPath = isVideoOrAudio(bookPath) ? bookPath : "";
  const [video, setVideo] = useState<VideoProgress | null>(null);
  const [videoTab, setVideoTab] = useState("");
  const [videoVersion, setVideoVersion] = useState(0);
  useEffect(() => {
    setVideo(null);
    setVideoTab("");
  }, [videoPath]);
  useEffect(() => {
    if (!api || !videoPath) return;
    let current = true;
    void api.videoProgress(videoPath).then((res) => current && setVideo(res)).catch(() => {});
    return () => {
      current = false;
    };
  }, [api, videoPath, jobState, progressVersion, videoVersion]);
  const videoLanguages = videoPath ? (video?.stages ?? []).filter((r) => r.kind === "language" && r.book_id) : [];
  const language = videoLanguages.find((r) => r.book_id === videoTab)?.book_id ?? "";
  const activeFolder = videoPath ? language : progressBook?.output_folder;
  // "📖 Translation" / "+ Update EPUB" (EPUB books only). The Update EPUB tab builds on first open.
  const [pmTab, setPmTab] = useState<PmTab>("translation");
  const [updateTabOpened, setUpdateTabOpened] = useState(false);
  const hasUpdateTab = canUpdateEpub(progressBook);
  const tab: PmTab = hasUpdateTab ? pmTab : "translation";

  const loadSeqRef = useRef(0);
  const lastFolderRef = useRef<string | undefined>(undefined);
  const listScrollRef = useRef<HTMLDivElement>(null);

  const load = useCallback(
    (clearSelection = false) => {
      if (!api || activeFolder === "") return; // a video's own page is open
      const seq = ++loadSeqRef.current;
      void api.progress(activeFolder).then((res) => {
        if (seq !== loadSeqRef.current) return;
        setData(res);
        if (clearSelection) {
          setSelected(new Set());
        } else {
          // Prune any selected keys that no longer exist while keeping active user selection intact
          const valid = new Set(
            (res.chapters ?? []).flatMap((c) => [c.key, ...(c.chunk_rows ?? []).map((chunk) => chunk.key)]),
          );
          setSelected((prev) => {
            if (prev.size === 0) return prev;
            let changed = false;
            const next = new Set<string>();
            for (const k of prev) {
              if (valid.has(k)) next.add(k);
              else changed = true;
            }
            return changed ? next : prev;
          });
        }
      });
    },
    [api, activeFolder],
  );

  // Immediate fetch when switching books or mounting; debounced fetch on live job progress ticks
  useEffect(() => {
    const folderChanged = lastFolderRef.current !== activeFolder;
    lastFolderRef.current = activeFolder;
    if (folderChanged) {
      load(true);
      return;
    }
    const timer = window.setTimeout(() => load(false), 300);
    return () => window.clearTimeout(timer);
  }, [api, activeFolder, jobState, progressVersion, load]);

  const openEditor = async (ch: ProgressChapter, initialMode: EditorMode = "notepad") => {
    if (!api || !data?.folder) return;
    setEditingChapter(ch);
    setEditorMode(initialMode);
    setEditorFile(null);
    setEditorContent("");
    setNotepadText("");
    setSegments([]);
    setEditorError(null);
    setEditorSaved(false);
    setEditorLoading(true);
    try {
      const file = await api.getProgressFile(data.folder, ch.key);
      setEditorFile(file);
      setEditorContent(file.content);
      setNotepadText(file.notepad_text ?? file.content);
      setSegments(file.segments ?? []);
    } catch (err) {
      setEditorError(err instanceof Error ? err.message : "Could not open translated file for this chapter.");
    } finally {
      setEditorLoading(false);
    }
  };

  const editorDirty = useMemo(() => {
    if (!editorFile) return false;
    if (editorMode === "notepad") return notepadText !== (editorFile.notepad_text ?? editorFile.content);
    if (editorMode === "bilingual") {
      const orig = editorFile.segments ?? [];
      return orig.length !== segments.length || segments.some((s, i) => s.target !== orig[i]?.target);
    }
    return editorContent !== editorFile.content;
  }, [editorFile, editorMode, notepadText, segments, editorContent]);

  const saveEditor = async () => {
    if (!api || !data?.folder || !editingChapter || !editorFile) return;
    setEditorSaving(true);
    setEditorError(null);
    try {
      const res = await api.saveProgressFile(data.folder, editingChapter.key, editorContent, {
        mode: editorMode,
        notepad_text: editorMode === "notepad" ? notepadText : undefined,
        segments: editorMode === "bilingual" ? segments : undefined,
      });
      const nextHtml = res.content ?? editorContent;
      setEditorContent(nextHtml);
      const nextNotepad =
        editorMode === "bilingual"
          ? segments.map((s) => s.target.trim()).filter(Boolean).join("\n\n")
          : notepadText;
      setNotepadText(nextNotepad);
      setEditorFile((prev) =>
        prev
          ? {
              ...prev,
              content: nextHtml,
              notepad_text: nextNotepad,
              segments: editorMode === "bilingual" ? segments.map((s) => ({ ...s })) : prev.segments,
              path: res.path,
            }
          : prev,
      );
      setEditorSaved(true);
      setTimeout(() => setEditorSaved(false), 1800);
    } catch (err) {
      setEditorError(err instanceof Error ? err.message : "Failed to save file.");
    } finally {
      setEditorSaving(false);
    }
  };

  useEffect(() => {
    if (!editingChapter) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") setEditingChapter(null);
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "s") {
        e.preventDefault();
        void saveEditor();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [editingChapter, editorMode, editorContent, notepadText, segments, data?.folder]);

  /** An RPG Maker game: data files and their chunks; nothing of a book's HTML output applies. */
  const isGame = Boolean(data?.game);

  const deferredQuery = useDeferredValue(query);

  const rows = useMemo(() => {
    const all = data?.chapters ?? [];
    const q = deferredQuery.trim().toLowerCase();
    return all.filter((c) => {
      // Ignored QA failures are treated as completed (and have their own chip)
      if (filter === "completed" && !isQaIgnored(c) && (c.status !== "completed" || c.qa_failed)) return false;
      if (filter === "ignored" && !isQaIgnored(c)) return false;
      if (filter === "refined" && c.refinement_status !== "refined") return false;
      if (filter === "glossary" && !c.glossary_extracted) return false;
      if (filter === "failed" && c.status !== "failed" && !isQaFailedNotIgnored(c)) return false;
      if (filter === "pending" && (c.status === "completed" || c.status === "failed" || c.status === "qa_failed")) return false;
      if (q && !c.title.toLowerCase().includes(q) && !c.key.toLowerCase().includes(q)) return false;
      return true;
    });
  }, [data, filter, deferredQuery]);

  const useVirtual = rows.length > VIRTUALIZE_THRESHOLD;
  const rowVirtualizer = useVirtualizer({
    count: useVirtual ? rows.length : 0,
    getScrollElement: () => listScrollRef.current,
    estimateSize: () => CHAPTER_ROW_HEIGHT,
    overscan: 16,
  });

  const toggle = useCallback((key: string) => {
    setSelected((prev) => {
      const next = new Set(prev);
      if (next.has(key)) next.delete(key);
      else next.add(key);
      return next;
    });
  }, []);

  const handleEditRow = useCallback(
    (ch: ProgressChapter) => {
      const isArtifact =
        ch.key === "-1" ||
        ch.key === "-2" ||
        ch.key === "-3" ||
        /\.js(on)?$/.test(ch.output_file) || // a game's files: *.json, js/plugins.js
        ch.output_file.endsWith(".txt");
      if (isArtifact) void openEditor(ch, "raw");
      else setReviewOpenKey(ch.key);
    },
    [api, data?.folder],
  );

  const handleReadRow = useCallback((ch: ProgressChapter) => {
    if (data?.folder) useWorkspace.getState().openChapterInEpubStudio(data.folder, ch.key);
  }, [data?.folder]);

  const renderRow = (ch: ProgressChapter) => (
    <>
      <ChapterRow
        ch={ch}
        isSel={selected.has(ch.key)}
        filter={filter}
        showModel={showModelInfo}
        onToggle={toggle}
        onEdit={handleEditRow}
        onRead={handleReadRow}
      />
      {(ch.chunk_rows ?? []).map((chunk) => (
        <ChunkRow
          key={chunk.key}
          chunk={chunk}
          isSel={selected.has(chunk.key)}
          showModel={showModelInfo}
          onToggle={toggle}
        />
      ))}
    </>
  );

  const runChapterReplace = async (dryRun: boolean) => {
    if (!api || !data?.folder || !findText || typeof api.replaceProgressChapters !== "function") return;
    setReplaceBusy(true);
    setReplacePreview("");
    try {
      const res = await api.replaceProgressChapters({
        folder: data.folder,
        keys: selected.size > 0 ? Array.from(selected) : undefined,
        find: findText,
        replace: replaceText,
        is_regex: replaceRegex,
        case_sensitive: replaceCase,
        dry_run: dryRun,
      });
      if (dryRun) {
        setReplacePreview(
          `${res.total_replacements} match${res.total_replacements === 1 ? "" : "es"} across ${res.chapters_matched} chapter${res.chapters_matched === 1 ? "" : "s"}`,
        );
      } else {
        setNotice(
          `Replaced ${res.total_replacements} occurrence${res.total_replacements === 1 ? "" : "s"} across ${res.chapters_matched} chapter${res.chapters_matched === 1 ? "" : "s"} (HTML + SDLXLIFF updated).`,
        );
        setTimeout(() => setNotice(""), 5000);
        setReplacePreview("");
      }
    } catch (err) {
      setReplacePreview(err instanceof Error ? err.message : "Replace failed");
    } finally {
      setReplaceBusy(false);
    }
  };

  const markForRetranslation = async () => {
    if (!api || !data?.folder || selected.size === 0) return;
    const count = selected.size;
    setBusy(true);
    try {
      const updated = await api.resetProgress(data.folder, Array.from(selected), true);
      setData(updated);
      setSelected(new Set());
      const removed = updated.deleted_files ?? 0;
      const what = isGame ? "selected row" : "chapter";
      setNotice(
        `Reset ${count} ${what}${count === 1 ? "" : "s"} to Pending${
          removed > 0 ? ` and removed ${removed} file${removed === 1 ? "" : "s"} from disk` : ""
        }.`,
      );
      setTimeout(() => setNotice(""), 4500);
    } finally {
      setBusy(false);
    }
  };

  // "Ignore QA failure" / "Unignore": only the selected rows that qualify are sent.
  const selectedRows = useMemo(
    () => (data?.chapters ?? []).filter((c) => selected.has(c.key)),
    [data, selected],
  );
  const ignoreKeys = useMemo(
    () => selectedRows.filter((c) => c.status === "qa_failed" && !isQaIgnored(c)).map((c) => c.key),
    [selectedRows],
  );
  const unignoreKeys = useMemo(() => selectedRows.filter(isQaIgnored).map((c) => c.key), [selectedRows]);

  const setQaIgnored = async (ignored: boolean) => {
    const keys = ignored ? ignoreKeys : unignoreKeys;
    if (!api || !data?.folder || keys.length === 0) return;
    setBusy(true);
    try {
      const res = await api.setProgressQaIgnored(data.folder, keys, ignored);
      const n = res.changed;
      setNotice(
        ignored
          ? `Ignored the QA failure of ${n} chapter${n === 1 ? "" : "s"} (kept as QA failed, treated as completed).`
          : `Unignored ${n} chapter${n === 1 ? "" : "s"}: back to QA failed.`,
      );
      setTimeout(() => setNotice(""), 4500);
      load(false);
    } catch (err) {
      setNotice(err instanceof Error ? err.message : "Could not update the QA status.");
      setTimeout(() => setNotice(""), 4500);
    } finally {
      setBusy(false);
    }
  };

  const s = data?.summary ?? {
    total: 0,
    completed: 0,
    failed: 0,
    in_progress: 0,
    pending: 0,
    qa_failed: 0,
    qa_ignored: 0,
    refined: 0,
    glossary_extracted: 0,
  };
  const ignoredCount = s.qa_ignored ?? (data?.chapters ?? []).filter(isQaIgnored).length;
  const refinedCount = s.refined ?? (data?.chapters ?? []).filter((c) => c.refinement_status === "refined").length;
  const glossaryCount = s.glossary_extracted ?? (data?.chapters ?? []).filter((c) => c.glossary_extracted).length;
  const pct = s.total > 0 ? Math.round((s.completed / s.total) * 1000) / 10 : 0;

  return (
    <div className="flex h-full flex-col bg-canvas">
      {hasUpdateTab && (
        <div role="tablist" aria-label="Progress Manager tabs" className="flex items-end gap-1 border-b border-hairline px-7 pt-2.5">
          {([
            ["translation", "📖 Translation"],
            ["update", UPDATE_TAB_TITLE],
          ] as Array<[PmTab, string]>).map(([id, label]) => (
            <button
              key={id}
              type="button"
              role="tab"
              aria-selected={tab === id}
              onClick={() => {
                if (id === "update") setUpdateTabOpened(true);
                setPmTab(id);
              }}
              className={`-mb-px flex items-center gap-1.5 rounded-t-[8px] border px-3.5 py-1.5 text-[12.5px] font-medium transition-colors ${
                tab === id
                  ? "border-hairline border-b-[var(--canvas)] bg-canvas text-fg"
                  : "border-transparent text-muted hover:text-fg"
              }`}
            >
              {id === "update" && <img src={HALGAKOS_ICON} alt="" aria-hidden="true" className="h-4 w-4 object-contain" draggable={false} />}
              {label}
            </button>
          ))}
        </div>
      )}
      {tab === "update" && api && progressBook && (
        <header className="border-b border-hairline px-7 py-4">
          <h1 className="text-[22px] font-semibold tracking-[-0.025em] text-fg">Progress Manager</h1>
          <div className="mt-0.5 truncate text-[12.5px] text-muted">{progressBook.source_path || progressBook.path}</div>
        </header>
      )}
      {updateTabOpened && api && hasUpdateTab && progressBook && (
        <div className={tab === "update" ? "flex min-h-0 flex-1 flex-col" : "hidden"}>
          <UpdateEpubTab key={progressBook.id} api={api} book={progressBook} statusLabel={formatChapterStatus} />
        </div>
      )}
      {videoPath && (
        <div role="tablist" aria-label="Video pages" className="flex items-end gap-1 overflow-x-auto border-b border-hairline px-7 pt-2.5">
          {[["", "🎬 Video"], ...videoLanguages.map((r) => [r.book_id!, r.label])].map(([id, label]) => (
            <button
              key={id}
              type="button"
              role="tab"
              aria-selected={language === id}
              onClick={() => setVideoTab(id)}
              className={`-mb-px shrink-0 rounded-t-[8px] border px-3.5 py-1.5 text-[12.5px] font-medium transition-colors ${
                language === id
                  ? "border-hairline border-b-[var(--canvas)] bg-canvas text-fg"
                  : "border-transparent text-muted hover:text-fg"
              }`}
            >
              {label}
            </button>
          ))}
        </div>
      )}
      {videoPath && !language && <VideoPage book={videoPath} video={video} onChanged={() => setVideoVersion((n) => n + 1)} />}
      <div className={tab === "translation" && (!videoPath || language) ? "contents" : "hidden"}>
      <header className="flex flex-wrap items-center justify-between gap-3 border-b border-hairline px-7 py-4">
        <div>
          <h1 className="text-[22px] font-semibold tracking-[-0.025em] text-fg">Progress Manager</h1>
          <div className="mt-0.5 text-[12.5px] text-muted tabular-nums">
            {s.total > 0
              ? isGame
                ? `${s.completed} / ${s.total} game files completed (${pct}%) · ${s.failed} failed`
                : `${s.completed} / ${s.total} chapters completed (${pct}%) · ★ ${refinedCount} refined · ${glossaryCount} glossary extracted · ${s.failed + s.qa_failed} flagged${ignoredCount > 0 ? ` · ${ignoredCount} QA ignored` : ""}`
              : "Select a book workspace to manage chapter progress"}
          </div>
        </div>
        <div className="flex items-center gap-2">
          {data?.folder && !isGame && (
            <button
              onClick={() => {
                const firstKey = selected.size === 1 ? Array.from(selected)[0] : "";
                setReviewOpenKey(firstKey);
              }}
              className="flex items-center gap-1.5 rounded-[8px] border border-accent/40 bg-accent-soft px-3 py-1.5 text-[12.5px] font-medium text-accent hover:opacity-90"
            >
              <FileEdit size={13} /> Edit Translation (SDLXLIFF)
            </button>
          )}
          {data?.folder && !isGame && (
            <button
              type="button"
              onClick={() => setReplaceOpen((v) => !v)}
              className={`flex items-center gap-1.5 rounded-[8px] border px-3 py-1.5 text-[12.5px] font-medium transition-colors ${
                replaceOpen
                  ? "border-accent bg-accent-soft text-accent"
                  : "border-hairline bg-card text-fg hover:bg-card-hover"
              }`}
            >
              <Replace size={13} /> Find &amp; Replace
            </button>
          )}
          {data?.folder && (
            <button
              onClick={() => void revealPath(data.folder)}
              className="flex items-center gap-1.5 rounded-[8px] border border-hairline bg-card px-3 py-1.5 text-[12.5px] font-medium text-fg hover:bg-card-hover"
            >
              <FolderOpen size={14} /> Open Folder
            </button>
          )}
          {data?.folder && (s.qa_failed > 0 || selected.size > 0) && (() => {
            const qaKeys = (data.chapters ?? []).filter(isQaFailedNotIgnored).map((c) => c.key);
            const selectedQa = Array.from(selected).filter((k) => qaKeys.includes(k));
            const targetKeys = selectedQa.length > 0 ? selectedQa : qaKeys;
            if (targetKeys.length === 0) return null;
            const useSingleBatch = targetKeys.length === 1;
            const mode = useSingleBatch ? "partial.b" : "partial.b2";
            return (
              <button
                type="button"
                disabled={busy}
                onClick={() => {
                  void runJob("refine", [data.folder], {
                    mode,
                    chapter_keys: targetKeys,
                    force: true,
                  });
                }}
                title={
                  useSingleBatch
                    ? "Repair QA-flagged fragments in the selected chapter (Partial B)"
                    : "Batch-repair QA-flagged fragments across flagged chapters (Partial B2)"
                }
                className="flex items-center gap-1.5 rounded-[8px] border border-ok/40 bg-ok/12 px-3 py-1.5 text-[12.5px] font-medium text-ok hover:bg-ok/20 disabled:opacity-40"
              >
                <Sparkles size={13} />
                {selectedQa.length > 0
                  ? `Fix QA (${selectedQa.length}) · ${useSingleBatch ? "Partial B" : "Partial B2"}`
                  : `Fix QA (${qaKeys.length}) · ${useSingleBatch ? "Partial B" : "Partial B2"}`}
              </button>
            );
          })()}
          {!isGame && (
            <button
              disabled={busy || selected.size === 0 || !data?.folder}
              onClick={() => {
                if (!data?.folder || selected.size === 0) return;
                void runJob("refine", [data.folder], { chapter_keys: Array.from(selected), force: true });
              }}
              className="flex items-center gap-1.5 rounded-[8px] border border-hairline bg-card px-3 py-1.5 text-[12.5px] font-medium text-fg hover:bg-card-hover disabled:opacity-40"
            >
              <Sparkles size={13} className="text-accent" /> Refine Selected ({selected.size})
            </button>
          )}
          {/* Ignore QA failure / Unignore show only while they apply to the selection */}
          {ignoreKeys.length > 0 && (
            <button
              type="button"
              disabled={busy}
              onClick={() => void setQaIgnored(true)}
              title="Keep the QA failure and its message, but treat the selected QA-failed chapters as completed (pink)"
              className="flex items-center gap-1.5 rounded-[8px] border border-qa-ignored/40 bg-qa-ignored/10 px-3 py-1.5 text-[12.5px] font-medium text-qa-ignored hover:bg-qa-ignored/20 disabled:opacity-40"
            >
              <EyeOff size={13} /> Ignore QA failure ({ignoreKeys.length})
            </button>
          )}
          {unignoreKeys.length > 0 && (
            <button
              type="button"
              disabled={busy}
              onClick={() => void setQaIgnored(false)}
              title="Turn the selected ignored chapters back into QA failed"
              className="flex items-center gap-1.5 rounded-[8px] border border-hairline bg-card px-3 py-1.5 text-[12.5px] font-medium text-fg hover:bg-card-hover disabled:opacity-40"
            >
              <Eye size={13} /> Unignore ({unignoreKeys.length})
            </button>
          )}
          <button
            disabled={busy || selected.size === 0}
            onClick={() => void markForRetranslation()}
            className="flex items-center gap-1.5 rounded-[8px] bg-accent px-3.5 py-1.5 text-[12.5px] font-semibold text-[var(--accent-fg)] hover:opacity-95 disabled:opacity-40"
          >
            <RotateCcw size={13} /> Retranslate Selected ({selected.size})
          </button>
        </div>
      </header>

      {replaceOpen && !isGame && data?.folder && (
        <form
          onSubmit={(e) => {
            e.preventDefault();
            void runChapterReplace(false);
          }}
          className="flex flex-wrap items-center gap-2 border-b border-hairline bg-card px-7 py-2.5"
        >
          <input
            placeholder="Find in translated chapters…"
            value={findText}
            onChange={(e) => {
              setFindText(e.target.value);
              setReplacePreview("");
            }}
            className="h-8 w-52 rounded-[6px] border border-hairline bg-field px-2.5 text-[12.5px] text-fg outline-none focus:border-accent"
          />
          <input
            placeholder="Replace with…"
            value={replaceText}
            onChange={(e) => setReplaceText(e.target.value)}
            className="h-8 w-52 rounded-[6px] border border-hairline bg-field px-2.5 text-[12.5px] text-fg outline-none focus:border-accent"
          />
          <label className="inline-flex items-center gap-1.5 text-[12px] text-muted">
            <input type="checkbox" checked={replaceRegex} onChange={(e) => setReplaceRegex(e.target.checked)} className="accent-[var(--accent)]" />
            Regex
          </label>
          <label className="inline-flex items-center gap-1.5 text-[12px] text-muted">
            <input type="checkbox" checked={replaceCase} onChange={(e) => setReplaceCase(e.target.checked)} className="accent-[var(--accent)]" />
            Match case
          </label>
          <span className="rounded bg-field px-2 py-0.5 text-[11.5px] text-muted">
            Scope: {selected.size > 0 ? `${selected.size} selected` : "All chapters"}
          </span>
          <button
            type="button"
            disabled={replaceBusy || !findText}
            onClick={() => void runChapterReplace(true)}
            className="h-8 rounded-[6px] border border-hairline bg-field px-2.5 text-[12px] font-medium text-fg hover:bg-card-hover disabled:opacity-40"
          >
            Preview
          </button>
          <button
            type="submit"
            disabled={replaceBusy || !findText}
            className="h-8 rounded-[6px] bg-accent px-3 text-[12px] font-semibold text-[var(--accent-fg)] hover:opacity-95 disabled:opacity-40"
          >
            {replaceBusy ? "Replacing…" : "Replace & Save"}
          </button>
          {replacePreview && <span className="font-mono text-[11.5px] text-accent">{replacePreview}</span>}
          <button type="button" onClick={() => setReplaceOpen(false)} className="ml-auto h-8 rounded-[6px] px-2 text-[12px] text-muted hover:text-fg">
            Close
          </button>
        </form>
      )}

      {notice && (
        <div className="border-b border-accent/25 bg-accent-soft px-7 py-2 text-[12.5px] font-medium text-accent">
          {notice}
        </div>
      )}

      {/* Summary & Filters */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-hairline bg-card/50 px-7 py-3">
        <div className="flex flex-wrap items-center gap-2">
          <div role="tablist" className="inline-flex rounded-[8px] border border-hairline bg-field p-0.5">
            {([
              ["all", `All (${s.total})`],
              ["completed", `Completed (${s.completed})`],
              ["ignored", `QA ignored (${ignoredCount})`],
              ["refined", `Refined ★ (${refinedCount})`],
              ["glossary", `Glossary (${glossaryCount})`],
              ["failed", `Failed / QA (${s.failed + s.qa_failed})`],
              ["pending", `Pending (${s.pending})`],
            ] as Array<[Filter, string]>).map(([id, label]) => (
              <button
                key={id}
                role="tab"
                aria-selected={filter === id}
                onClick={() => setFilter(id)}
                className={`rounded-[6px] px-3 py-1 text-[12px] font-medium tabular-nums transition-colors ${
                  filter === id ? "bg-card text-fg shadow-sm" : "text-muted hover:text-fg"
                }`}
              >
                {label}
              </button>
            ))}
          </div>
          {rows.length > 0 && (
            <button
              onClick={() => {
                if (selected.size === rows.length) setSelected(new Set());
                else setSelected(new Set(rows.map((r) => r.key)));
              }}
              className="rounded-[6px] px-2.5 py-1 text-[12px] font-medium text-accent hover:bg-accent-soft"
            >
              {selected.size === rows.length ? "Deselect all" : `Select ${rows.length} visible`}
            </button>
          )}
          <label className="flex items-center gap-1.5 text-[12px] text-muted" title="Show the model that translated each chapter">
            <input type="checkbox" checked={showModelInfo} onChange={(e) => setSetting("retranslation_show_model_info", e.target.checked)} className="h-3.5 w-3.5 accent-[var(--accent)]" />
            Show model info
          </label>
          <label
            className="flex items-center gap-1.5 text-[12px] text-muted"
            title={"Edit Not Translated chapters in the SDLXLIFF review.\nNo HTML output is created until a target row is edited."}
          >
            <input type="checkbox" checked={manualEditing} onChange={(e) => setSetting("retranslation_manual_editing", e.target.checked)} className="h-3.5 w-3.5 accent-[var(--accent)]" />
            Manual editing
          </label>
        </div>

        <div className="relative w-64">
          <Search size={13} className="absolute left-3 top-1/2 -translate-y-1/2 text-muted" />
          <input
            placeholder="Filter chapters…"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            className="h-8 w-full rounded-[8px] border border-hairline bg-field pl-8.5 pr-3 text-[12.5px] outline-none focus:border-accent"
          />
        </div>
      </div>

      {/* Chapter List */}
      <div ref={listScrollRef} className="flex-1 overflow-y-auto px-7 py-4">
        {rows.length === 0 ? (
          <div className="flex h-full flex-col items-center justify-center gap-2 text-muted">
            <div className="text-[14px] font-medium text-fg">No chapters match this filter</div>
            <div className="text-[12.5px]">Run a translation or switch books in Library to inspect chapter progress.</div>
          </div>
        ) : (
          <div className="surface-card w-full overflow-hidden rounded-[12px]">
            <div className="grid grid-cols-[36px_1.8fr_148px_1fr_72px_124px] border-b border-hairline bg-field px-4 py-2 text-[11px] font-semibold uppercase tracking-wider text-muted">
              <span />
              <span>{isGame ? "Game file" : "Chapter"}</span>
              <span>Status</span>
              <span>{showModelInfo ? "Model / Notes" : "Notes"}</span>
              <span className="text-right">Chunks</span>
              <span className="text-right">File</span>
            </div>
            {useVirtual && rowVirtualizer.getVirtualItems().length > 0 ? (
              <div style={{ height: rowVirtualizer.getTotalSize(), position: "relative" }}>
                {rowVirtualizer.getVirtualItems().map((vRow) => {
                  const ch = rows[vRow.index];
                  if (!ch) return null;
                  return (
                    <div
                      key={ch.key}
                      data-index={vRow.index}
                      ref={rowVirtualizer.measureElement}
                      style={{
                        position: "absolute",
                        top: 0,
                        left: 0,
                        width: "100%",
                        transform: `translateY(${vRow.start}px)`,
                      }}
                      className={vRow.index > 0 ? "border-t border-[var(--hairline)]" : undefined}
                    >
                      {renderRow(ch)}
                    </div>
                  );
                })}
              </div>
            ) : (
              <div className="divide-y divide-[var(--hairline)]">
                {rows.map((ch) => (
                  <div key={ch.key}>{renderRow(ch)}</div>
                ))}
              </div>
            )}
          </div>
        )}
      </div>
      </div>

      {/* Full SDLXLIFF Source -> Output Review Modal */}
      {reviewOpenKey !== null && api && data?.folder && (
        <SdlxliffReviewModal
          api={api}
          folder={data.folder}
          initialChapterKey={reviewOpenKey || undefined}
          onClose={() => {
            setReviewOpenKey(null);
            load();
          }}
        />
      )}

      {/* Chapter Translation / SDLXLIFF / Notepad Editor Modal */}
      {editingChapter && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/60 p-6 backdrop-blur-sm"
          onClick={() => setEditingChapter(null)}
        >
          <div
            onClick={(e) => e.stopPropagation()}
            className="flex h-[84vh] w-full max-w-[1080px] flex-col overflow-hidden rounded-[14px] border border-hairline-strong bg-card shadow-[var(--shadow-lg)]"
          >
            <div className="flex flex-wrap items-center justify-between gap-3 border-b border-hairline px-5 py-3.5">
              <div className="min-w-0">
                <div className="truncate text-[14.5px] font-semibold text-fg">{editingChapter.title}</div>
                <div className="truncate font-mono text-[11.5px] text-muted">
                  {editorFile?.name || editingChapter.key}
                  {editorFile?.has_sdlxliff && <span className="ml-2 font-sans text-accent">• SDLXLIFF synced</span>}
                  {editorDirty && <span className="ml-2 font-sans text-warn">• Unsaved changes</span>}
                </div>
              </div>
              <div className="flex items-center gap-2">
                <div role="tablist" className="inline-flex rounded-[8px] border border-hairline bg-field p-0.5">
                  {([
                    ["notepad", "Notepad"],
                    ["bilingual", "SDLXLIFF"],
                    ["raw", "Raw HTML"],
                  ] as Array<[EditorMode, string]>).map(([m, label]) => (
                    <button
                      key={m}
                      type="button"
                      role="tab"
                      aria-selected={editorMode === m}
                      onClick={() => setEditorMode(m)}
                      className={`rounded-[6px] px-2.5 py-1 text-[12px] font-medium transition-colors ${
                        editorMode === m ? "bg-card text-fg shadow-sm" : "text-muted hover:text-fg"
                      }`}
                    >
                      {label}
                    </button>
                  ))}
                </div>
                {editorFile?.path && (
                  <button
                    type="button"
                    onClick={() => void revealPath(editorFile.path)}
                    className="flex items-center gap-1.5 rounded-[7px] border border-hairline bg-field px-2.5 py-1.5 text-[12px] font-medium text-fg hover:bg-card-hover"
                  >
                    <FolderOpen size={13} /> Reveal
                  </button>
                )}
                <button
                  type="button"
                  disabled={editorLoading || editorSaving || !editorFile || !editorDirty}
                  onClick={() => void saveEditor()}
                  className="flex items-center gap-1.5 rounded-[7px] bg-accent px-3 py-1.5 text-[12px] font-medium text-[var(--accent-fg)] hover:opacity-95 disabled:opacity-40"
                >
                  {editorSaved ? <Check size={13} /> : <Save size={13} />}
                  {editorSaving ? "Saving…" : editorSaved ? "Saved" : "Save (⌘S)"}
                </button>
                <button
                  type="button"
                  aria-label="Close editor"
                  onClick={() => setEditingChapter(null)}
                  className="rounded-[7px] p-1.5 text-muted hover:bg-card-hover hover:text-fg"
                >
                  <X size={16} />
                </button>
              </div>
            </div>

            <div className="flex min-h-0 flex-1 flex-col p-4">
              {editorLoading ? (
                <div className="flex flex-1 items-center justify-center text-[13px] text-muted">Loading chapter file…</div>
              ) : editorError ? (
                <div className="flex flex-1 flex-col items-center justify-center gap-2 text-center">
                  <div className="text-[13.5px] font-medium text-danger">{editorError}</div>
                  <div className="text-[12px] text-muted">This chapter may not have been written to disk yet.</div>
                </div>
              ) : editorMode === "notepad" ? (
                <textarea
                  value={notepadText}
                  onChange={(e) => setNotepadText(e.target.value)}
                  placeholder="Edit translated prose cleanly (blank lines separate paragraphs)…"
                  className="h-full w-full flex-1 resize-none rounded-[10px] border border-hairline bg-field p-5 text-[14px] leading-[1.75] text-fg outline-none focus:border-accent"
                />
              ) : editorMode === "bilingual" ? (
                <div className="flex-1 overflow-y-auto rounded-[10px] border border-hairline bg-field">
                  <div className="sticky top-0 grid grid-cols-2 border-b border-hairline bg-card px-4 py-2 text-[11px] font-semibold uppercase tracking-wider text-muted">
                    <span>Source {editorFile?.has_sdlxliff ? "(SDLXLIFF)" : "(No sidecar — Target only)"}</span>
                    <span>Translation</span>
                  </div>
                  <div className="divide-y divide-[var(--hairline)]">
                    {segments.map((seg, idx) => (
                      <div key={seg.id} className="grid grid-cols-2 divide-x divide-[var(--hairline)]">
                        <div className="flex gap-2.5 px-4 py-3 text-[13px] leading-relaxed text-fg/80">
                          <span className="shrink-0 font-mono text-[11px] text-muted tabular-nums">#{idx + 1}</span>
                          <span className="whitespace-pre-wrap">{seg.source || "—"}</span>
                        </div>
                        <div className="p-2.5">
                          <textarea
                            rows={Math.max(2, Math.ceil((seg.target.length || 40) / 56))}
                            value={seg.target}
                            onChange={(e) => {
                              const val = e.target.value;
                              setSegments((prev) => prev.map((item, i) => (i === idx ? { ...item, target: val } : item)));
                            }}
                            className="w-full resize-y rounded-[6px] border border-transparent bg-transparent px-2 py-1 text-[13px] leading-relaxed text-fg outline-none focus:border-accent focus:bg-card"
                          />
                        </div>
                      </div>
                    ))}
                  </div>
                </div>
              ) : (
                <textarea
                  value={editorContent}
                  onChange={(e) => setEditorContent(e.target.value)}
                  spellCheck={false}
                  className="h-full w-full flex-1 resize-none rounded-[10px] border border-hairline bg-field p-4 font-mono text-[12.5px] leading-relaxed text-fg outline-none focus:border-accent"
                />
              )}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
