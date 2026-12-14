import { useCallback, useEffect, useMemo, useState } from "react";
import {
  CheckCircle2, ChevronLeft, ChevronRight, Copy, Download, HardDrive,
  Image as ImageIcon, Play, RefreshCw, Save, Sparkles, Trash2, X, ZoomIn, ZoomOut,
} from "lucide-react";
import { useShallow } from "zustand/react/shallow";
import type { MangaModelsView, MangaPagesData } from "../../lib/api";
import { HalgakosTrace } from "../../components/HalgakosTrace";
import { MangaDepsGate } from "./MangaDepsGate";
import { useWorkspace } from "../../state/workspace";

/** The Manga tab: the studio, or the dependency download screen until ONNX Runtime and the models are installed. */
export function MangaWorkspace() {
  return (
    <MangaDepsGate>
      <MangaStudio />
    </MangaDepsGate>
  );
}

function MangaStudio() {
  const { api, books, activeBookPath, currentJob, runJob, importPickedFiles } = useWorkspace(
    useShallow((s) => ({
      api: s.api,
      books: s.books,
      activeBookPath: s.activeBookPath,
      currentJob: s.currentJob,
      runJob: s.runJob,
      importPickedFiles: s.importPickedFiles,
    })),
  );
  const [data, setData] = useState<MangaPagesData | null>(null);
  const [selectedIdx, setSelectedIdx] = useState(0);
  const [zoom, setZoom] = useState(100);
  const [modelsOpen, setModelsOpen] = useState(false);
  const [modelsView, setModelsView] = useState<MangaModelsView | null>(null);
  const [busyModelId, setBusyModelId] = useState<string | null>(null);
  const [modelErr, setModelErr] = useState<string | null>(null);
  const [draftText, setDraftText] = useState("");
  const [dirty, setDirty] = useState(false);
  const [saving, setSaving] = useState(false);
  const [translatingPage, setTranslatingPage] = useState(false);
  const [notice, setNotice] = useState<string | null>(null);
  const [showTranslated, setShowTranslated] = useState(true);

  const activeTarget = useMemo(() => {
    const found = books.find(
      (b) => b.path === activeBookPath || b.source_path === activeBookPath || b.output_folder === activeBookPath,
    );
    return found?.source_path || found?.path || found?.output_folder || activeBookPath || "";
  }, [books, activeBookPath]);

  const loadPages = useCallback(async () => {
    if (!api) return;
    try {
      const res = await api.mangaPages(activeTarget || undefined);
      setData(res);
      setSelectedIdx((prev) => {
        const nextIdx = prev < res.pages.length ? prev : 0;
        setDraftText(res.pages[nextIdx]?.translation ?? "");
        setDirty(false);
        return nextIdx;
      });
    } catch { /* ignore */ }
  }, [api, activeTarget]);

  useEffect(() => {
    void loadPages();
  }, [loadPages]);

  // Refresh page list & saved translations when a batch manga job finishes
  useEffect(() => {
    if (currentJob?.kind === "manga" && currentJob.state === "done") {
      void loadPages();
    }
  }, [currentJob?.kind, currentJob?.state, loadPages]);

  useEffect(() => {
    if (!api || !modelsOpen) return;
    void api.mangaModels().then(setModelsView).catch(() => {});
  }, [api, modelsOpen]);

  const page = data?.pages[selectedIdx];
  const shownPath = page ? (showTranslated && page.translated_image ? page.translated_image : page.path) : null;
  const imgUrl = shownPath && api ? api.assetUrl(`/api/manga/image?path=${encodeURIComponent(shownPath)}`) : null;

  useEffect(() => {
    setDraftText(page?.translation ?? "");
    setDirty(false);
  }, [page?.path, page?.translation]);

  const handleSaveTranslation = async () => {
    if (!api || !page) return;
    setSaving(true);
    try {
      await api.saveMangaTranslation(page.path, draftText);
      setDirty(false);
      setData((prev) => {
        if (!prev) return prev;
        return {
          ...prev,
          pages: prev.pages.map((p) =>
            p.path === page.path ? { ...p, translation: draftText, translated: draftText.trim().length > 0 } : p,
          ),
        };
      });
      setNotice(`Saved translation for ${page.name}.`);
      setTimeout(() => setNotice(null), 2500);
    } catch (e) {
      setNotice(e instanceof Error ? e.message : String(e));
    } finally {
      setSaving(false);
    }
  };

  const handleTranslateCurrentPage = async () => {
    if (!api || !page) return;
    setTranslatingPage(true);
    setNotice(null);
    try {
      const res = await api.translateMangaPage(page.path, activeTarget || undefined);
      setDraftText(res.translation);
      setDirty(false);
      setData((prev) => {
        if (!prev) return prev;
        return {
          ...prev,
          pages: prev.pages.map((p) =>
            p.path === page.path
              ? {
                  ...p,
                  translation: res.translation,
                  bubbles: res.bubbles ?? p.bubbles,
                  translated: res.translation.trim().length > 0,
                }
              : p,
          ),
        };
      });
      setNotice(`Translated ${page.name}.`);
      setTimeout(() => setNotice(null), 3000);
    } catch (e) {
      setNotice(e instanceof Error ? e.message : String(e));
    } finally {
      setTranslatingPage(false);
    }
  };

  const handleDownloadModel = async (id: string) => {
    if (!api) return;
    setBusyModelId(id);
    setModelErr(null);
    try {
      setModelsView(await api.downloadMangaModel(id));
    } catch (e) {
      setModelErr(e instanceof Error ? e.message : String(e));
    } finally {
      setBusyModelId(null);
    }
  };

  const handleDeleteModel = async (id: string) => {
    if (!api) return;
    setBusyModelId(id);
    setModelErr(null);
    try {
      setModelsView(await api.deleteMangaModel(id));
    } catch (e) {
      setModelErr(e instanceof Error ? e.message : String(e));
    } finally {
      setBusyModelId(null);
    }
  };

  const translatedCount = useMemo(
    () => (data?.pages ?? []).filter((p) => p.translated || (p.translation && p.translation.trim().length > 0)).length,
    [data],
  );
  const isBatchRunning =
    currentJob?.kind === "manga" && ["queued", "running", "waiting", "stopping"].includes(currentJob.state);

  return (
    <div className="flex h-full flex-col bg-canvas">
      <header className="flex flex-wrap items-center justify-between gap-2 border-b border-hairline px-6 py-3.5">
        <div className="flex items-center gap-3">
          <h1 className="text-[16px] font-semibold tracking-[-0.02em] text-fg">Manga Studio</h1>
          <span className="text-[12px] text-muted tabular-nums">
            {data?.pages.length ?? 0} pages
            {translatedCount > 0 && ` · ${translatedCount} translated`}
          </span>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={() => setModelsOpen((v) => !v)}
            className={`inline-flex items-center gap-1.5 rounded-[7px] border px-2.5 py-1.5 text-[12px] font-medium transition-colors ${
              modelsOpen
                ? "border-accent/40 bg-accent-soft text-accent"
                : "border-hairline bg-card text-fg hover:bg-card-hover"
            }`}
          >
            <HardDrive size={13} />
            <span>On-Demand Models</span>
          </button>
          <div className="flex items-center gap-1 rounded-[7px] border border-hairline bg-card px-2 py-1 text-[12px] tabular-nums">
            <button aria-label="Zoom out" onClick={() => setZoom((z) => Math.max(40, z - 15))} className="p-0.5 text-muted hover:text-fg">
              <ZoomOut size={14} />
            </button>
            <span className="w-10 text-center">{zoom}%</span>
            <button aria-label="Zoom in" onClick={() => setZoom((z) => Math.min(250, z + 15))} className="p-0.5 text-muted hover:text-fg">
              <ZoomIn size={14} />
            </button>
          </div>
          {page && (
            <button
              type="button"
              disabled={translatingPage || isBatchRunning}
              onClick={() => void handleTranslateCurrentPage()}
              className="flex items-center gap-1.5 rounded-[8px] border border-hairline bg-card px-3 py-1.5 text-[12.5px] font-medium text-fg hover:bg-card-hover disabled:opacity-40"
            >
              <Sparkles size={13} className={translatingPage ? "animate-pulse text-accent" : "text-accent"} />
              {translatingPage ? "Translating…" : "Translate Page"}
            </button>
          )}
          <button
            disabled={!activeTarget || isBatchRunning}
            onClick={() => void runJob("manga", [activeTarget])}
            className="flex items-center gap-1.5 rounded-[8px] bg-ok px-3.5 py-1.5 text-[12.5px] font-semibold text-white hover:opacity-95 disabled:opacity-40"
          >
            <Play size={13} fill="currentColor" /> {isBatchRunning ? "Translating…" : "Translate All Pages"}
          </button>
        </div>
      </header>

      {notice && (
        <div className="border-b border-hairline bg-accent-soft/60 px-6 py-1.5 text-[12px] font-medium text-fg">
          {notice}
        </div>
      )}

      {modelsOpen && (
        <div className="border-b border-hairline bg-card/85 px-6 py-3.5">
          <div className="mb-2.5 flex items-center justify-between gap-2">
            <div>
              <div className="text-[13px] font-semibold text-fg">
                On-Demand Local Manga Models
                {modelsView && (
                  <span className="ml-2 text-[11.5px] font-normal text-muted">
                    ({modelsView.installed_mb.toFixed(1)} MB installed · Vision-LLM translation needs 0 MB)
                  </span>
                )}
              </div>
              <div className="text-[11.5px] text-muted">
                Downloaded only if you want local ONNX bubble detection, inpainting, or offline OCR.
              </div>
            </div>
            <button
              type="button"
              onClick={() => setModelsOpen(false)}
              className="rounded p-1 text-muted hover:bg-card-hover hover:text-fg"
            >
              <X size={14} />
            </button>
          </div>
          {modelErr && (
            <div className="mb-2 rounded-[6px] bg-danger/10 px-3 py-1.5 text-[12px] text-danger">{modelErr}</div>
          )}
          <div className="grid grid-cols-1 gap-2 md:grid-cols-3">
            {(modelsView?.models ?? []).map((m) => {
              const busy = busyModelId === m.id;
              return (
                <div key={m.id} className="flex items-start justify-between gap-2 rounded-[9px] border border-hairline bg-canvas p-3">
                  <div className="min-w-0">
                    <div className="flex items-center gap-1.5 text-[12.5px] font-semibold text-fg">
                      <span className="truncate">{m.name}</span>
                      {m.installed && <CheckCircle2 size={13} className="shrink-0 text-ok" />}
                    </div>
                    <div className="mt-0.5 text-[11px] text-muted">{m.description}</div>
                    <div className="mt-1 font-mono text-[10.5px] text-muted">
                      {m.installed
                        ? `Installed · ${(m.size_bytes / (1024 * 1024)).toFixed(1)} MB`
                        : `~${m.approx_mb} MB · Not installed`}
                    </div>
                  </div>
                  <div className="shrink-0">
                    {m.installed ? (
                      <button
                        type="button"
                        disabled={busy}
                        onClick={() => void handleDeleteModel(m.id)}
                        title="Remove model to free disk space"
                        className="rounded-[6px] border border-hairline bg-field p-1.5 text-muted hover:bg-danger/10 hover:text-danger disabled:opacity-40"
                      >
                        <Trash2 size={13} />
                      </button>
                    ) : (
                      <button
                        type="button"
                        disabled={busy}
                        onClick={() => void handleDownloadModel(m.id)}
                        className="inline-flex items-center gap-1 rounded-[6px] bg-accent px-2.5 py-1 text-[11.5px] font-medium text-white hover:opacity-95 disabled:opacity-40"
                      >
                        {busy ? <RefreshCw size={11} className="animate-spin" /> : <Download size={11} />}
                        {busy ? "Downloading…" : "Install"}
                      </button>
                    )}
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      )}

      <div className="flex min-h-0 flex-1">
        {/* Page List */}
        <aside className="w-[210px] shrink-0 overflow-y-auto border-r border-hairline bg-card/50 p-2.5">
          {!data?.pages.length ? (
            <div className="p-4 text-center text-[12px] text-muted">No manga images in workspace.</div>
          ) : (
            <div className="space-y-1">
              {data.pages.map((p, idx) => {
                const hasTr = p.translated || (p.translation && p.translation.trim().length > 0);
                return (
                  <button
                    key={p.path}
                    onClick={() => setSelectedIdx(idx)}
                    className={`flex w-full items-center justify-between gap-2 rounded-[7px] px-2.5 py-1.5 text-left text-[12.5px] ${
                      idx === selectedIdx ? "bg-accent-soft font-medium text-fg" : "text-fg/80 hover:bg-[var(--hairline)]"
                    }`}
                  >
                    <span className="flex min-w-0 items-center gap-2">
                      <ImageIcon size={13} className="shrink-0 text-muted" />
                      <span className="truncate font-mono text-[11.5px]">{p.name}</span>
                    </span>
                    {hasTr && <span title="Translated" className="h-2 w-2 shrink-0 rounded-full bg-ok" />}
                  </button>
                );
              })}
            </div>
          )}
        </aside>

        {/* Image Canvas */}
        <div className="relative flex min-w-0 flex-1 flex-col bg-field/50">
          {page && (
            <div className="flex items-center justify-between border-b border-hairline bg-card/60 px-4 py-1.5 text-[12px] text-muted">
              <span className="flex min-w-0 items-center gap-2">
                <span className="truncate font-mono text-[11.5px] text-fg">{page.name}</span>
                {page.translated_image && (
                  <button
                    type="button"
                    onClick={() => setShowTranslated((v) => !v)}
                    className="rounded-[6px] border border-hairline bg-field px-2 py-0.5 text-[11px] text-fg hover:bg-card-hover"
                  >
                    {showTranslated ? "Show original" : "Show translated"}
                  </button>
                )}
              </span>
              <div className="flex items-center gap-1 tabular-nums">
                <button
                  type="button"
                  aria-label="Previous page"
                  disabled={selectedIdx <= 0}
                  onClick={() => setSelectedIdx((i) => Math.max(0, i - 1))}
                  className="rounded p-1 hover:bg-card-hover hover:text-fg disabled:opacity-30"
                >
                  <ChevronLeft size={14} />
                </button>
                <span>
                  {selectedIdx + 1} / {data?.pages.length ?? 0}
                </span>
                <button
                  type="button"
                  aria-label="Next page"
                  disabled={!data || selectedIdx >= data.pages.length - 1}
                  onClick={() => setSelectedIdx((i) => (data ? Math.min(data.pages.length - 1, i + 1) : i))}
                  className="rounded p-1 hover:bg-card-hover hover:text-fg disabled:opacity-30"
                >
                  <ChevronRight size={14} />
                </button>
              </div>
            </div>
          )}
          <div className="relative flex flex-1 items-center justify-center overflow-auto p-6">
            {imgUrl ? (
              <img
                src={imgUrl}
                alt={page?.name}
                style={{ width: `${zoom}%`, maxWidth: "none" }}
                className="rounded-[8px] shadow-[var(--shadow)]"
              />
            ) : (
              <div className="relative flex h-full w-full flex-col items-center justify-center gap-3 overflow-hidden text-muted">
                <HalgakosTrace align="center" className="top-6" />
                <div className="relative z-10 text-[14.5px] font-semibold text-fg">
                  Drop a manga CBZ, ZIP, or image folder to translate
                </div>
                <button
                  onClick={() => void importPickedFiles()}
                  className="relative z-10 rounded-[7px] border border-hairline bg-card px-3.5 py-1.5 text-[12.5px] font-medium text-fg hover:bg-card-hover"
                >
                  Import Manga Archive…
                </button>
              </div>
            )}
          </div>
        </div>

        {/* Side-by-Side Translation Editor */}
        {page && (
          <aside className="flex w-[340px] shrink-0 flex-col border-l border-hairline bg-card/70">
            <div className="flex items-center justify-between border-b border-hairline px-3.5 py-2.5">
              <span className="text-[12.5px] font-semibold text-fg">Page Translation</span>
              <div className="flex items-center gap-1.5">
                <button
                  type="button"
                  disabled={!draftText.trim()}
                  onClick={() => {
                    void navigator.clipboard?.writeText(draftText);
                    setNotice("Copied page translation.");
                    setTimeout(() => setNotice(null), 1800);
                  }}
                  title="Copy translation"
                  className="rounded-[6px] border border-hairline bg-field p-1.5 text-muted hover:text-fg disabled:opacity-35"
                >
                  <Copy size={12} />
                </button>
                <button
                  type="button"
                  disabled={!dirty || saving}
                  onClick={() => void handleSaveTranslation()}
                  className="inline-flex items-center gap-1 rounded-[6px] bg-accent px-2.5 py-1 text-[11.5px] font-medium text-white hover:opacity-95 disabled:opacity-40"
                >
                  <Save size={11} /> {saving ? "Saving…" : "Save"}
                </button>
              </div>
            </div>
            <div className="flex flex-1 flex-col gap-2.5 overflow-y-auto p-3.5">
              <textarea
                value={draftText}
                onChange={(e) => {
                  setDraftText(e.target.value);
                  setDirty(true);
                }}
                placeholder="No translation yet. Click “Translate Page” or “Translate All Pages” to run Vision-LLM OCR + translation, or type notes directly."
                className="min-h-[240px] flex-1 resize-none rounded-[8px] border border-hairline bg-field p-3 text-[13px] leading-relaxed text-fg outline-none focus:border-accent"
              />
              {(page.bubbles?.length ?? 0) > 0 && (
                <div className="space-y-1.5 border-t border-hairline pt-2.5">
                  <div className="text-[11px] font-semibold uppercase tracking-wider text-muted">
                    Detected Bubbles ({page.bubbles!.length})
                  </div>
                  {page.bubbles!.map((b, i) => (
                    <div key={i} className="rounded-[7px] border border-hairline bg-field px-2.5 py-2 text-[12px]">
                      {b.speaker && <div className="text-[10.5px] font-semibold text-accent">{b.speaker}</div>}
                      {b.source && <div className="text-[11px] text-muted">{b.source}</div>}
                      <div className="text-fg">{b.translation}</div>
                    </div>
                  ))}
                </div>
              )}
            </div>
          </aside>
        )}
      </div>
    </div>
  );
}
