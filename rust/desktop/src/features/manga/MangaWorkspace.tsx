import { Fragment, useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  CheckCircle2, ChevronLeft, ChevronRight, Copy, Download, HardDrive,
  Play, RefreshCw, Save, Sparkles, Trash2, X, ZoomIn, ZoomOut,
} from "lucide-react";
import { useShallow } from "zustand/react/shallow";
import type { MangaModelsView, MangaPageItem, MangaPagesData } from "../../lib/api";
import { HalgakosTrace } from "../../components/HalgakosTrace";
import { useDismiss } from "../../components/controls";
import { MangaDepsGate, useMangaDeps } from "./MangaDepsGate";
import { MangaImageList } from "./MangaImageList";
import { MangaOptionsButton } from "./MangaOptions";
import { MANGA_IMAGE_LIST_KEY, basename } from "./imageList";
import { BRUSH_DEFAULT, StrokeLayer, StrokeToolbar, experimentalToolsOn, type Stroke, type StrokeTool } from "./MangaStrokes";
import { useWorkspace } from "../../state/workspace";

/** The Manga tab: the studio, or the dependency download screen until the settings' local dependencies are installed. */
/** The role of the models that read picture subtitles of videos (engine `manga.rs`). */
const SUBTITLE_OCR = "subtitle_ocr";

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
  const { reload: reloadDeps } = useMangaDeps();
  const [data, setData] = useState<MangaPagesData | null>(null);
  /** The user's image list (config manga_image_list); null until read, [] = the active book's pages. */
  const [imageList, setImageList] = useState<string[] | null>(null);
  const [currentPath, setCurrentPath] = useState<string | null>(null);
  const [zoom, setZoom] = useState(100);
  const [modelsOpen, setModelsOpen] = useState(false);
  const modelsBtnRef = useRef<HTMLButtonElement>(null);
  const modelsPanelRef = useRef<HTMLDivElement>(null);
  useDismiss(modelsOpen, () => setModelsOpen(false), [modelsBtnRef, modelsPanelRef]);
  const [modelsView, setModelsView] = useState<MangaModelsView | null>(null);
  const models = modelsView?.models ?? [];
  const [busyModelId, setBusyModelId] = useState<string | null>(null);
  const [modelErr, setModelErr] = useState<string | null>(null);
  const [draftText, setDraftText] = useState("");
  const [dirty, setDirty] = useState(false);
  const [saving, setSaving] = useState(false);
  const [translatingPage, setTranslatingPage] = useState(false);
  const [notice, setNotice] = useState<string | null>(null);
  const [showTranslated, setShowTranslated] = useState(true);
  // Experimental editing tools (experimental_translate_all)
  const [experimentalTools, setExperimentalTools] = useState(false);
  const [strokeTool, setStrokeTool] = useState<StrokeTool | null>(null);
  const [brushSize, setBrushSize] = useState(BRUSH_DEFAULT);
  const [strokes, setStrokes] = useState<Stroke[]>([]);
  const [imgSize, setImgSize] = useState<{ w: number; h: number } | null>(null);

  const activeTarget = useMemo(() => {
    const found = books.find(
      (b) => b.path === activeBookPath || b.source_path === activeBookPath || b.output_folder === activeBookPath,
    );
    return found?.source_path || found?.path || found?.output_folder || activeBookPath || "";
  }, [books, activeBookPath]);

  // The image list persists in the config.
  useEffect(() => {
    if (!api) return;
    let alive = true;
    api
      .config()
      .then((view) => {
        const raw = view.config?.[MANGA_IMAGE_LIST_KEY];
        if (alive) setImageList(Array.isArray(raw) ? raw.filter((p): p is string => typeof p === "string" && !!p) : []);
        if (alive) setExperimentalTools(experimentalToolsOn(view.config));
      })
      .catch(() => alive && setImageList([]));
    return () => {
      alive = false;
    };
  }, [api]);

  const listMode = (imageList?.length ?? 0) > 0;

  const loadPages = useCallback(async () => {
    if (!api || imageList === null) return;
    try {
      if (imageList.length) {
        try {
          setData(await api.mangaPagesForFiles(imageList));
        } catch {
          setData({ folder: "", pages: imageList.map((p) => ({ name: basename(p), path: p })) });
        }
      } else {
        setData(await api.mangaPages(activeTarget || undefined));
      }
    } catch { /* ignore */ }
  }, [api, activeTarget, imageList]);

  useEffect(() => {
    void loadPages();
  }, [loadPages]);

  const updateImageList = useCallback(
    (next: string[]) => {
      setImageList(next);
      if (!api) return;
      void api.patch({ [MANGA_IMAGE_LIST_KEY]: next }).catch((e) => {
        setNotice(e instanceof Error ? e.message : String(e));
      });
    },
    [api],
  );

  /** What the studio shows: the list's images in list order, or the book's pages. */
  const pages: MangaPageItem[] = useMemo(() => {
    if (!listMode || !imageList) return data?.pages ?? [];
    const byPath = new Map((data?.pages ?? []).map((p) => [p.path, p]));
    return imageList.map((p) => byPath.get(p) ?? { name: basename(p), path: p });
  }, [listMode, imageList, data]);

  const foundIdx = currentPath ? pages.findIndex((p) => p.path === currentPath) : -1;
  const selectedIdx = foundIdx >= 0 ? foundIdx : 0;
  const setSelectedIdx = (update: number | ((i: number) => number)) => {
    const next = typeof update === "function" ? update(selectedIdx) : update;
    const target = pages[next];
    if (target) setCurrentPath(target.path);
  };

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

  const page: MangaPageItem | undefined = pages[selectedIdx];
  const shownPath = page ? (showTranslated && page.translated_image ? page.translated_image : page.path) : null;
  const imgUrl = shownPath && api ? api.assetUrl(`/api/manga/image?path=${encodeURIComponent(shownPath)}`) : null;

  useEffect(() => {
    setDraftText(page?.translation ?? "");
    setDirty(false);
  }, [page?.path, page?.translation]);

  // strokes belong to the page they were drawn on
  useEffect(() => {
    setStrokes([]);
  }, [shownPath]);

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
      const res = await api.translateMangaPage(page.path, listMode ? undefined : activeTarget || undefined);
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
    () => pages.filter((p) => p.translated || (p.translation && p.translation.trim().length > 0)).length,
    [pages],
  );
  const isBatchRunning =
    currentJob?.kind === "manga" && ["queued", "running", "waiting", "stopping"].includes(currentJob.state);

  // Until the stored image list is read, we do not know whether to show it or the book's pages.
  if (imageList === null) {
    return (
      <div className="flex h-full flex-col bg-canvas">
        <header className="border-b border-hairline px-6 py-3.5">
          <h1 className="text-[16px] font-semibold tracking-[-0.02em] text-fg">Manga Studio</h1>
        </header>
        <div className="p-6 text-[12.5px] text-muted">Loading…</div>
      </div>
    );
  }

  return (
    <div className="flex h-full flex-col bg-canvas">
      <header className="flex flex-wrap items-center justify-between gap-2 border-b border-hairline px-6 py-3.5">
        <div className="flex items-center gap-3">
          <h1 className="text-[16px] font-semibold tracking-[-0.02em] text-fg">Manga Studio</h1>
          <span className="text-[12px] text-muted tabular-nums">
            {pages.length} {listMode ? "images" : "pages"}
            {translatedCount > 0 && ` · ${translatedCount} translated`}
          </span>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <MangaOptionsButton
            onChanged={() => {
              void reloadDeps();
              if (modelsOpen && api) void api.mangaModels().then(setModelsView).catch(() => {});
            }}
          />
          <button
            ref={modelsBtnRef}
            type="button"
            aria-expanded={modelsOpen}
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
          {experimentalTools && page && (
            <StrokeToolbar
              tool={strokeTool}
              onTool={setStrokeTool}
              size={brushSize}
              onSize={setBrushSize}
              onClear={() => setStrokes([])}
            />
          )}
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
            disabled={(!listMode && !activeTarget) || isBatchRunning}
            onClick={() => void runJob("manga", listMode && imageList ? imageList : [activeTarget])}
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
        <div ref={modelsPanelRef} role="region" aria-label="On-Demand Models" className="border-b border-hairline bg-card/85 px-6 py-3.5">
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
              aria-label="Close On-Demand Models"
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
            {[...models.filter((m) => m.role !== SUBTITLE_OCR), ...models.filter((m) => m.role === SUBTITLE_OCR)].map((m, i, all) => {
              const busy = busyModelId === m.id;
              const heading = m.role === SUBTITLE_OCR && all[i - 1]?.role !== SUBTITLE_OCR;
              return (
                <Fragment key={m.id}>
                {heading && <div className="mt-1 text-[12px] font-semibold text-fg md:col-span-3">Picture subtitles</div>}
                <div className="flex items-start justify-between gap-2 rounded-[9px] border border-hairline bg-canvas p-3">
                  <div className="min-w-0">
                    <div className="flex items-center gap-1.5 text-[12.5px] font-semibold text-fg">
                      <span className="truncate">{m.name}</span>
                      {m.installed && <CheckCircle2 size={13} className="shrink-0 text-ok" />}
                    </div>
                    {m.variant && (
                      <div className="mt-0.5 font-mono text-[10.5px] text-accent" title="Setting value this model is selected by">
                        {m.variant}
                      </div>
                    )}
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
                </Fragment>
              );
            })}
          </div>
        </div>
      )}

      <div className="flex min-h-0 flex-1">
        {/* Image list (own list, or the active book's pages) */}
        {api && (
          <MangaImageList
            api={api}
            imageList={imageList ?? []}
            pages={pages}
            currentPath={page?.path ?? null}
            onOpen={setCurrentPath}
            onListChange={updateImageList}
            disabled={isBatchRunning}
            onNotice={(text) => {
              setNotice(text);
              setTimeout(() => setNotice(null), 3000);
            }}
          />
        )}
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
                  {selectedIdx + 1} / {pages.length}
                </span>
                <button
                  type="button"
                  aria-label="Next page"
                  disabled={selectedIdx >= pages.length - 1}
                  onClick={() => setSelectedIdx((i) => Math.min(pages.length - 1, i + 1))}
                  className="rounded p-1 hover:bg-card-hover hover:text-fg disabled:opacity-30"
                >
                  <ChevronRight size={14} />
                </button>
              </div>
            </div>
          )}
          <div className="relative flex flex-1 items-center justify-center overflow-auto p-6">
            {imgUrl ? (
              <div className="relative" style={{ width: `${zoom}%`, maxWidth: "none" }}>
                <img
                  src={imgUrl}
                  alt={page?.name}
                  onLoad={(e) => setImgSize({ w: e.currentTarget.naturalWidth, h: e.currentTarget.naturalHeight })}
                  className="block w-full rounded-[8px] shadow-[var(--shadow)]"
                />
                {experimentalTools && imgSize && imgSize.w > 0 && (
                  <StrokeLayer
                    width={imgSize.w}
                    height={imgSize.h}
                    strokes={strokes}
                    tool={strokeTool}
                    size={brushSize}
                    onStroke={(s) => setStrokes((all) => [...all, s])}
                  />
                )}
              </div>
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
