import { createPortal } from "react-dom";
import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { useShallow } from "zustand/react/shallow";
import {
  BookOpen, CheckCircle2, ChevronLeft, ChevronRight, FileDown, FileText, PanelRightClose, PanelRightOpen, X,
} from "lucide-react";
import { Segmented, SelectDropdown, Toggle } from "../../components/controls";
import type { EpubPreviewData } from "../../lib/api";
import { useSettings } from "../../state/settings";
import { ContextMenu } from "../glossary/RelationsDialogs";
import { AUTO_REDACTION_ENABLED_KEY, AUTO_REDACTION_WORDS_KEY, AutoRedactionModal, addLines, addedMessage, blockLines, markStyle, readingRanges, redactedParts, redactionPattern } from "../settings/AutoRedaction";
import { ReadAloudBar } from "./ReadAloudBar";
import { useWorkspace } from "../../state/workspace";
import { READER_LAYOUTS, READER_THEMES, ptToPx, readerPrefs, type ReaderLayout } from "./readerPrefs";
import {
  clampPage, isPaginated, navEnabled, nextPosition, pageAfterResize, pageCount, pageStep, prevPosition,
} from "./pagination";

/** Space between the pages of the paginated layouts (px). */
const PAGE_GAP = 48;

type StudioMode = "reader" | "toc" | "illustrations";
type ReaderWidth = "comfortable" | "wide" | "full";
type ReaderAlign = "left" | "justify";

const READER_WIDTH_CLS: Record<ReaderWidth, string> = {
  comfortable: "max-w-[780px]",
  wide: "max-w-[1040px]",
  full: "max-w-none",
};

function loadPref<T>(key: string, fallback: T): T {
  try {
    const raw = localStorage.getItem(key);
    return raw !== null ? (JSON.parse(raw) as T) : fallback;
  } catch {
    return fallback;
  }
}

function savePref(key: string, value: unknown) {
  try {
    localStorage.setItem(key, JSON.stringify(value));
  } catch { /* ignore */ }
}

export function EpubStudioWorkspace() {
  const { api, books, activeBookPath, epubBookPath, epubChapterKey, runJob, setWorkspace } = useWorkspace(
    useShallow((s) => ({
      api: s.api,
      books: s.books,
      activeBookPath: s.activeBookPath,
      epubBookPath: s.epubBookPath,
      epubChapterKey: s.epubChapterKey,
      runJob: s.runJob,
      setWorkspace: s.setWorkspace,
    })),
  );
  const { config, setValue, goTo } = useSettings();
  const [mode, setMode] = useState<StudioMode>("reader");
  const [chapterIdx, setChapterIdx] = useState(0);
  const [sourceMode, setSourceMode] = useState<"translated" | "original">("translated");
  const [data, setData] = useState<EpubPreviewData | null>(null);
  const [validating, setValidating] = useState(false);
  const [validationMsg, setValidationMsg] = useState<string | null>(null);
  const [lightboxImg, setLightboxImg] = useState<string | null>(null);

  // Persisted Styling Inspector preferences (survive tab switches and app restarts)
  const [fontFamily, setFontFamily] = useState<string>(() => loadPref<string>("gl-reader-font", "Georgia, 'Literata', serif"));
  const [dropCaps, setDropCaps] = useState<boolean>(() => loadPref<boolean>("gl-reader-dropcaps", true));
  const [readerWidth, setReaderWidth] = useState<ReaderWidth>(() => loadPref<ReaderWidth>("gl-reader-width", "wide"));
  const [textAlign, setTextAlign] = useState<ReaderAlign>(() => loadPref<ReaderAlign>("gl-reader-align", "left"));
  const [inspectorOpen, setInspectorOpen] = useState<boolean>(() => loadPref<boolean>("gl-reader-inspector", true));
  const [scrollPct, setScrollPct] = useState(0);
  const readerScrollRef = useRef<HTMLDivElement>(null);

  // Theme, size, spacing, layout and TOC source are Settings (epub_reader_*), as in Glossarion's reader.
  const prefs = readerPrefs(config, data?.reader);
  const fontSize = ptToPx(prefs.fontSizePt);
  const lineHeight = prefs.lineSpacing;
  const updateTheme = (i: number) => setValue("epub_reader_theme", i);
  const updateSize = (pt: number) => setValue("epub_reader_font_size", pt);
  const updateLineHeight = (v: number) => setValue("epub_reader_line_spacing", Math.round(v * 10) / 10);
  const updateLayout = (v: ReaderLayout) => setValue("epub_reader_layout", v);
  const updateNativeToc = (v: boolean) => setValue("epub_reader_native_toc", v);
  const updateFont = (v: string) => { setFontFamily(v); savePref("gl-reader-font", v); };
  const updateDropCaps = (v: boolean) => { setDropCaps(v); savePref("gl-reader-dropcaps", v); };
  const updateWidth = (v: ReaderWidth) => { setReaderWidth(v); savePref("gl-reader-width", v); };
  const updateAlign = (v: ReaderAlign) => { setTextAlign(v); savePref("gl-reader-align", v); };
  const toggleInspector = () => {
    setInspectorOpen((prev) => {
      savePref("gl-reader-inspector", !prev);
      return !prev;
    });
  };

  const studioTarget = epubBookPath || activeBookPath;
  const activeFolder = useMemo(
    () =>
      books.find(
        (b) => b.path === studioTarget || b.source_path === studioTarget || b.output_folder === studioTarget,
      )?.output_folder,
    [books, studioTarget],
  );

  useEffect(() => {
    setChapterIdx(0);
  }, [activeFolder]);

  const safeChapterIdx = Number.isFinite(chapterIdx) && chapterIdx >= 0 ? chapterIdx : 0;

  useEffect(() => {
    if (!api) return;
    void api.epubPreview(safeChapterIdx, activeFolder, sourceMode).then(setData);
    readerScrollRef.current?.scrollTo?.({ top: 0 });
    setScrollPct(0);
    // the chapter titles come from the book's own TOC when epub_reader_native_toc is on
  }, [api, safeChapterIdx, activeFolder, sourceMode, config.epub_reader_native_toc]);

  // The Progress Manager's "Open in EPUB Studio": the chapter it named, once this book's chapters are known.
  useEffect(() => {
    if (!epubChapterKey || !data || (activeFolder && data.folder !== activeFolder)) return;
    const at = data.chapters.findIndex((c) => c.key === epubChapterKey);
    useWorkspace.setState({ epubChapterKey: "" });
    if (at >= 0) setChapterIdx(at);
    setMode("reader");
    setSourceMode("translated"); // the original page is shown when the chapter has no translated file
  }, [data, epubChapterKey, activeFolder]);

  const totalChapters = data?.chapters.length ?? 0;

  // "Single page" / "Two pages" (epub_reader_layout): the chapter is laid out in viewport-sized pages
  // and turned one page (or one spread) at a time, like Glossarion's reader; past the last page the
  // next chapter opens, before the first page the previous chapter opens at its last page.
  const paginated = mode === "reader" && isPaginated(prefs.layout);
  const step = pageStep(prefs.layout);
  const [page, setPage] = useState(0);
  const [pages, setPages] = useState(1);
  const [pageBox, setPageBox] = useState({ width: 0, height: 0 });
  const pageViewportRef = useRef<HTMLDivElement>(null);
  const columnsRef = useRef<HTMLElement>(null);
  const openAtEndRef = useRef(false);
  const measuredDataRef = useRef<EpubPreviewData | null>(null);
  const lastWheelRef = useRef(0);
  const pageRef = useRef(page);
  const pagesRef = useRef(pages);
  pageRef.current = page;
  pagesRef.current = pages;
  const pageStride = pageBox.width > 0 ? (pageBox.width - PAGE_GAP * (step - 1)) / step + PAGE_GAP : 0;
  const strideRef = useRef(pageStride);
  strideRef.current = paginated ? pageStride : 0;

  const turnPage = useCallback(
    (dir: 1 | -1) => {
      const pos = { chapter: safeChapterIdx, page };
      const next = dir > 0 ? nextPosition(pos, pages, totalChapters, prefs.layout) : prevPosition(pos, prefs.layout);
      if (!next) return;
      if (next.chapter === safeChapterIdx) {
        setPage(next.page);
      } else {
        openAtEndRef.current = Boolean(next.atEnd);
        setChapterIdx(next.chapter);
      }
    },
    [safeChapterIdx, page, pages, totalChapters, prefs.layout],
  );
  const nav = paginated
    ? navEnabled({ chapter: safeChapterIdx, page }, pages, totalChapters, prefs.layout)
    : { prev: chapterIdx > 0, next: chapterIdx < totalChapters - 1 };
  const goPrev = () => (paginated ? turnPage(-1) : setChapterIdx((i) => Math.max(0, i - 1)));
  const goNext = () => (paginated ? turnPage(1) : setChapterIdx((i) => Math.min(totalChapters - 1, i + 1)));

  // E-reader keyboard navigation (Left/Right arrows in Reader mode, Escape for lightbox)
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement | null)?.tagName;
      if (tag === "INPUT" || tag === "TEXTAREA") return;
      if (e.key === "Escape" && lightboxImg) {
        setLightboxImg(null);
        return;
      }
      if (mode !== "reader") return;
      if (paginated) {
        if (e.key === "ArrowLeft") turnPage(-1);
        else if (e.key === "ArrowRight") turnPage(1);
        return;
      }
      if (totalChapters <= 1) return;
      if (e.key === "ArrowLeft" && chapterIdx > 0) {
        setChapterIdx((i) => Math.max(0, i - 1));
      } else if (e.key === "ArrowRight" && chapterIdx < totalChapters - 1) {
        setChapterIdx((i) => Math.min(totalChapters - 1, i + 1));
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [mode, chapterIdx, totalChapters, lightboxImg, paginated, turnPage]);

  const handleValidate = async () => {
    if (!api) return;
    setValidating(true);
    try {
      const res = await api.epubValidate(activeFolder);
      setValidationMsg(res.results[0] || (res.valid ? "Valid EPUB 3.0" : "Validation warning"));
    } finally {
      setValidating(false);
    }
  };

  // defaults match the engine (EpubBuildOptions): NCX-only navigation on, interactive styles off
  const ncxOnly = Boolean(config.force_ncx_only ?? true);
  const interactiveImages = Boolean(config.interactive_css_enabled ?? false);
  const readerTheme = READER_THEMES[prefs.themeIndex];
  const themeStyle = { bg: readerTheme.bg, fg: readerTheme.fg, muted: readerTheme.heading };

  const assetUrl = (name: string) => {
    if (!api) return "";
    const qs = `name=${encodeURIComponent(name)}${data?.folder ? `&folder=${encodeURIComponent(data.folder)}` : ""}`;
    return api.assetUrl(`/api/epub/asset?${qs}`) ?? "";
  };

  const cleanBlocks = useMemo(() => {
    if (!data?.html) return [];
    const doc = new DOMParser().parseFromString(data.html, "text/html");
    const blocks: Array<{ kind: "heading" | "para" | "img"; text?: string; src?: string; readings?: [number, number][]; lines?: { text: string; end: number }[] }> = [];
    for (const el of Array.from(doc.querySelectorAll("p, h1, h2, h3, img, image"))) {
      const tag = el.tagName.toLowerCase();
      if (tag === "img" || tag === "image") {
        const rawSrc =
          el.getAttribute("src") ||
          el.getAttribute("xlink:href") ||
          el.getAttribute("href") ||
          "";
        const base = rawSrc.split("/").pop() || "";
        if (base) blocks.push({ kind: "img", src: base });
      } else {
        const whole = el.textContent ?? "";
        const text = whole.trim();
        const skipped = whole.length - whole.trimStart().length;
        const lines = blockLines(el).map((line) => ({ ...line, end: line.end - skipped }));
        const readings = readingRanges(el).map(([start, end]): [number, number] => [start - skipped, end - skipped]);
        if (text) blocks.push({ kind: tag.startsWith("h") ? "heading" : "para", text, lines, readings });
      }
    }
    return blocks;
  }, [data?.html]);

  const currentChapter = data?.chapters[safeChapterIdx];

  // What Auto Redaction hides from the AI is marked on the page, in the inverse of its colour.
  const hiddenWords = useMemo(
    () => redactionPattern(config),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [config[AUTO_REDACTION_WORDS_KEY], config[AUTO_REDACTION_ENABLED_KEY]],
  );
  const pageText = (block: { text?: string; readings?: [number, number][] }) =>
    redactedParts(block.text ?? "", hiddenWords, block.readings).map((part, i) =>
      part.hidden ? <span key={i} data-redacted style={markStyle(readerTheme.bg)}>{part.text}</span> : part.text,
    );

  /** The drop cap does not take the mark of the span it starts, so it gets the same colours here. */
  const dropCapMark = (block: { text?: string; readings?: [number, number][] }) => {
    if (!redactedParts(block.text ?? "", hiddenWords, block.readings)[0]?.hidden) return undefined;
    const { backgroundColor, color } = markStyle(readerTheme.bg);
    return { "--cap-bg": backgroundColor, "--cap-fg": color } as React.CSSProperties;
  };

  // Right click on a line: "Add to auto redaction" (PySide6's reader), in the original and the translated view.
  const [redactionList, setRedactionList] = useState(false);
  const [lineMenu, setLineMenu] = useState<{ at: { x: number; y: number }; lines: string[] } | null>(null);
  const [redactNote, setRedactNote] = useState("");
  const onLineMenu = (e: React.MouseEvent) => {
    const el = (e.target as HTMLElement).closest<HTMLElement>("[id^='read-block-']");
    if (!el) return;
    e.preventDefault();
    const linesOf = (block: Element) => cleanBlocks[Number(block.id.slice("read-block-".length))]?.lines ?? [];
    const selection = window.getSelection();
    const selected = selection && !selection.isCollapsed
      ? Array.from(columnsRef.current?.querySelectorAll("[id^='read-block-']") ?? []).filter((b) => selection.containsNode(b, true))
      : [];
    let lines = linesOf(el).map((line) => line.text);
    if (selected.length > 1 && selected.includes(el)) {
      lines = selected.flatMap(linesOf).map((line) => line.text);
    } else if (lines.length > 1) {
      // the place in the whole paragraph: a marked word is an element of its own
      const caret = document.caretRangeFromPoint?.(e.clientX, e.clientY);
      let offset = 0;
      if (caret && el.contains(caret.startContainer)) {
        const before = document.createRange();
        before.setStart(el, 0);
        before.setEnd(caret.startContainer, caret.startOffset);
        offset = before.toString().length;
      }
      const hit = linesOf(el).find((line) => offset <= line.end) ?? linesOf(el)[0];
      lines = [hit.text];
    }
    if (lines.length) setLineMenu({ at: { x: e.clientX, y: e.clientY }, lines });
  };
  const redactLines = (lines: string[]) => {
    const { words, added } = addLines(config[AUTO_REDACTION_WORDS_KEY], lines);
    if (added) setValue(AUTO_REDACTION_WORDS_KEY, words);
    setRedactNote(addedMessage(lines, added, Boolean(config[AUTO_REDACTION_ENABLED_KEY])));
  };
  useEffect(() => {
    if (!redactNote) return;
    const timer = setTimeout(() => setRedactNote(""), 4000);
    return () => clearTimeout(timer);
  }, [redactNote]);

  // Read-aloud: the block being spoken is highlighted and kept in view.
  const [readingBlock, setReadingBlock] = useState<number | null>(null);
  const prefsLayoutRef = useRef(prefs.layout);
  prefsLayoutRef.current = prefs.layout;
  const onReading = useCallback((block: number | null) => {
    setReadingBlock(block);
    if (block === null) return;
    const el = document.getElementById(`read-block-${block}`);
    if (strideRef.current > 0) {
      // paginated: turn to the page that holds the block (the article is its offset parent)
      if (el) setPage(clampPage(Math.floor(el.offsetLeft / strideRef.current), pagesRef.current, prefsLayoutRef.current));
      return;
    }
    el?.scrollIntoView?.({ block: "center", behavior: "smooth" });
  }, []);
  const readingCls = (idx: number) => (readingBlock === idx ? "rounded-[6px] bg-accent-soft" : "");

  // Count the chapter's pages after every change that moves its text (chapter, font, size, spacing,
  // width, layout) and on resize; a new chapter opens at its first page (or last, when turned back to).
  const measurePages = useCallback(() => {
    const viewport = pageViewportRef.current;
    const columns = columnsRef.current;
    if (!paginated || !viewport || !columns) return;
    const width = viewport.clientWidth;
    const height = viewport.clientHeight;
    if (!(width > 0) || !(height > 0)) return;
    const stride = (width - PAGE_GAP * (step - 1)) / step + PAGE_GAP;
    const count = pageCount(columns.scrollWidth + PAGE_GAP, stride);
    setPageBox((b) => (b.width === width && b.height === height ? b : { width, height }));
    if (measuredDataRef.current !== data) {
      measuredDataRef.current = data;
      setPage(openAtEndRef.current ? clampPage(count - 1, count, prefs.layout) : 0);
      openAtEndRef.current = false;
    } else if (count !== pagesRef.current) {
      setPage(pageAfterResize(pageRef.current, pagesRef.current, count, prefs.layout));
    } else {
      setPage((p) => clampPage(p, count, prefs.layout));
    }
    setPages(count);
  }, [paginated, step, data, prefs.layout]);

  useLayoutEffect(() => {
    measurePages();
  }, [measurePages, cleanBlocks, fontSize, lineHeight, readerWidth, textAlign, fontFamily, dropCaps, inspectorOpen, pageBox.width]);

  useEffect(() => {
    const viewport = pageViewportRef.current;
    if (!paginated || !viewport || typeof ResizeObserver === "undefined") return;
    const observer = new ResizeObserver(() => measurePages());
    observer.observe(viewport);
    return () => observer.disconnect();
  }, [paginated, measurePages]);

  // the wheel turns pages in the paginated layouts (one turn per gesture)
  const onPageWheel = (e: { deltaX: number; deltaY: number }) => {
    if (!paginated || Math.abs(e.deltaY) + Math.abs(e.deltaX) < 4) return;
    const now = Date.now();
    if (now - lastWheelRef.current < 350) return;
    lastWheelRef.current = now;
    turnPage((Math.abs(e.deltaY) >= Math.abs(e.deltaX) ? e.deltaY : e.deltaX) > 0 ? 1 : -1);
  };

  return (
    <div className="flex h-full flex-col bg-canvas">
      {/* Top Bar */}
      <header className="flex flex-wrap items-center justify-between gap-3 border-b border-hairline px-6 py-3.5">
        <div className="flex items-center gap-3">
          <div className="flex h-8 w-8 items-center justify-center rounded-[7px] border border-hairline bg-card text-muted">
            <BookOpen size={15} />
          </div>
          <div className="flex items-center gap-2">
            <h1 className="text-[14.5px] font-semibold tracking-[-0.015em] text-fg">{data?.title || "EPUB Studio"}</h1>
            <button
              onClick={() => void handleValidate()}
              className="inline-flex items-center gap-1 rounded-full bg-ok/15 px-2 py-0.5 text-[11px] font-medium text-ok"
            >
              <CheckCircle2 size={11} />
              {validating ? "Checking…" : validationMsg || (data?.valid ? "Valid EPUB 3.0" : "Ready")}
            </button>
          </div>
        </div>

        <div className="flex items-center gap-3">
          <Segmented
            label="Studio view"
            value={mode}
            onChange={(v) => setMode(v as StudioMode)}
            options={[
              { value: "reader", label: "Reader" },
              { value: "toc", label: `TOC & Spine (${totalChapters})` },
              { value: "illustrations", label: `Illustrations (${data?.illustrations.length ?? 0})` },
            ]}
          />
          <button
            type="button"
            onClick={toggleInspector}
            title={inspectorOpen ? "Hide reader styling panel" : "Show reader styling panel"}
            className="inline-flex items-center gap-1.5 rounded-[8px] border border-hairline bg-card px-2.5 py-1.5 text-[12px] font-medium text-fg hover:bg-card-hover"
          >
            {inspectorOpen ? <PanelRightClose size={14} /> : <PanelRightOpen size={14} />}
            <span>Aa</span>
          </button>
          <button
            disabled={!activeBookPath}
            onClick={() => void runJob("compile")}
            className="flex items-center gap-1.5 rounded-[8px] bg-accent px-3.5 py-1.5 text-[12.5px] font-semibold text-[var(--accent-fg)] hover:opacity-95 disabled:opacity-40"
          >
            <span>Compile EPUB</span>
            <kbd className="rounded bg-black/20 px-1 py-0.5 text-[10.5px]">⌘B</kbd>
          </button>
        </div>
      </header>

      {/* Center Preview + Right Styling Inspector */}
      <div className="flex min-h-0 flex-1">
        <div className="flex min-w-0 flex-1 flex-col overflow-hidden bg-field/40">
          {/* E-reader inline chapter navigation bar */}
          {mode === "reader" && totalChapters > 0 && (
            <div className="flex items-center justify-between gap-3 border-b border-hairline bg-card/60 px-6 py-2">
              <button
                type="button"
                disabled={!nav.prev}
                onClick={goPrev}
                className="inline-flex items-center gap-1 rounded-[6px] border border-hairline bg-field px-2.5 py-1 text-[12px] font-medium text-fg hover:bg-card-hover disabled:opacity-40"
              >
                <ChevronLeft size={13} /> Prev
              </button>
              <div className="flex items-center gap-2.5">
                <SelectDropdown
                  label="Jump to chapter"
                  value={String(safeChapterIdx)}
                  onChange={(v) => {
                    const n = Number(v);
                    if (Number.isFinite(n)) setChapterIdx(n);
                  }}
                  options={(data?.chapters ?? []).map((ch, i) => {
                    const idx = typeof ch.index === "number" && Number.isFinite(ch.index) ? ch.index : i;
                    return {
                      value: String(idx),
                      label: `${idx + 1}. ${ch.title}${ch.translated ? " ✓" : ""}`,
                    };
                  })}
                  className="w-72"
                />
                <span className="text-[11.5px] text-muted tabular-nums">
                  {safeChapterIdx + 1} / {totalChapters}
                </span>
                {paginated && (
                  <span className="text-[11.5px] text-muted tabular-nums" data-testid="reader-page-label">
                    Page {Math.min(pages, page + 1)}{step > 1 && page + 2 <= pages ? `-${page + 2}` : ""} / {pages}
                  </span>
                )}
                {data?.has_translation ? (
                  <Segmented
                    label="Chapter language"
                    value={data.source_mode === "original" ? "original" : "translated"}
                    onChange={(v) => setSourceMode(v as "translated" | "original")}
                    options={[
                      { value: "translated", label: "Translated" },
                      { value: "original", label: "Original" },
                    ]}
                  />
                ) : (
                  <span className="rounded-full border border-hairline bg-field px-2 py-0.5 text-[11px] font-medium text-muted">
                    Source (untranslated)
                  </span>
                )}
              </div>
              <button
                type="button"
                disabled={!nav.next}
                onClick={goNext}
                className="inline-flex items-center gap-1 rounded-[6px] border border-hairline bg-field px-2.5 py-1 text-[12px] font-medium text-fg hover:bg-card-hover disabled:opacity-40"
              >
                Next <ChevronRight size={13} />
              </button>
            </div>
          )}

          {mode === "reader" && cleanBlocks.length > 0 && (
            <ReadAloudBar
              api={api}
              blocks={cleanBlocks}
              chapterKey={`${activeFolder ?? ""}|${safeChapterIdx}|${sourceMode}`}
              onReading={onReading}
            />
          )}

          {mode === "reader" && totalChapters > 0 && (
            <div className="h-[2px] w-full bg-hairline">
              <div
                className="h-full bg-accent transition-all duration-150"
                style={{
                  width: `${Math.min(100, Math.max(2, paginated
                    ? (Math.min(pages, page + step) / Math.max(1, pages)) * 100
                    : scrollPct || ((chapterIdx + 1) / totalChapters) * 100))}%`,
                }}
              />
            </div>
          )}

          <div
            ref={readerScrollRef}
            onScroll={(e) => {
              const el = e.currentTarget;
              const max = el.scrollHeight - el.clientHeight;
              setScrollPct(max > 0 ? Math.round((el.scrollTop / max) * 100) : 100);
              // "Scroll (all chapters)": reading on past the end continues with the next chapter
              if (mode === "reader" && prefs.layout === "all_scroll" && max > 0 && el.scrollTop >= max - 4 && chapterIdx < totalChapters - 1) {
                setChapterIdx((i) => Math.min(totalChapters - 1, i + 1));
              }
            }}
            style={mode === "reader" ? { background: themeStyle.bg, color: themeStyle.fg, fontFamily } : undefined}
            className={`flex-1 ${paginated ? "overflow-hidden" : "overflow-y-auto"} transition-colors ${mode === "reader" ? "px-8 py-10 sm:px-14 lg:px-20" : "p-6"}`}
          >
            {mode === "reader" ? (
              <div className={`mx-auto w-full ${paginated ? "h-full" : "min-h-full"} ${READER_WIDTH_CLS[readerWidth]}`}>
                {cleanBlocks.length === 0 ? (
                  <div style={{ color: themeStyle.muted }} className="py-24 text-center font-sans text-[13.5px]">
                    No compiled or translated chapter HTML found in this workspace yet.
                  </div>
                ) : (
                  <div
                    ref={pageViewportRef}
                    onWheel={onPageWheel}
                    onScroll={(e) => {
                      // the pages move by transform only; never let focus or find scroll the clipped columns
                      if (paginated && e.currentTarget.scrollLeft) e.currentTarget.scrollLeft = 0;
                    }}
                    className={paginated ? "h-full overflow-hidden" : undefined}
                    data-testid="reader-page-viewport"
                  >
                  <article
                    ref={columnsRef}
                    onContextMenu={onLineMenu}
                    data-layout={prefs.layout}
                    data-page={paginated ? page : undefined}
                    style={{
                      lineHeight,
                      fontSize: `${fontSize}px`,
                      textAlign,
                      ...(paginated
                        ? {
                            position: "relative",
                            height: "100%",
                            columnCount: step,
                            columnGap: `${PAGE_GAP}px`,
                            columnFill: "auto",
                            transform: `translateX(-${page * pageStride}px)`,
                            transition: "transform 0.25s ease",
                          }
                        : {}),
                    }}
                  >
                    {cleanBlocks.map((b, idx) =>
                      b.kind === "heading" ? (
                        <h2 key={idx} id={`read-block-${idx}`} style={{ color: readerTheme.heading }} className={`mb-7 text-center text-[1.4em] font-semibold tracking-tight ${readingCls(idx)}`}>
                          {pageText(b)}
                        </h2>
                      ) : b.kind === "img" && b.src ? (
                        <figure key={idx} className="my-6 flex justify-center" style={paginated ? { breakInside: "avoid" } : undefined}>
                          <img
                            src={assetUrl(b.src)}
                            alt={b.src}
                            onClick={() => setLightboxImg(assetUrl(b.src!))}
                            onLoad={paginated ? measurePages : undefined}
                            style={paginated && pageBox.height > 0 ? { maxHeight: Math.round(pageBox.height * 0.9) } : undefined}
                            className={`${paginated ? "max-w-full" : "max-h-[560px]"} cursor-zoom-in rounded-[8px] object-contain shadow-md`}
                          />
                        </figure>
                      ) : (
                        <p
                          key={idx}
                          id={`read-block-${idx}`}
                          className={`mb-5 ${readingCls(idx)} ${
                            dropCaps && idx === 1
                              ? "first-letter:float-left first-letter:mr-2.5 first-letter:text-[2.8em] first-letter:font-bold first-letter:leading-none first-letter:[background-color:var(--cap-bg,transparent)] first-letter:[color:var(--cap-fg,inherit)]"
                              : ""
                          }`}
                          style={dropCaps && idx === 1 ? dropCapMark(b) : undefined}
                        >
                          {pageText(b)}
                        </p>
                      ),
                    )}
                    {totalChapters > 1 && !paginated && (
                      <div
                        style={{ borderColor: `${themeStyle.muted}33`, color: themeStyle.muted }}
                        className="mt-14 flex items-center justify-between border-t pt-6 font-sans text-[13px]"
                      >
                        <button
                          type="button"
                          disabled={chapterIdx <= 0}
                          onClick={() => setChapterIdx((i) => Math.max(0, i - 1))}
                          className="inline-flex items-center gap-1.5 rounded-[7px] px-3 py-1.5 hover:bg-black/5 disabled:opacity-35"
                        >
                          <ChevronLeft size={15} /> Previous Chapter
                        </button>
                        <span className="truncate px-3 text-[12px] opacity-80">{currentChapter?.title}</span>
                        <button
                          type="button"
                          disabled={chapterIdx >= totalChapters - 1}
                          onClick={() => setChapterIdx((i) => Math.min(totalChapters - 1, i + 1))}
                          className="inline-flex items-center gap-1.5 rounded-[7px] px-3 py-1.5 hover:bg-black/5 disabled:opacity-35"
                        >
                          Next Chapter <ChevronRight size={15} />
                        </button>
                      </div>
                    )}
                  </article>
                  </div>
                )}
              </div>
            ) : mode === "toc" ? (
              <div className="mx-auto max-w-[780px] overflow-hidden rounded-[12px] border border-hairline bg-card">
                <div className="border-b border-hairline px-5 py-2.5 text-[12px] font-semibold uppercase tracking-wider text-muted">
                  Spine Chapters ({totalChapters})
                </div>
                <div className="divide-y divide-[var(--hairline)]">
                  {(data?.chapters ?? []).map((ch, i) => {
                    const idx = typeof ch.index === "number" && Number.isFinite(ch.index) ? ch.index : i;
                    return (
                      <button
                        key={idx}
                        onClick={() => { setChapterIdx(idx); setMode("reader"); }}
                        className={`flex w-full items-center justify-between px-5 py-3 text-left text-[13px] transition-colors ${
                          idx === safeChapterIdx ? "bg-accent-soft text-fg" : "hover:bg-card-hover"
                        }`}
                      >
                        <span className="flex items-center gap-2.5 font-medium text-fg">
                          <FileText size={14} className="text-muted" /> {idx + 1}. {ch.title}
                          {ch.translated && (
                            <span className="rounded-full bg-ok/15 px-1.5 py-0.5 text-[10px] font-semibold text-ok">
                              Translated
                            </span>
                          )}
                        </span>
                        <span className="font-mono text-[11.5px] text-muted">{ch.name}</span>
                      </button>
                    );
                  })}
                </div>
              </div>
            ) : (
              <div className="grid w-full grid-cols-2 gap-4 sm:grid-cols-3 lg:grid-cols-4 xl:grid-cols-6">
                {(data?.illustrations ?? []).length === 0 ? (
                  <div className="col-span-full py-16 text-center text-[13px] text-muted">
                    No illustrations found in workspace.
                  </div>
                ) : (
                  data!.illustrations.map((name) => {
                    const url = assetUrl(name);
                    return (
                      <button
                        key={name}
                        type="button"
                        onClick={() => setLightboxImg(url)}
                        className="group flex flex-col overflow-hidden rounded-[10px] border border-hairline bg-card text-left transition-colors hover:border-hairline-strong hover:bg-card-hover"
                      >
                        <div className="flex aspect-[3/4] w-full items-center justify-center overflow-hidden bg-field p-2">
                          <img
                            src={url}
                            alt={name}
                            loading="lazy"
                            className="h-full w-full object-contain transition-transform duration-200 group-hover:scale-[1.03]"
                          />
                        </div>
                        <div className="truncate border-t border-hairline px-3 py-2 font-mono text-[11.5px] text-muted">
                          {name}
                        </div>
                      </button>
                    );
                  })
                )}
              </div>
            )}
          </div>
        </div>

        {/* Right Styling Inspector (Collapsible & Persisted) */}
        {inspectorOpen && (
        <aside className="flex w-[276px] shrink-0 flex-col gap-5 overflow-y-auto border-l border-hairline bg-card p-5">
          <div className="flex items-center justify-between">
            <h2 className="text-[14px] font-semibold tracking-[-0.015em] text-fg">Reader Settings</h2>
            <button type="button" onClick={toggleInspector} className="text-muted hover:text-fg" title="Collapse panel">
              <X size={14} />
            </button>
          </div>

          <div>
            <div className="mb-2 text-[12px] font-medium text-muted">Theme</div>
            <SelectDropdown
              label="Reader theme"
              value={String(prefs.themeIndex)}
              onChange={(v) => updateTheme(Number(v))}
              options={READER_THEMES.map((t, i) => ({ value: String(i), label: t.name }))}
            />
          </div>

          <div>
            <div className="mb-2 text-[12px] font-medium text-muted">Layout</div>
            <SelectDropdown
              label="Reader layout"
              value={prefs.layout}
              onChange={(v) => updateLayout(v as ReaderLayout)}
              options={READER_LAYOUTS}
            />
          </div>

          <div>
            <div className="mb-2 text-[12px] font-medium text-muted">Page Width</div>
            <Segmented
              label="Page width"
              value={readerWidth}
              onChange={(v) => updateWidth(v as ReaderWidth)}
              options={[
                { value: "comfortable", label: "Cozy" },
                { value: "wide", label: "Wide" },
                { value: "full", label: "Full" },
              ]}
            />
          </div>

          <div>
            <div className="mb-2 text-[12px] font-medium text-muted">Alignment</div>
            <Segmented
              label="Text alignment"
              value={textAlign}
              onChange={(v) => updateAlign(v as ReaderAlign)}
              options={[
                { value: "left", label: "Left" },
                { value: "justify", label: "Justify" },
              ]}
            />
          </div>

          <div className="space-y-1.5">
            <div className="text-[12px] font-medium text-muted">Font Family</div>
            <SelectDropdown
              label="Font Family"
              value={fontFamily}
              onChange={updateFont}
              options={[
                { value: "Georgia, 'Literata', serif", label: "Literata / Serif" },
                { value: "'Inter Variable', sans-serif", label: "Inter Sans" },
                { value: "'JetBrains Mono Variable', monospace", label: "JetBrains Mono" },
              ]}
            />
          </div>

          <div>
            <div className="mb-1.5 flex justify-between text-[12px]">
              <span className="font-medium text-muted">Font Size</span>
              <span className="font-mono text-fg tabular-nums">{prefs.fontSizePt}pt</span>
            </div>
            <input
              type="range"
              min={8}
              max={32}
              step={1}
              value={prefs.fontSizePt}
              onChange={(e) => updateSize(Number(e.target.value))}
              className="gl-range w-full"
            />
          </div>

          <div>
            <div className="mb-1.5 flex justify-between text-[12px]">
              <span className="font-medium text-muted">Line Height</span>
              <span className="font-mono text-fg tabular-nums">{lineHeight.toFixed(1)}</span>
            </div>
            <input
              type="range"
              min={1}
              max={3}
              step={0.1}
              value={lineHeight}
              onChange={(e) => updateLineHeight(Number(e.target.value))}
              className="gl-range w-full"
            />
          </div>

          <div className="space-y-3 border-t border-hairline pt-4">
            <div className="flex items-center justify-between text-[12.5px]">
              <span>Drop Caps</span>
              <Toggle checked={dropCaps} label="Drop Caps" onChange={updateDropCaps} />
            </div>
            <div className="flex items-center justify-between text-[12.5px]">
              <span>Book's own TOC</span>
              <Toggle checked={prefs.nativeToc} label="Use the Book's Own Table of Contents" onChange={updateNativeToc} />
            </div>
            <div className="flex items-center justify-between text-[12.5px]">
              <span>NCX Compatibility</span>
              <Toggle checked={ncxOnly} label="NCX Compatibility" onChange={(v) => setValue("force_ncx_only", v)} />
            </div>
            <div className="flex items-center justify-between text-[12.5px]">
              <span>Interactive Images</span>
              <Toggle checked={interactiveImages} label="Interactive Images" onChange={(v) => setValue("interactive_css_enabled", v)} />
            </div>
          </div>

          <div className="mt-auto grid grid-cols-2 gap-2 border-t border-hairline pt-4">
            <button
              onClick={() => { setWorkspace("settings"); goTo("epub_css_override_path"); }}
              className="rounded-[7px] border border-hairline bg-field py-1.5 text-[12px] font-medium text-fg hover:bg-card-hover"
            >
              Load CSS…
            </button>
            <button
              disabled={!activeBookPath}
              onClick={() => void runJob("compile", undefined, { pdf_after_epub: true })}
              className="flex items-center justify-center gap-1 rounded-[7px] border border-hairline bg-field py-1.5 text-[12px] font-medium text-fg hover:bg-card-hover disabled:opacity-40"
            >
              <FileDown size={13} /> Export PDF
            </button>
          </div>
        </aside>
        )}
      </div>

      <footer className="border-t border-hairline px-6 py-2 text-[12px] text-muted tabular-nums">
        {data?.folder || "Select a book in Library to preview compiled chapters"} · {totalChapters} chapters
      </footer>

      {redactionList && createPortal(<AutoRedactionModal onClose={() => setRedactionList(false)} />, document.body)}
      {lineMenu && (
        <ContextMenu
          at={lineMenu.at}
          onClose={() => setLineMenu(null)}
          items={[
            { text: "🖍️ Add to auto redaction", run: () => redactLines(lineMenu.lines) },
            { text: "📋 Open auto redaction menu", run: () => setRedactionList(true) },
          ]}
        />
      )}
      {redactNote && (
        <div role="status" className="fixed bottom-12 left-1/2 z-[90] max-w-[80vw] -translate-x-1/2 truncate rounded-[9px] border border-hairline-strong bg-popover px-3.5 py-2 text-[12.5px] text-fg shadow-[var(--shadow)]">
          {redactNote}
        </div>
      )}

      {/* Lightbox Modal for Illustrations */}
      {lightboxImg && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/80 p-8 backdrop-blur-sm"
          onMouseDown={(e) => e.target === e.currentTarget && setLightboxImg(null)}
        >
          <button
            type="button"
            aria-label="Close image preview"
            onClick={() => setLightboxImg(null)}
            className="absolute right-6 top-6 rounded-full bg-white/10 p-2 text-white hover:bg-white/20"
          >
            <X size={18} />
          </button>
          <img
            src={lightboxImg}
            alt="Illustration preview"
            className="max-h-[88vh] max-w-[90vw] rounded-[10px] object-contain shadow-2xl"
          />
        </div>
      )}
    </div>
  );
}
