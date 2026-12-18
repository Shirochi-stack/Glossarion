import { useEffect, useMemo, useRef, useState } from "react";
import { createPortal } from "react-dom";
import { useShallow } from "zustand/react/shallow";
import {
  Activity, BookOpen, FilePlus2, Info, FolderOpen, Languages, MoreVertical, Pause,
  PictureInPicture2, Play, RefreshCw, Trash2, UploadCloud,
} from "lucide-react";
import { ConfirmModal } from "../../components/controls";
import { BookDetailsModal } from "./BookDetailsModal";
import { canUpdateEpub, UPDATE_EPUB_LABEL, UPDATE_EPUB_TOOLTIP, useUpdateEpub } from "./UpdateEpub";
import { HalgakosTrace } from "../../components/HalgakosTrace";
import type { BookCard } from "../../lib/api";
import { libraryCardPreset, libraryCoverAspect, libraryGridStyle, normalizeSort, sortBooks, type LibrarySort } from "../../lib/librarySettings";
import { revealPath, toggleFloatingPill } from "../../lib/platform";
import { useWorkspace } from "../../state/workspace";

type Tab = "all" | "translating" | "completed" | "manga";

export function LibraryWorkspace() {
  const {
    api, books, activeBookPath, currentJob, etaText,
    selectBook, openBookInEpubStudio, openBookInProgress, deleteBook,
    runJob, stopJob, importPickedFiles, importDroppedFiles, setPillVisible, pillVisible,
  } = useWorkspace(
    useShallow((s) => ({
      api: s.api,
      books: s.books,
      activeBookPath: s.activeBookPath,
      currentJob: s.currentJob,
      etaText: s.etaText,
      selectBook: s.selectBook,
      openBookInEpubStudio: s.openBookInEpubStudio,
      openBookInProgress: s.openBookInProgress,
      deleteBook: s.deleteBook,
      runJob: s.runJob,
      stopJob: s.stopJob,
      importPickedFiles: s.importPickedFiles,
      importDroppedFiles: s.importDroppedFiles,
      setPillVisible: s.setPillVisible,
      pillVisible: s.pillVisible,
    })),
  );

  const [tab, setTab] = useState<Tab>("all");
  const [dragging, setDragging] = useState(false);
  const [menuState, setMenuState] = useState<{ book: BookCard; x: number; y: number } | null>(null);
  const [confirmDelete, setConfirmDelete] = useState<BookCard | null>(null);
  const [detailsBook, setDetailsBook] = useState<BookCard | null>(null);
  const menuRef = useRef<HTMLDivElement>(null);
  const updateEpub = useUpdateEpub(api);

  useEffect(() => {
    if (!menuState) return;
    const onDown = (e: MouseEvent) => {
      if (menuRef.current?.contains(e.target as Node)) return;
      setMenuState(null);
    };
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && setMenuState(null);
    window.addEventListener("mousedown", onDown);
    window.addEventListener("keydown", onKey);
    return () => {
      window.removeEventListener("mousedown", onDown);
      window.removeEventListener("keydown", onKey);
    };
  }, [menuState]);

  const jobIsActive = !!currentJob && ["queued", "running", "waiting", "stopping"].includes(currentJob.state);

  const isBookActiveJob = (b: BookCard) => {
    if (!jobIsActive || !currentJob) return false;
    const base = b.name.toLowerCase();
    return currentJob.inputs.some(
      (p) =>
        p === b.path ||
        p === b.source_path ||
        p === b.output_folder ||
        (base && p.split(/[\\/]/).pop()?.toLowerCase() === base),
    );
  };

  const liveProgress = (b: BookCard) => {
    if (isBookActiveJob(b) && currentJob?.progress && currentJob.kind === "translate") {
      const total = currentJob.progress.total || b.total_chapters;
      const completed = currentJob.progress.completed ?? b.completed_chapters;
      const percent = total > 0 ? Math.min(100, Math.round((completed / total) * 1000) / 10) : b.percent;
      return { total, completed, percent };
    }
    return { total: b.total_chapters, completed: b.completed_chapters, percent: b.percent };
  };

  const effectiveStatus = (b: BookCard) => {
    if (isBookActiveJob(b) && currentJob?.kind === "translate") return "translating";
    return b.status;
  };

  const activeBook = useMemo(() => {
    const running = books.find((b) => isBookActiveJob(b));
    if (running) return running;
    return (
      books.find((b) => effectiveStatus(b) === "translating") ??
      books.find((b) => b.path === activeBookPath || b.source_path === activeBookPath || b.output_folder === activeBookPath) ??
      books[0]
    );
  }, [books, activeBookPath, currentJob]);

  const counts = useMemo(() => {
    let translating = 0;
    let completed = 0;
    let manga = 0;
    for (const b of books) {
      const st = effectiveStatus(b);
      if (st === "translating") translating++;
      else if (st === "completed") completed++;
      else if (st === "manga") manga++;
    }
    return { all: books.length, translating, completed, manga };
  }, [books, currentJob]);

  // "Card Size" and "Sort by" from Settings; read when the Library opens.
  const [cardSize, setCardSize] = useState<unknown>("compact");
  const [sort, setSort] = useState<LibrarySort>("date");
  useEffect(() => {
    let alive = true;
    void Promise.resolve()
      .then(() => api?.config())
      .then((view) => {
        if (!alive || !view) return;
        setCardSize(view.config.epub_library_card_size);
        setSort(normalizeSort(view.config.epub_library_sort));
      })
      .catch(() => undefined);
    return () => { alive = false; };
  }, [api]);

  const visible = useMemo(() => {
    const list = tab === "all" ? books : books.filter((b) => effectiveStatus(b) === tab);
    return sortBooks(list, sort);
  }, [books, tab, currentJob, sort]);

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault();
    setDragging(false);
    if (e.dataTransfer.files?.length) {
      void importDroppedFiles(e.dataTransfer.files);
    }
  };

  const tabs: Array<{ id: Tab; label: string; count: number }> = [
    { id: "all", label: "All Books", count: counts.all },
    { id: "translating", label: "Translating", count: counts.translating },
    { id: "completed", label: "Completed", count: counts.completed },
    { id: "manga", label: "Manga", count: counts.manga },
  ];

  const coverUrl = (b: BookCard) => (api ? api.assetUrl(b.cover_url) : null);

  const openBookMenu = (e: React.MouseEvent, book: BookCard) => {
    e.stopPropagation();
    const rect = (e.currentTarget as HTMLElement).getBoundingClientRect();
    const menuW = 196;
    const x = Math.min(Math.max(8, rect.right - menuW), window.innerWidth - menuW - 8);
    const y = Math.min(rect.bottom + 6, window.innerHeight - 250);
    setMenuState({ book, x, y });
  };

  const openInWorkspace = (book: BookCard, ws: "translate" | "epub" | "progress") => {
    if (ws === "epub") openBookInEpubStudio(book);
    else if (ws === "progress") openBookInProgress(book);
    else selectBook(book);
    setMenuState(null);
  };

  const bannerRunning = activeBook ? isBookActiveJob(activeBook) : false;
  const bannerProg = activeBook ? liveProgress(activeBook) : null;
  const bannerLabel = bannerRunning
    ? currentJob?.kind === "glossary"
      ? "Extracting Glossary"
      : currentJob?.kind === "qa"
        ? "QA Scanning"
        : currentJob?.kind === "compile"
          ? "Compiling EPUB"
          : "Active Translation"
    : activeBook?.status === "completed"
      ? "Completed"
      : (bannerProg?.completed ?? 0) > 0
        ? "In Progress"
        : "Not Started";

  return (
    <div
      className="flex h-full flex-col bg-canvas px-7 py-6"
      onDragOver={(e) => { e.preventDefault(); setDragging(true); }}
      onDragLeave={() => setDragging(false)}
      onDrop={handleDrop}
    >
      <div className="flex w-full flex-1 flex-col gap-5 overflow-hidden">
        {/* Header */}
        <header className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-4">
            <h1 className="text-[24px] font-semibold tracking-[-0.025em] text-fg">Library</h1>
            <div role="tablist" className="inline-flex rounded-[8px] bg-[var(--hairline)] p-0.5">
              {tabs.map((t) => (
                <button
                  key={t.id}
                  role="tab"
                  aria-selected={tab === t.id}
                  onClick={() => setTab(t.id)}
                  className={`inline-flex items-center gap-1.5 rounded-[6px] px-3 py-1 text-[12.5px] font-medium transition-colors ${
                    tab === t.id ? "bg-[var(--hairline-strong)] text-fg shadow-sm" : "text-muted hover:text-fg"
                  }`}
                >
                  <span>{t.label}</span>
                  <span className="text-[11px] opacity-65 tabular-nums">{t.count}</span>
                </button>
              ))}
            </div>
          </div>
          <button
            onClick={() => void importPickedFiles()}
            className="flex items-center gap-1.5 rounded-[8px] bg-accent px-3.5 py-2 text-[13px] font-medium text-[var(--accent-fg)] hover:opacity-95"
          >
            <FilePlus2 size={14} /> Import Book
          </button>
        </header>

        {/* Active / Selected Book Banner */}
        {activeBook && bannerProg && (
          <section className="flex items-center justify-between gap-4 rounded-[12px] border border-hairline bg-card px-5 py-3.5">
            <div className="flex min-w-0 flex-1 items-center gap-4">
              {coverUrl(activeBook) ? (
                <img
                  src={coverUrl(activeBook)!}
                  alt=""
                  className="h-14 w-10 shrink-0 rounded-[5px] object-cover shadow-md"
                />
              ) : (
                <div
                  className="flex h-14 w-10 shrink-0 items-center justify-center rounded-[5px] text-white shadow-md"
                  style={{ background: activeBook.accent }}
                >
                  <BookOpen size={16} />
                </div>
              )}
              <div className="min-w-0 flex-1">
                <div className="flex items-center gap-2 text-[11px] font-semibold uppercase tracking-wider text-muted">
                  <span>{bannerLabel}</span>
                  {bannerRunning && etaText && (
                    <span className="font-normal normal-case tracking-normal text-muted">· {etaText}</span>
                  )}
                </div>
                <div className="truncate text-[15px] font-semibold tracking-[-0.015em] text-fg">
                  {activeBook.title}
                  {activeBook.author ? (
                    <span className="text-[12.5px] font-normal text-muted"> · {activeBook.author}</span>
                  ) : activeBook.name !== activeBook.title ? (
                    <span className="font-mono text-[12px] font-normal text-muted"> · {activeBook.name}</span>
                  ) : null}
                </div>
                <div className="mt-1.5 flex items-center gap-3">
                  <div className="h-1.5 flex-1 overflow-hidden rounded-full bg-[var(--hairline)]">
                    <div
                      className="progress-gradient h-full rounded-full transition-all duration-300"
                      style={{ width: `${bannerProg.percent}%` }}
                    />
                  </div>
                  <span className="text-[12px] text-muted tabular-nums">
                    Chapter {bannerProg.completed} of {bannerProg.total || "—"} · {bannerProg.percent}%
                  </span>
                </div>
              </div>
            </div>
            <div className="flex shrink-0 items-center gap-2">
              {bannerRunning ? (
                <button
                  aria-label="Pause or stop active job"
                  onClick={() => void stopJob(false)}
                  className="rounded-[8px] border border-hairline bg-field p-2 text-fg hover:bg-card-hover"
                >
                  <Pause size={15} />
                </button>
              ) : (
                <button
                  aria-label="Run translation"
                  disabled={jobIsActive}
                  title={jobIsActive ? "Another job is currently running" : "Run translation"}
                  onClick={() => void runJob("translate", [activeBook.source_path || activeBook.path])}
                  className="rounded-[8px] bg-ok p-2 text-white hover:opacity-95 disabled:opacity-40"
                >
                  <Play size={15} fill="currentColor" />
                </button>
              )}
              <button
                aria-label="Toggle floating progress pill"
                onClick={() => {
                  void toggleFloatingPill().then((usedNative) => {
                    if (!usedNative) setPillVisible(!pillVisible);
                  });
                }}
                className="rounded-[8px] border border-hairline bg-field p-2 text-muted hover:text-fg"
              >
                <PictureInPicture2 size={15} />
              </button>
            </div>
          </section>
        )}

        {/* Craft-Style Ambient Cover-Tinted Novel Cards Grid */}
        <div className="flex-1 overflow-y-auto pr-1">
          {visible.length === 0 ? (
            <div className="relative flex min-h-[300px] flex-col items-center justify-center gap-2.5 overflow-hidden rounded-[12px] border border-dashed border-hairline px-6 py-16 text-center text-muted">
              <HalgakosTrace align="center" className="top-4" />
              <div className="relative z-10 text-[14.5px] font-semibold text-fg">
                {tab === "all"
                  ? "Your Library is empty"
                  : tab === "translating"
                    ? "No books currently translating"
                    : tab === "completed"
                      ? "No completed books yet"
                      : "No manga archives yet"}
              </div>
              <div className="relative z-10 max-w-sm text-[12.5px]">
                {tab === "all"
                  ? "Import an EPUB, PDF, or TXT below to begin translating."
                  : "Switch to All Books or start a translation to see progress here."}
              </div>
            </div>
          ) : (
            <div className="grid" style={libraryGridStyle(cardSize)} data-testid="library-grid">
              {visible.map((book) => {
                const img = coverUrl(book);
                const prog = liveProgress(book);
                const status = effectiveStatus(book);
                const bookRunning = isBookActiveJob(book);
                const statusLabel =
                  bookRunning && currentJob?.kind === "glossary"
                    ? "Extracting Glossary"
                    : status === "translating"
                      ? "In Progress"
                      : status === "completed"
                        ? "Completed"
                        : status === "manga"
                          ? "Manga"
                          : "Not Started";
                return (
                  <div
                    key={book.id}
                    role="button"
                    tabIndex={0}
                    onClick={() => selectBook(book)}
                    onKeyDown={(e) => {
                      if (e.key === "Enter" || e.key === " ") {
                        e.preventDefault();
                        selectBook(book);
                      }
                    }}
                    className="group relative flex flex-col overflow-hidden rounded-[12px] border border-hairline bg-card text-left transition-all duration-150 hover:border-hairline-strong hover:bg-card-hover"
                  >
                    {/* 3:4 Book-Style Portrait Cover Stage (flush edge-to-edge) */}
                    <div
                      style={{
                        background: `radial-gradient(circle at 50% 40%, ${book.accent}38 0%, ${book.accent}14 68%, transparent 100%)`,
                        aspectRatio: libraryCoverAspect(cardSize),
                      }}
                      className="relative w-full overflow-hidden border-b border-hairline"
                    >
                      {img ? (
                        <img
                          src={img}
                          alt=""
                          className="h-full w-full object-cover transition-transform duration-200 group-hover:scale-[1.03]"
                        />
                      ) : (
                        <div
                          className="flex h-full w-full items-center justify-center"
                          style={{ background: `${book.accent}33` }}
                        >
                          <BookOpen size={32} style={{ color: book.accent }} />
                        </div>
                      )}
                      <span className="absolute left-2 top-2 rounded-full bg-black/55 px-2 py-0.5 text-[10.5px] font-medium text-white/95 backdrop-blur-sm">
                        {statusLabel}
                      </span>
                      <button
                        type="button"
                        aria-label={`More options for ${book.title}`}
                        onClick={(e) => openBookMenu(e, book)}
                        className="absolute right-2 top-2 flex h-7 w-7 items-center justify-center rounded-[7px] bg-black/45 text-white/90 backdrop-blur-sm transition-colors hover:bg-black/70"
                      >
                        <MoreVertical size={14} />
                      </button>
                    </div>

                    {/* Card Metadata */}
                    <div className="flex flex-1 flex-col p-3.5">
                      <div className="truncate font-semibold tracking-[-0.015em] text-fg" style={{ fontSize: `${libraryCardPreset(cardSize).titlePt}pt` }} title={book.title}>
                        {book.title}
                      </div>
                      <div className="mt-0.5 truncate text-[11.5px] text-muted">
                        {book.author || "Unknown author"}
                      </div>
                      <div className="mt-3 h-1.5 w-full overflow-hidden rounded-full bg-[var(--hairline)]">
                        <div
                          className={`h-full rounded-full ${status === "completed" ? "bg-ok" : "bg-accent"}`}
                          style={{ width: `${prog.percent}%` }}
                        />
                      </div>
                      <div className="mt-1.5 flex items-center justify-between text-[11.5px] tabular-nums">
                        <span className={status === "completed" ? "font-medium text-ok" : "font-medium text-accent"}>
                          {status === "completed" ? "Completed" : `${prog.percent}%`}
                        </span>
                        <span className="text-muted">
                          {prog.total > 0 ? `${prog.completed} / ${prog.total} ch` : `${Math.round(book.size / 1024)} KB`}
                        </span>
                      </div>
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </div>

        {/* Dropover-inspired Ambient Drop Shelf */}
        <div
          className={`flex items-center justify-center gap-2.5 rounded-[12px] border border-dashed px-4 py-3.5 text-[12.5px] transition-all duration-150 ${
            dragging
              ? "border-accent bg-accent-soft text-fg"
              : "border-[var(--hairline-strong)] bg-card/40 text-muted"
          }`}
        >
          <UploadCloud size={15} className={dragging ? "text-accent" : "text-muted"} />
          <span>
            {dragging ? "Release to import into Glossarion Library" : "Drop EPUB, PDF, TXT, or Glossary CSV anywhere to queue"}
          </span>
        </div>
      </div>

      {/* Portaled Book Options Menu */}
      {menuState && createPortal(
        <div
          ref={menuRef}
          role="menu"
          style={{ position: "fixed", left: menuState.x, top: menuState.y, width: 196 }}
          className="z-[100] overflow-hidden rounded-[10px] border border-[var(--hairline-strong)] bg-popover p-1.5 text-[12.5px] shadow-[var(--shadow)]"
        >
          <button
            type="button"
            role="menuitem"
            onClick={() => openInWorkspace(menuState.book, "translate")}
            className="flex w-full items-center gap-2 rounded-[6px] px-2.5 py-1.5 text-left text-fg hover:bg-[var(--hairline)]"
          >
            <Languages size={13} className="text-muted" /> Open in Translate
          </button>
          <button
            type="button"
            role="menuitem"
            onClick={() => openInWorkspace(menuState.book, "epub")}
            className="flex w-full items-center gap-2 rounded-[6px] px-2.5 py-1.5 text-left text-fg hover:bg-[var(--hairline)]"
          >
            <BookOpen size={13} className="text-muted" /> Open in EPUB Studio
          </button>
          <button
            type="button"
            role="menuitem"
            onClick={() => openInWorkspace(menuState.book, "progress")}
            className="flex w-full items-center gap-2 rounded-[6px] px-2.5 py-1.5 text-left text-fg hover:bg-[var(--hairline)]"
          >
            <Activity size={13} className="text-muted" /> Chapter Progress
          </button>
          <button
            type="button"
            role="menuitem"
            onClick={() => {
              setDetailsBook(menuState.book);
              setMenuState(null);
            }}
            className="flex w-full items-center gap-2 rounded-[6px] px-2.5 py-1.5 text-left text-fg hover:bg-[var(--hairline)]"
          >
            <Info size={13} className="text-muted" /> Book Details
          </button>
          {(menuState.book.output_folder || menuState.book.path) && (
            <button
              type="button"
              role="menuitem"
              onClick={() => {
                void revealPath(menuState.book.output_folder || menuState.book.path);
                setMenuState(null);
              }}
              className="flex w-full items-center gap-2 rounded-[6px] px-2.5 py-1.5 text-left text-fg hover:bg-[var(--hairline)]"
            >
              <FolderOpen size={13} className="text-muted" /> Reveal Folder
            </button>
          )}
          {canUpdateEpub(menuState.book) && (
            <button
              type="button"
              role="menuitem"
              title={UPDATE_EPUB_TOOLTIP}
              onClick={() => {
                updateEpub.start(menuState.book);
                setMenuState(null);
              }}
              className="flex w-full items-center gap-2 rounded-[6px] px-2.5 py-1.5 text-left text-fg hover:bg-[var(--hairline)]"
            >
              <RefreshCw size={13} className="text-muted" /> {UPDATE_EPUB_LABEL}
            </button>
          )}
          <div className="my-1 border-t border-hairline" />
          <button
            type="button"
            role="menuitem"
            onClick={() => {
              setConfirmDelete(menuState.book);
              setMenuState(null);
            }}
            className="flex w-full items-center gap-2 rounded-[6px] px-2.5 py-1.5 text-left text-danger hover:bg-danger/10"
          >
            <Trash2 size={13} /> Delete Book…
          </button>
        </div>,
        document.body,
      )}

      {updateEpub.dialogs}

      {detailsBook && api && (
        <BookDetailsModal api={api} book={detailsBook} onClose={() => setDetailsBook(null)} />
      )}

      <ConfirmModal
        open={!!confirmDelete}
        title="Delete Book from Library?"
        message={
          confirmDelete
            ? `Remove "${confirmDelete.title}" and its translation workspace folder? External source files outside the Glossarion Library folder will not be deleted.`
            : ""
        }
        confirmLabel="Delete Book"
        danger
        onCancel={() => setConfirmDelete(null)}
        onConfirm={() => {
          const target = confirmDelete;
          setConfirmDelete(null);
          if (target) void deleteBook(target.id);
        }}
      />
    </div>
  );
}
