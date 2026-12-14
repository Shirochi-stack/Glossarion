// The Manga Studio image panel (port of PySide6's manga Files list): add image files or folders, drop
// them onto the panel, reorder (buttons or drag), remove the selection, clear, list or thumbnail view.
// With an empty list the panel shows the active book's pages read-only.
import { useCallback, useEffect, useRef, useState, type DragEvent, type KeyboardEvent, type MouseEvent } from "react";
import {
  ArrowDown, ArrowUp, FilePlus2, FolderPlus, GripVertical, LayoutGrid, List, Trash2, X,
} from "lucide-react";
import type { Api, MangaPageItem } from "../../lib/api";
import { registerDropTarget } from "../../lib/dropTargets";
import { pickPaths } from "../../lib/platform";
import {
  MANGA_ARCHIVE_EXTENSIONS, MANGA_IMAGE_EXTENSIONS, appendUnique, basename, expandMangaPaths, moveSelected,
  moveTo, naturalCompare,
} from "./imageList";

const VIEW_KEY = "gl-manga-list-view";

export interface MangaImageListProps {
  api: Api;
  /** The user's image list; [] = show the active book's pages. */
  imageList: string[];
  /** Pages to show (the list's pages in list order, or the book's pages). */
  pages: MangaPageItem[];
  currentPath: string | null;
  onOpen: (path: string) => void;
  /** A new list (added, removed, reordered, cleared); the caller stores it. */
  onListChange: (next: string[]) => void;
  /** Editing is off while a manga job runs (PySide6 does the same). */
  disabled?: boolean;
  onNotice?: (text: string) => void;
}

export function MangaImageList({
  api, imageList, pages, currentPath, onOpen, onListChange, disabled = false, onNotice,
}: MangaImageListProps) {
  const listMode = imageList.length > 0;
  const [selected, setSelected] = useState<Set<string>>(new Set());
  const [anchor, setAnchor] = useState<string | null>(null);
  const [view, setView] = useState<"list" | "grid">(() => {
    try {
      return localStorage.getItem(VIEW_KEY) === "grid" ? "grid" : "list";
    } catch {
      return "list";
    }
  });
  const [dropActive, setDropActive] = useState(false);
  const [drag, setDrag] = useState<{ from: number; over: number } | null>(null);
  const [adding, setAdding] = useState(false);
  const rootRef = useRef<HTMLDivElement>(null);

  // Keep the list in a ref so async adds (dialogs, drops) append to the latest list.
  const listRef = useRef(imageList);
  listRef.current = imageList;

  // Drop the selection of entries that are gone.
  useEffect(() => {
    setSelected((prev) => {
      const keep = new Set([...prev].filter((p) => imageList.includes(p)));
      return keep.size === prev.size ? prev : keep;
    });
  }, [imageList]);

  const addPaths = useCallback(
    async (paths: string[], sortBatch: boolean) => {
      if (disabled || !paths.length) return;
      setAdding(true);
      try {
        const ordered = sortBatch ? [...paths].sort(naturalCompare) : paths;
        const images = await expandMangaPaths(api, ordered);
        if (!images.length) {
          onNotice?.("No supported images found (PNG, JPG, JPEG, GIF, BMP, WebP or CBZ).");
          return;
        }
        const next = appendUnique(listRef.current, images);
        const added = next.length - listRef.current.length;
        if (added > 0) {
          onListChange(next);
          if (!listRef.current.length) onOpen(next[0]);
        }
        onNotice?.(added > 0 ? `Added ${added} image${added === 1 ? "" : "s"}.` : "Those images are already in the list.");
      } finally {
        setAdding(false);
      }
    },
    [api, disabled, onListChange, onNotice, onOpen],
  );

  // Native (Tauri) drops land here when they hit the panel.
  useEffect(() => {
    const el = rootRef.current;
    if (!el) return;
    return registerDropTarget(el, (paths) => void addPaths(paths, true));
  }, [addPaths]);

  const addFiles = async () => {
    const picked = await pickPaths({
      multiple: true,
      title: "Select Manga Images or CBZ",
      filters: [
        { name: "Images / CBZ", extensions: [...MANGA_IMAGE_EXTENSIONS, ...MANGA_ARCHIVE_EXTENSIONS] },
        { name: "Image files", extensions: [...MANGA_IMAGE_EXTENSIONS] },
      ],
    });
    await addPaths(picked, true);
  };

  const addFolder = async () => {
    const picked = await pickPaths({ directory: true, multiple: true, title: "Select Manga Folder(s)" });
    await addPaths(picked, true);
  };

  const removeSelected = () => {
    const doomed = selected.size ? selected : currentPath ? new Set([currentPath]) : new Set<string>();
    if (!doomed.size) return;
    const next = imageList.filter((p) => !doomed.has(p));
    if (currentPath && doomed.has(currentPath)) {
      const idx = imageList.indexOf(currentPath);
      const fallback = next[Math.min(idx, next.length - 1)];
      if (fallback) onOpen(fallback);
    }
    setSelected(new Set());
    onListChange(next);
  };

  const clearAll = () => {
    setSelected(new Set());
    onListChange([]);
  };

  const effectiveSelection = (): Set<string> =>
    selected.size ? selected : currentPath ? new Set([currentPath]) : new Set<string>();

  const move = (dir: -1 | 1) => {
    const sel = effectiveSelection();
    if (!sel.size) return;
    const next = moveSelected(imageList, sel, dir);
    if (next.some((p, i) => p !== imageList[i])) onListChange(next);
  };

  const onRowClick = (e: MouseEvent, path: string, idx: number) => {
    if (listMode && (e.ctrlKey || e.metaKey)) {
      setSelected((prev) => {
        const next = new Set(prev);
        if (next.has(path)) next.delete(path);
        else next.add(path);
        return next;
      });
      setAnchor(path);
      return;
    }
    if (listMode && e.shiftKey && anchor) {
      const a = imageList.indexOf(anchor);
      if (a >= 0) {
        const [lo, hi] = a < idx ? [a, idx] : [idx, a];
        setSelected(new Set(imageList.slice(lo, hi + 1)));
        return;
      }
    }
    setSelected(listMode ? new Set([path]) : new Set());
    setAnchor(path);
    onOpen(path);
  };

  // Drag to reorder with mouse events (HTML5 drag and drop does not reach the webview while Tauri
  // owns file drops on Windows).
  const dragRef = useRef(drag);
  dragRef.current = drag;
  const dragging = drag !== null;
  useEffect(() => {
    if (!dragging) return;
    const onUp = () => {
      const d = dragRef.current;
      setDrag(null);
      if (d && d.from !== d.over) onListChange(moveTo(listRef.current, d.from, d.over));
    };
    window.addEventListener("mouseup", onUp);
    return () => window.removeEventListener("mouseup", onUp);
  }, [dragging, onListChange]);

  // Browser-style drops (files that carry a local path).
  const onDragOver = (e: DragEvent) => {
    if (disabled || !e.dataTransfer?.types?.includes("Files")) return;
    e.preventDefault();
    setDropActive(true);
  };
  const onDrop = (e: DragEvent) => {
    setDropActive(false);
    if (disabled) return;
    const files = Array.from(e.dataTransfer?.files ?? []) as Array<File & { path?: string }>;
    if (!files.length) return;
    e.preventDefault();
    e.stopPropagation();
    const paths = files.map((f) => f.path).filter((p): p is string => !!p);
    if (!paths.length) {
      onNotice?.("Dropped files have no local path here; use Add Files or Add Folder.");
      return;
    }
    void addPaths(paths, true);
  };

  const onKeyDown = (e: KeyboardEvent) => {
    if (!listMode || disabled) return;
    if (e.key === "Delete") {
      e.preventDefault();
      removeSelected();
    } else if (e.altKey && e.key === "ArrowUp") {
      e.preventDefault();
      move(-1);
    } else if (e.altKey && e.key === "ArrowDown") {
      e.preventDefault();
      move(1);
    }
  };

  const thumbUrl = (path: string) => api.assetUrl(`/api/manga/image?path=${encodeURIComponent(path)}`) ?? undefined;

  const editDisabled = disabled || !listMode;
  const iconBtn =
    "rounded-[6px] border border-hairline bg-field p-1.5 text-muted hover:bg-card-hover hover:text-fg disabled:opacity-35";

  return (
    <aside
      ref={rootRef}
      aria-label="Manga images"
      onDragOver={onDragOver}
      onDragLeave={() => setDropActive(false)}
      onDrop={onDrop}
      onKeyDown={onKeyDown}
      className={`flex w-[230px] shrink-0 flex-col border-r bg-card/50 ${
        dropActive ? "border-accent bg-accent-soft/40" : "border-hairline"
      }`}
    >
      <div className="flex flex-wrap items-center gap-1 border-b border-hairline p-2">
        <button type="button" disabled={disabled || adding} onClick={() => void addFiles()} title="Add image files (or CBZ)" className={iconBtn} aria-label="Add Files">
          <FilePlus2 size={13} />
        </button>
        <button type="button" disabled={disabled || adding} onClick={() => void addFolder()} title="Add every image in a folder" className={iconBtn} aria-label="Add Folder">
          <FolderPlus size={13} />
        </button>
        <span className="mx-0.5 h-4 w-px bg-hairline" />
        <button type="button" disabled={editDisabled} onClick={() => move(-1)} title="Move up (Alt+Up)" className={iconBtn} aria-label="Move up">
          <ArrowUp size={13} />
        </button>
        <button type="button" disabled={editDisabled} onClick={() => move(1)} title="Move down (Alt+Down)" className={iconBtn} aria-label="Move down">
          <ArrowDown size={13} />
        </button>
        <button type="button" disabled={editDisabled} onClick={removeSelected} title="Remove selected (Delete)" className={iconBtn} aria-label="Remove Selected">
          <X size={13} />
        </button>
        <button type="button" disabled={editDisabled} onClick={clearAll} title="Clear the list" className={iconBtn} aria-label="Clear All">
          <Trash2 size={13} />
        </button>
        <button
          type="button"
          onClick={() => {
            const next = view === "list" ? "grid" : "list";
            setView(next);
            try { localStorage.setItem(VIEW_KEY, next); } catch { /* ignore */ }
          }}
          title={view === "list" ? "Show thumbnails" : "Show as list"}
          aria-label={view === "list" ? "Show thumbnails" : "Show as list"}
          className={`${iconBtn} ml-auto`}
        >
          {view === "list" ? <LayoutGrid size={13} /> : <List size={13} />}
        </button>
      </div>

      {!listMode && (
        <div className="border-b border-hairline px-2.5 py-1.5 text-[11px] leading-snug text-muted">
          {pages.length ? "Showing the active book's pages. " : ""}Add images or a folder, or drop them here, to make your own list.
        </div>
      )}

      <div className="min-h-0 flex-1 overflow-y-auto p-2" tabIndex={-1}>
        {!pages.length ? (
          <div className="p-4 text-center text-[12px] text-muted">No manga images in workspace.</div>
        ) : (
          <ul role="listbox" aria-multiselectable={listMode} aria-label="Pages" className={view === "grid" ? "grid grid-cols-2 gap-1.5" : "space-y-0.5"}>
            {pages.map((p, idx) => {
              const hasTr = p.translated || (p.translation && p.translation.trim().length > 0);
              const isCurrent = p.path === currentPath;
              const isSel = selected.has(p.path);
              const dropLine = drag && drag.over === idx && drag.from !== idx;
              const name = p.name || basename(p.path);
              return (
                <li
                  key={p.path}
                  role="option"
                  aria-selected={isCurrent || isSel}
                  aria-label={name}
                  title={p.path}
                  onClick={(e) => onRowClick(e, p.path, idx)}
                  onMouseEnter={() => drag && setDrag({ ...drag, over: idx })}
                  className={`relative flex cursor-pointer select-none items-center gap-1.5 rounded-[7px] text-left text-[12px] ${
                    view === "grid" ? "flex-col p-1.5" : "px-1.5 py-1"
                  } ${
                    isCurrent ? "bg-accent-soft font-medium text-fg" : isSel ? "bg-[var(--hairline-strong)] text-fg" : "text-fg/80 hover:bg-[var(--hairline)]"
                  } ${dropLine ? (drag!.from < idx ? "shadow-[inset_0_-2px_0_var(--accent)]" : "shadow-[inset_0_2px_0_var(--accent)]") : ""}`}
                >
                  {listMode && !disabled && view === "list" && (
                    <span
                      aria-label={`Drag ${name}`}
                      onMouseDown={(e) => {
                        e.preventDefault();
                        e.stopPropagation();
                        setDrag({ from: idx, over: idx });
                      }}
                      onClick={(e) => e.stopPropagation()}
                      className="cursor-grab text-muted hover:text-fg"
                    >
                      <GripVertical size={12} />
                    </span>
                  )}
                  <img
                    src={thumbUrl(p.path)}
                    alt=""
                    loading="lazy"
                    decoding="async"
                    draggable={false}
                    className={`shrink-0 rounded-[4px] bg-field object-cover ${view === "grid" ? "h-[120px] w-full" : "h-9 w-7"}`}
                  />
                  <span className={`flex min-w-0 items-center gap-1.5 ${view === "grid" ? "w-full justify-between" : "flex-1"}`}>
                    <span className="truncate font-mono text-[11px]">{name}</span>
                    {hasTr && <span title="Translated" className="h-2 w-2 shrink-0 rounded-full bg-ok" />}
                  </span>
                </li>
              );
            })}
          </ul>
        )}
      </div>
      {listMode && selected.size > 1 && (
        <div className="border-t border-hairline px-2.5 py-1.5 text-[11px] tabular-nums text-muted">
          {selected.size} selected
        </div>
      )}
    </aside>
  );
}
