import { useCallback, useEffect, useLayoutEffect, useRef, useState } from "react";
import { X } from "lucide-react";
import { Modal } from "../../components/Modal";

/**
 * The Interactive Images picture viewer (PySide6 ImageViewerDialog): one viewer for a card's pictures and the
 * gallery's "Open full size". It opens fitted to the window; Ctrl+wheel or + / − zoom (the wheel alone zooms
 * while the picture fits; zoomed, it scrolls), drag pans, 0 or a double-click fits, 1 shows 100 %. ← / → go
 * through the set, ↑ / ↓ to the previous / next character (from a card), Esc closes; every new picture starts
 * fitted.
 */

/** The hint under the picture (PySide6 VIEWER_HINT, verbatim). */
export const VIEWER_HINT =
  "Ctrl+wheel or + / − zoom (the wheel alone zooms while the picture fits) · drag to pan · 0 or double-click fits · " +
  "1 = 100% · ← / → pictures · ↑ / ↓ characters · Esc closes";
/** One zoom step (PySide6: 1.25x). */
export const ZOOM_STEP = 1.25;
const MIN_ZOOM = 0.05;
const MAX_ZOOM = 8;

/** The scale that fits a `nw` x `nh` picture in a `cw` x `ch` box (1 before the sizes are known). */
export function fitScale(nw: number, nh: number, cw: number, ch: number): number {
  if (!(nw > 0 && nh > 0 && cw > 0 && ch > 0)) return 1;
  return Math.min(cw / nw, ch / nh);
}

/** One zoom step in (`dir` 1) or out (-1) from `current`: 5 % up to 800 %, or 4 steps above the fit if larger. */
export function stepZoom(current: number, fit: number, dir: 1 | -1): number {
  const low = Math.min(MIN_ZOOM, fit);
  const high = Math.max(MAX_ZOOM, fit * ZOOM_STEP ** 4);
  return Math.min(high, Math.max(low, current * (dir > 0 ? ZOOM_STEP : 1 / ZOOM_STEP)));
}

export interface ViewerItem {
  /** Unique in the set (a relative path or a gallery id). */
  id: string;
  src: string;
  /** "<character> — <sheet label> (n / m)", or a chapter picture's caption. */
  title: string;
}

/** A viewer button (or a card picture menu item); `items` makes it a submenu (Regenerate sheet from…). */
export interface PictureAction {
  label: string;
  onClick?: () => void;
  disabled?: boolean;
  title?: string;
  danger?: boolean;
  items?: Array<{ label: string; onClick: () => void }>;
  /** Plain text among the buttons (a chapter picture's "v2 / 3"). */
  text?: boolean;
}

const BTN =
  "flex items-center gap-1.5 rounded-[7px] border border-hairline bg-card px-2.5 py-1 text-[12px] font-medium text-fg hover:bg-card-hover disabled:opacity-40";

/** A button that opens a small menu of choices above itself (the viewer's Regenerate sheet from…). */
function SubmenuButton({ action }: { action: PictureAction }) {
  const [open, setOpen] = useState(false);
  return (
    <div className="relative">
      <button type="button" className={BTN} disabled={action.disabled} title={action.title} aria-haspopup="menu"
        aria-expanded={open} onClick={() => setOpen((o) => !o)}>
        {action.label}
      </button>
      {open && (
        <div role="menu" className="absolute bottom-full left-0 z-30 mb-1 min-w-48 rounded-[10px] border border-[var(--hairline-strong)] bg-popover p-1.5 shadow-[var(--shadow)]">
          {(action.items ?? []).map((item) => (
            <button key={item.label} type="button" role="menuitem"
              className="block w-full rounded-[7px] px-2.5 py-1.5 text-left text-[12.5px] text-fg hover:bg-card-hover"
              onClick={() => { setOpen(false); item.onClick(); }}>
              {item.label}
            </button>
          ))}
        </div>
      )}
    </div>
  );
}

export function PictureViewer({ items, index, onIndex, onGroup, actions = [], onKey, paused = false, status = "", onClose }: {
  items: ViewerItem[];
  index: number;
  onIndex: (index: number) => void;
  /** ↑ / ↓: the previous (-1) / next (1) character (a card's viewer only). */
  onGroup?: (delta: -1 | 1) => void;
  /** The current picture's buttons (a sheet: Regenerate sheet, Rename sheet…, Move left / right, Delete sheet…). */
  actions?: PictureAction[];
  /** A key of the current picture's own (Alt+← / Alt+→, Delete); true = handled. */
  onKey?: (e: KeyboardEvent) => boolean;
  /** A dialog is open over the viewer: its keys are left alone. */
  paused?: boolean;
  /** What the current picture's job is doing (🔄 Regenerate image: "Drawing this picture again…"). */
  status?: string;
  onClose: () => void;
}) {
  const item = items[Math.min(Math.max(index, 0), items.length - 1)];
  const box = useRef<HTMLDivElement>(null);
  const [natural, setNatural] = useState<{ w: number; h: number } | null>(null);
  const [size, setSize] = useState<{ w: number; h: number }>({ w: 0, h: 0 });
  // null = fitted (a new picture starts fitted)
  const [zoom, setZoom] = useState<number | null>(null);
  useEffect(() => { setZoom(null); setNatural(null); }, [item?.id, item?.src]);
  useLayoutEffect(() => {
    const el = box.current;
    if (!el) return;
    const measure = () => setSize({ w: el.clientWidth, h: el.clientHeight });
    measure();
    const observer = typeof ResizeObserver === "undefined" ? null : new ResizeObserver(measure);
    observer?.observe(el);
    return () => observer?.disconnect();
  }, []);
  const fit = fitScale(natural?.w ?? 0, natural?.h ?? 0, size.w, size.h);
  const scale = zoom ?? fit;
  const zoomBy = useCallback((dir: 1 | -1) => setZoom((z) => stepZoom(z ?? fit, fit, dir)), [fit]);
  const go = useCallback((delta: number) => {
    const next = index + delta;
    if (next >= 0 && next < items.length) onIndex(next);
  }, [index, items.length, onIndex]);

  // the keys (a dialog over the viewer, or a box being typed in, keeps its own)
  const latest = useRef({ go, zoomBy, onGroup, onKey, onClose, paused });
  latest.current = { go, zoomBy, onGroup, onKey, onClose, paused };
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const l = latest.current;
      if (l.paused) return;
      const target = e.target as HTMLElement | null;
      if (target && (target.tagName === "INPUT" || target.tagName === "TEXTAREA" || target.isContentEditable)) return;
      if (e.key === "Escape") { e.preventDefault(); l.onClose(); return; }
      if (l.onKey?.(e)) { e.preventDefault(); return; }
      if (e.altKey || e.metaKey) return;
      const keys: Record<string, () => void> = {
        ArrowLeft: () => l.go(-1),
        ArrowRight: () => l.go(1),
        ArrowUp: () => l.onGroup?.(-1),
        ArrowDown: () => l.onGroup?.(1),
        "+": () => l.zoomBy(1),
        "=": () => l.zoomBy(1),
        "-": () => l.zoomBy(-1),
        "0": () => setZoom(null),
        "1": () => setZoom(1),
      };
      const run = keys[e.key];
      if (run) { e.preventDefault(); run(); }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, []);

  // the wheel: Ctrl+wheel zooms; the wheel alone zooms while the picture fits, scrolls once zoomed
  const fitted = zoom === null || zoom <= fit;
  const wheel = useRef({ fitted, zoomBy });
  wheel.current = { fitted, zoomBy };
  useEffect(() => {
    const el = box.current;
    if (!el) return;
    const onWheel = (e: WheelEvent) => {
      if (!e.ctrlKey && !wheel.current.fitted) return;
      e.preventDefault();
      if (e.deltaY) wheel.current.zoomBy(e.deltaY < 0 ? 1 : -1);
    };
    el.addEventListener("wheel", onWheel, { passive: false });
    return () => el.removeEventListener("wheel", onWheel);
  }, []);

  // drag to pan while zoomed
  const drag = useRef<{ x: number; y: number; left: number; top: number } | null>(null);
  const onMouseDown = (e: React.MouseEvent) => {
    const el = box.current;
    if (!el || fitted || e.button !== 0) return;
    e.preventDefault();
    drag.current = { x: e.clientX, y: e.clientY, left: el.scrollLeft, top: el.scrollTop };
  };
  useEffect(() => {
    const onMove = (e: MouseEvent) => {
      const d = drag.current;
      const el = box.current;
      if (!d || !el) return;
      el.scrollLeft = d.left - (e.clientX - d.x);
      el.scrollTop = d.top - (e.clientY - d.y);
    };
    const onUp = () => { drag.current = null; };
    window.addEventListener("mousemove", onMove);
    window.addEventListener("mouseup", onUp);
    return () => { window.removeEventListener("mousemove", onMove); window.removeEventListener("mouseup", onUp); };
  }, []);

  if (!item) return null;
  const width = natural ? Math.max(1, Math.round(natural.w * scale)) : undefined;
  const height = natural ? Math.max(1, Math.round(natural.h * scale)) : undefined;
  return (
    <Modal onClose={onClose} label={item.title} maxWidth={1600} maxHeight={1200} fill
      className="rounded-[12px] border border-[var(--hairline-strong)] bg-popover p-3 shadow-[var(--shadow)]">
      <div className="flex items-center gap-2">
        <h3 className="min-w-0 flex-1 truncate text-[13.5px] font-semibold text-fg" data-testid="viewer-title">{item.title}</h3>
        <button type="button" className={BTN} aria-label="Close the viewer" title="Close (Esc)" onClick={onClose}><X size={13} /></button>
      </div>
      <div ref={box} data-testid="viewer-box"
        className={`mt-2 min-h-0 flex-1 rounded-[8px] bg-black/30 ${fitted ? "flex items-center justify-center overflow-hidden" : "overflow-auto cursor-grab"}`}
        onMouseDown={onMouseDown} onDoubleClick={() => setZoom(null)}>
        <img key={item.src} src={item.src} alt={item.title} draggable={false} data-testid="viewer-picture"
          className={fitted ? "" : "m-auto block"} style={{ width, height, maxWidth: "none" }}
          onLoad={(e) => setNatural({ w: e.currentTarget.naturalWidth, h: e.currentTarget.naturalHeight })} />
      </div>
      <div className="mt-2 flex flex-wrap items-center gap-1.5">
        <button type="button" className={BTN} disabled={index <= 0} title="Previous picture (←)" aria-label="Previous picture" onClick={() => go(-1)}>◀</button>
        <button type="button" className={BTN} disabled={index >= items.length - 1} title="Next picture (→)" aria-label="Next picture" onClick={() => go(1)}>▶</button>
        <span className="mx-1 h-4 w-px bg-[var(--hairline)]" />
        <button type="button" className={BTN} title="Zoom out (−)" aria-label="Zoom out" onClick={() => zoomBy(-1)}>−</button>
        <span className="w-12 text-center text-[12px] text-muted" data-testid="viewer-zoom">{Math.round(scale * 100)}%</span>
        <button type="button" className={BTN} title="Zoom in (+)" aria-label="Zoom in" onClick={() => zoomBy(1)}>+</button>
        <button type="button" className={BTN} title="Fit the window (0 or double-click)" onClick={() => setZoom(null)}>Fit</button>
        <button type="button" className={BTN} title="Actual size (1)" onClick={() => setZoom(1)}>100%</button>
        {actions.length > 0 && <span className="mx-1 h-4 w-px bg-[var(--hairline)]" />}
        {actions.map((a) => a.text
          ? <span key={a.label} className="px-1 text-[12px] text-muted" title={a.title} data-testid="viewer-action-text">{a.label}</span>
          : a.items
          ? <SubmenuButton key={a.label} action={a} />
          : (
            <button key={a.label} type="button" className={`${BTN}${a.danger ? " text-danger" : ""}`} disabled={a.disabled} title={a.title}
              onClick={a.onClick}>
              {a.label}
            </button>
          ))}
        {status && (
          <span className="ml-1 flex items-center gap-1.5 text-[12px] font-medium text-accent" role="status" data-testid="viewer-status">
            <span className="h-3 w-3 animate-spin rounded-full border-2 border-current border-t-transparent" aria-hidden />
            {status}
          </span>
        )}
        {/* PySide6's viewer ends its buttons with Close */}
        <button type="button" className={`${BTN} ml-auto`} title="Close (Esc)" onClick={onClose}>Close</button>
      </div>
      <div className="mt-1.5 text-[11px] text-muted" data-testid="viewer-hint">{VIEWER_HINT}</div>
    </Modal>
  );
}
