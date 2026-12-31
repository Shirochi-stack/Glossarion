import { useCallback, useEffect, useLayoutEffect, useRef, useState } from "react";
import { ChevronLeft, ChevronRight, X } from "lucide-react";
import { Modal } from "../../components/Modal";
import type { Api } from "../../lib/api";
import { isTauri, pickSavePath } from "../../lib/platform";

/**
 * The Interactive Images picture viewer (PySide6 ImageViewerDialog): one viewer for a card's pictures and the
 * gallery's "Open full size". It opens fitted to the window; Ctrl+wheel or + / − zoom (the wheel alone zooms
 * while the picture fits; zoomed, it scrolls), drag pans, 0 or a double-click fits, 1 shows 100 %. ← / → go
 * through the set, ↑ / ↓ to the previous / next character (from a card), Esc closes; every new picture starts
 * fitted. The window takes the picture's shape, up to the size of the screen. 💾 Save image… (Ctrl+S) copies the
 * picture's file to a place of your choice.
 */

/** The ⓘ tooltip (PySide6 VIEWER_HINT, verbatim). */
export const VIEWER_HINT =
  "Ctrl+wheel or + / − zoom (the wheel alone zooms while the picture fits) · drag to pan · 0 or double-click fits · " +
  "1 = 100% · ← / → pictures · ↑ / ↓ characters · Ctrl+S saves · Esc closes";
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
  /** The picture's size when it is known (the window opens in its shape), and a small copy shown until it is loaded. */
  width?: number;
  height?: number;
  thumb?: string;
  /** The file's own name, when `src` does not hold it (`rel`). */
  file?: string;
}

export const SAVE_IMAGE_LABEL = "💾 Save image…";
export const SAVE_IMAGE_TIP = "Save a copy of this picture's file (Ctrl+S)";
/** How a save ended; null = cancelled. */
export type SaveResult = { ok: boolean; text: string } | null;

/** 💾 Save image…: the original file behind `src` (whole, not its crop or its reduced copy), its bytes unchanged. */
export async function savePicture(api: Api, { src, file }: Pick<ViewerItem, "src" | "file">): Promise<SaveResult> {
  try {
    const url = new URL(src);
    const name = file || (url.searchParams.get("rel") ?? "").split("/").pop() || "picture.png";
    if (isTauri()) {
      const target = await pickSavePath({ title: "Save image", defaultPath: name, filters: [{ name: "Image", extensions: [name.split(".").pop() ?? "png"] }] });
      if (!target) return null;
      return { ok: true, text: `Saved as ${(await api.interactiveSavePicture(src, target)).path}` };
    }
    // a browser tab: its own download
    for (const reduced of ["thumb", "crop"]) url.searchParams.delete(reduced);
    const answer = await fetch(url);
    if (!answer.ok) throw new Error("No such picture");
    const a = document.createElement("a");
    a.href = URL.createObjectURL(await answer.blob());
    a.download = name;
    a.click();
    URL.revokeObjectURL(a.href);
    return { ok: true, text: `Saved as ${name}` };
  } catch (e) {
    return { ok: false, text: `The picture was not saved: ${e instanceof Error ? e.message : String(e)}` };
  }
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

/** An action that cannot be used: greyed text and icon, no hover highlight. */
const OFF = "enabled:hover:bg-card-hover disabled:cursor-default disabled:text-muted disabled:opacity-40 disabled:grayscale";
const BTN =
  `flex items-center gap-1.5 rounded-[7px] border border-hairline bg-card px-2 py-1 text-[11.5px] font-medium whitespace-nowrap text-fg ${OFF}`;
/** An entry of a picture's or a card's menu. */
export const MENU_ITEM = `block w-full rounded-[7px] px-2.5 py-1.5 text-left text-[12.5px] text-fg ${OFF}`;
/** An action's own classes: Delete in red, ◀ / ▶ as text (greyed like the words when off). */
export const actionClass = (a: PictureAction): string =>
  `${a.danger ? " enabled:text-danger" : ""}${/[◀▶]/.test(a.label) ? " [font-variant-emoji:text]" : ""}`;
/** The window around the picture: its padding, border and gaps, and across also ◀ / ▶. */
const CHROME_W = 88;
const CHROME_H = 40;
/** ◀ / ▶ beside the picture. */
const SIDE_BTN = "flex w-7 shrink-0 items-center justify-center self-stretch rounded-[7px] text-[13px] text-muted hover:bg-card-hover hover:text-fg disabled:opacity-25";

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
              className={MENU_ITEM}
              onClick={() => { setOpen(false); item.onClick(); }}>
              {item.label}
            </button>
          ))}
        </div>
      )}
    </div>
  );
}

export function PictureViewer({ items, index, onIndex, onGroup, actions = [], onKey, onSave, paused = false, status = "", onClose }: {
  items: ViewerItem[];
  index: number;
  onIndex: (index: number) => void;
  /** ↑ / ↓: the previous (-1) / next (1) character (a card's viewer only). */
  onGroup?: (delta: -1 | 1) => void;
  /** The current picture's buttons (a sheet: Regenerate sheet, Rename sheet…, Move left / right, Delete sheet…). */
  actions?: PictureAction[];
  /** A key of the current picture's own (Alt+← / Alt+→, Delete); true = handled. */
  onKey?: (e: KeyboardEvent) => boolean;
  /** 💾 Save image… / Ctrl+S on the current picture ([savePicture]). */
  onSave: (item: ViewerItem) => Promise<SaveResult>;
  /** A dialog is open over the viewer: its keys are left alone. */
  paused?: boolean;
  /** What the current picture's job is doing (🔄 Regenerate image: "Drawing this picture again…"). */
  status?: string;
  onClose: () => void;
}) {
  const item = items[Math.min(Math.max(index, 0), items.length - 1)];
  const box = useRef<HTMLDivElement>(null);
  const tools = useRef<HTMLDivElement>(null);
  const [natural, setNatural] = useState<{ w: number; h: number } | null>(null);
  // the most room the picture can take: the screen without the window's own title and buttons
  const [room, setRoom] = useState<{ w: number; h: number }>({ w: 0, h: 0 });
  // null = fitted (a new picture starts fitted)
  const [zoom, setZoom] = useState<number | null>(null);
  const [saved, setSaved] = useState<SaveResult>(null);
  useEffect(() => { setZoom(null); setNatural(null); setSaved(null); }, [item?.id, item?.src]);
  const save = () => { setSaved(null); if (item) void onSave(item).then(setSaved); };
  useLayoutEffect(() => {
    const el = box.current;
    const panel = el?.closest<HTMLElement>(".modal-panel");
    const overlay = panel?.parentElement;
    if (!el || !panel || !overlay) return;
    const measure = () => {
      const pad = getComputedStyle(overlay);
      const w = overlay.clientWidth - parseFloat(pad.paddingLeft || "0") * 2 - CHROME_W;
      const h = overlay.clientHeight - parseFloat(pad.paddingTop || "0") * 2 - CHROME_H
        - ((panel.firstElementChild as HTMLElement | null)?.offsetHeight ?? 0) - (tools.current?.offsetHeight ?? 0);
      setRoom((r) => (Math.abs(r.w - w) < 1 && Math.abs(r.h - h) < 1 ? r : { w, h }));
    };
    measure();
    const observer = typeof ResizeObserver === "undefined" ? null : new ResizeObserver(measure);
    observer?.observe(overlay);
    if (tools.current) observer?.observe(tools.current);
    return () => observer?.disconnect();
  }, []);
  const known = natural ?? (item?.width && item.height ? { w: item.width, h: item.height } : null);
  // a small picture is not blown up
  const fit = Math.min(1, fitScale(known?.w ?? 0, known?.h ?? 0, room.w, room.h));
  const scale = zoom ?? fit;
  const zoomBy = useCallback((dir: 1 | -1) => setZoom((z) => stepZoom(z ?? fit, fit, dir)), [fit]);
  const go = useCallback((delta: number) => {
    const next = index + delta;
    if (next >= 0 && next < items.length) onIndex(next);
  }, [index, items.length, onIndex]);

  // the keys (a dialog over the viewer, or a box being typed in, keeps its own)
  const latest = useRef({ go, zoomBy, onGroup, onKey, onClose, paused, save });
  latest.current = { go, zoomBy, onGroup, onKey, onClose, paused, save };
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const l = latest.current;
      if (l.paused) return;
      const target = e.target as HTMLElement | null;
      if (target && (target.tagName === "INPUT" || target.tagName === "TEXTAREA" || target.isContentEditable)) return;
      if (e.key === "Escape") { e.preventDefault(); l.onClose(); return; }
      if ((e.ctrlKey || e.metaKey) && !e.altKey && !e.shiftKey && e.key.toLowerCase() === "s") {
        e.preventDefault();
        if (!e.repeat) l.save();
        return;
      }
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
  const width = known ? Math.max(1, Math.round(known.w * scale)) : undefined;
  const height = known ? Math.max(1, Math.round(known.h * scale)) : undefined;
  // the box is the picture's size (it grows with the zoom until the screen is full, then scrolls)
  const boxStyle = known && room.w > 0 && room.h > 0
    ? { width: Math.min(room.w, Math.round(known.w * Math.max(scale, fit))), height: Math.min(room.h, Math.round(known.h * Math.max(scale, fit))) }
    : { width: 320, height: 320 };
  return (
    <Modal onClose={onClose} label={item.title} maxWidth={4000}
      className="w-fit! max-h-full! max-w-full! rounded-[12px] border border-[var(--hairline-strong)] bg-popover p-2.5 shadow-[var(--shadow)]">
      <div className="flex items-center gap-1">
        <h3 className="w-0 flex-1 truncate text-[12.5px] font-semibold text-fg" data-testid="viewer-title" title={item.title}>{item.title}</h3>
        <button type="button" className={BTN} title="Zoom out (−)" aria-label="Zoom out" onClick={() => zoomBy(-1)}>−</button>
        <span className="w-10 text-center text-[11.5px] text-muted tabular-nums" data-testid="viewer-zoom">{Math.round(scale * 100)}%</span>
        <button type="button" className={BTN} title="Zoom in (+)" aria-label="Zoom in" onClick={() => zoomBy(1)}>+</button>
        <button type="button" className={BTN} title="Fit the window (0 or double-click)" onClick={() => setZoom(null)}>Fit</button>
        <button type="button" className={BTN} title="Actual size (1)" onClick={() => setZoom(1)}>100%</button>
        <span className="cursor-help px-1 text-[12.5px] text-muted" title={VIEWER_HINT} aria-label={VIEWER_HINT} role="note" data-testid="viewer-hint">ⓘ</span>
        <button type="button" className={BTN} aria-label="Close the viewer" title="Close (Esc)" onClick={onClose}><X size={13} /></button>
      </div>
      <div className="mt-2 flex justify-center gap-1">
        <button type="button" className={SIDE_BTN} disabled={index <= 0} title="Previous picture (←)" aria-label="Previous picture" onClick={() => go(-1)}><ChevronLeft size={18} /></button>
        <div className="flex min-w-0 flex-1 justify-center">
          <div ref={box} data-testid="viewer-box" style={boxStyle}
            className={`shrink-0 rounded-[6px] ${fitted ? "flex items-center justify-center overflow-hidden" : "overflow-auto cursor-grab"}`}
            onMouseDown={onMouseDown} onDoubleClick={() => setZoom(null)}>
            <img key={item.src} src={item.src} alt={item.title} draggable={false} data-testid="viewer-picture" decoding="async"
              className={fitted ? "" : "m-auto block"}
              style={{ width, height, maxWidth: "none", ...(!natural && item.thumb ? { background: `url("${item.thumb}") center / 100% 100%` } : {}) }}
              onLoad={(e) => setNatural({ w: e.currentTarget.naturalWidth, h: e.currentTarget.naturalHeight })} />
          </div>
        </div>
        <button type="button" className={SIDE_BTN} disabled={index >= items.length - 1} title="Next picture (→)" aria-label="Next picture" onClick={() => go(1)}><ChevronRight size={18} /></button>
      </div>
      <div ref={tools} className="mt-2 flex flex-wrap items-center gap-1" data-testid="viewer-actions">
        {actions.map((a) => a.text
          ? <span key={a.label} className="px-0.5 text-[11.5px] text-muted tabular-nums" title={a.title} data-testid="viewer-action-text">{a.label}</span>
          : a.items
          ? <SubmenuButton key={a.label} action={a} />
          : (
            <button key={a.label} type="button" className={`${BTN}${actionClass(a)}`} disabled={a.disabled} title={a.title}
              onClick={a.onClick}>
              {a.label}
            </button>
          ))}
        <button type="button" className={BTN} title={SAVE_IMAGE_TIP} onClick={save}>{SAVE_IMAGE_LABEL}</button>
        {saved && (
          <span className={`ml-1 max-w-72 truncate text-[11.5px] ${saved.ok ? "text-muted" : "text-danger"}`} title={saved.text}
            role={saved.ok ? "status" : "alert"} data-testid="viewer-saved">
            {saved.text}
          </span>
        )}
        {status && (
          <span className="ml-1 flex items-center gap-1.5 text-[11.5px] font-medium whitespace-nowrap text-accent" role="status" data-testid="viewer-status">
            <span className="h-3 w-3 animate-spin rounded-full border-2 border-current border-t-transparent" aria-hidden />
            {status}
          </span>
        )}
        {/* PySide6's viewer ends its buttons with Close */}
        <button type="button" className={`${BTN} ml-auto`} title="Close (Esc)" onClick={onClose}>Close</button>
      </div>
    </Modal>
  );
}
