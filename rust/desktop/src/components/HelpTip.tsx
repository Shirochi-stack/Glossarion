import { useCallback, useEffect, useId, useLayoutEffect, useRef, useState, type FocusEvent, type PointerEvent, type ReactNode } from "react";
import { createPortal } from "react-dom";
import { Info } from "lucide-react";
import { shortLine } from "../lib/shortDescriptions";
import { useDismiss } from "./controls";

const SHOW_DELAY = 250;
/** Time to move the pointer from the label into the tooltip (to scroll or copy a long text). */
const HIDE_DELAY = 120;
const EDGE = 8;

/** The settings data keeps the entities of PySide6's rich-text tooltips. */
const plain = (text: string) => text.replace(/&lt;/g, "<").replace(/&gt;/g, ">").replace(/&amp;/g, "&").trim();

/** The tooltip on screen: only one at a time, and a pinned one is not replaced by hovering. */
let shown: { pinned: boolean; close: () => void } | null = null;

/** Hover, focus and click behaviour of a description's tooltip, and the tooltip itself. */
function useHelpTip(text: string, name: string) {
  const id = useId();
  const [anchor, setAnchor] = useState<HTMLElement | null>(null);
  const [pos, setPos] = useState<{ left: number; top: number } | null>(null);
  const iconRef = useRef<HTMLButtonElement>(null);
  const lineRef = useRef<HTMLDivElement>(null);
  const tipRef = useRef<HTMLDivElement>(null);
  const timer = useRef(0);
  const openedAt = useRef(0);
  const own = useRef<{ pinned: boolean; close: () => void } | null>(null);

  const close = useCallback(() => {
    window.clearTimeout(timer.current);
    if (shown === own.current) shown = null;
    own.current = null;
    setAnchor(null);
    setPos(null);
  }, []);
  useEffect(() => close, [close]);

  const open = (el: HTMLElement, pinned: boolean) => {
    window.clearTimeout(timer.current);
    if (shown && shown !== own.current) {
      if (shown.pinned && !pinned) return;
      shown.close();
    }
    own.current = shown = { pinned: pinned || !!own.current?.pinned, close };
    openedAt.current = Date.now();
    setAnchor((now) => now ?? el);
  };
  const hideSoon = () => {
    window.clearTimeout(timer.current);
    if (!own.current?.pinned) timer.current = window.setTimeout(close, HIDE_DELAY);
  };

  const place = useCallback(() => {
    const tip = tipRef.current;
    if (!anchor || !tip) return;
    const at = anchor.getBoundingClientRect();
    const { width, height } = tip.getBoundingClientRect();
    // under the short line too, so it stays readable
    const line = lineRef.current?.getBoundingClientRect() ?? at;
    const below = Math.max(at.bottom, line.bottom) + 6;
    const above = Math.min(at.top, line.top) - 6 - height;
    setPos({
      left: Math.max(EDGE, Math.min(at.left, window.innerWidth - width - EDGE)),
      top: Math.max(EDGE, below + height > window.innerHeight - EDGE && above >= EDGE ? above : Math.min(below, window.innerHeight - height - EDGE)),
    });
  }, [anchor]);
  useLayoutEffect(place, [place, text]);

  useDismiss(!!anchor, close, [iconRef, tipRef]);
  useEffect(() => {
    if (!anchor) return;
    // Escape closes the tooltip first, then what is under it
    const onKey = (e: KeyboardEvent) => {
      if (e.key !== "Escape") return;
      e.stopPropagation();
      close();
    };
    const onScroll = (e: Event) => {
      if (tipRef.current?.contains(e.target as Node)) return;
      // the browser scrolls an icon into view when Tab reaches it: that keeps the tooltip
      if (document.activeElement === iconRef.current && Date.now() - openedAt.current < 400) place();
      else close();
    };
    window.addEventListener("keydown", onKey, true);
    window.addEventListener("scroll", onScroll, true);
    window.addEventListener("resize", close);
    return () => {
      window.removeEventListener("keydown", onKey, true);
      window.removeEventListener("scroll", onScroll, true);
      window.removeEventListener("resize", close);
    };
  }, [anchor, close, place]);

  /** For the label and the short line. */
  const hover = text ? {
    onPointerEnter: (e: PointerEvent<HTMLElement>) => {
      if (e.pointerType === "touch") return;
      const el = e.currentTarget;
      window.clearTimeout(timer.current);
      if (!own.current) timer.current = window.setTimeout(() => open(el, false), SHOW_DELAY);
    },
    onPointerLeave: hideSoon,
  } : {};
  const icon = text ? (
    <button
      ref={iconRef}
      type="button"
      aria-label={`About ${name}`}
      aria-describedby={anchor ? id : undefined}
      {...hover}
      onFocus={(e: FocusEvent<HTMLElement>) => open(e.currentTarget, false)}
      onBlur={hideSoon}
      onClick={(e) => {
        e.stopPropagation();
        if (own.current?.pinned) close();
        else open(e.currentTarget, true);
      }}
      className="-my-1 inline-flex h-6 w-6 shrink-0 items-center justify-center rounded-[6px] text-muted/70 hover:text-fg"
    >
      <Info size={13} />
    </button>
  ) : null;
  const tip = anchor && createPortal(
    <div
      ref={tipRef}
      id={id}
      role="tooltip"
      // a popover or dialog under it stays open while the tooltip is used
      data-gl-portal-menu="true"
      onPointerEnter={() => window.clearTimeout(timer.current)}
      onPointerLeave={hideSoon}
      onClick={(e) => e.stopPropagation()}
      style={{ position: "fixed", left: pos?.left ?? 0, top: pos?.top ?? 0, visibility: pos ? undefined : "hidden" }}
      className="z-[120] max-h-[min(60vh,480px)] w-max max-w-[min(420px,calc(100vw-16px))] overflow-y-auto rounded-[9px] border border-[var(--hairline-strong)] bg-popover px-3 py-2 text-[12.5px] font-normal leading-relaxed whitespace-pre-line text-fg shadow-[var(--shadow)] [overflow-wrap:anywhere]"
    >
      {text}
    </div>,
    document.body,
  );
  return { hover, icon, tip, lineRef };
}

/**
 * A label, its info icon and the one short line under it. The tooltip with the full description opens over any
 * of the three; the icon is there only when the tooltip says more than the line.
 * `line`: shown instead of the description's own line (why a setting is locked, a live status).
 * `children`: more on the label's line.
 */
export function HelpText({ label, name, full = "", short, line, lineId, labelClass = "", lineClass = "", children }: {
  label: ReactNode;
  /** The label as text, when `label` is more than a string. */
  name?: string;
  full?: string;
  short?: string;
  line?: string;
  lineId?: string;
  labelClass?: string;
  lineClass?: string;
  children?: ReactNode;
}) {
  const description = plain(full);
  const visible = line || shortLine(description, short);
  const { hover, icon, tip, lineRef } = useHelpTip(description === visible ? "" : description, name ?? String(label));
  return (
    <>
      <div className={`flex items-center gap-1 ${labelClass}`}>
        <span className="min-w-0 break-words" {...hover}>{label}</span>
        {icon}
        {children}
      </div>
      {visible && (
        <div ref={lineRef} id={lineId} className={`text-[12px] leading-snug text-muted ${lineClass}`}>
          <span {...hover}>{visible}</span>
        </div>
      )}
      {tip}
    </>
  );
}
