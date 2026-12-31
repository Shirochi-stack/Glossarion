import { useEffect, useRef, useState } from "react";
import { Modal, useEscape } from "../../components/Modal";
import type { CropBox } from "../../lib/api";

/**
 * **✂ Crop…** of the Art style reference: the picture with a selection to drag (its corners, its sides, or the whole of
 * it). Only the selected part is sent as the art style; the picture file is not changed. Create reference sheet asks with
 * the same window which part of the picture to send.
 */

export const CROP_LABEL = "✂ Crop…";
export const CROP_TIP = "Use only a part of this picture as the art style (the picture file is not changed)";
const FULL: CropBox = [0, 0, 1, 1];
/** The smallest selection, as a part of the picture's side. */
const MIN_SIDE = 0.03;

const clamp = (v: number, low: number, high: number) => Math.min(high, Math.max(low, v));

/** The selection moved by `dx`, `dy` (fractions of the picture), kept inside the picture. */
export function moveCrop([l, t, r, b]: CropBox, dx: number, dy: number): CropBox {
  const x = clamp(dx, -l, 1 - r);
  const y = clamp(dy, -t, 1 - b);
  return [l + x, t + y, r + x, b + y];
}

/** The selection with the sides in `handle` ("nw", "e"…) moved by `dx`, `dy`. */
export function resizeCrop([l, t, r, b]: CropBox, handle: string, dx: number, dy: number): CropBox {
  return [
    handle.includes("w") ? clamp(l + dx, 0, r - MIN_SIDE) : l,
    handle.includes("n") ? clamp(t + dy, 0, b - MIN_SIDE) : t,
    handle.includes("e") ? clamp(r + dx, l + MIN_SIDE, 1) : r,
    handle.includes("s") ? clamp(b + dy, t + MIN_SIDE, 1) : b,
  ];
}

const HANDLES: Array<[string, string]> = [
  ["nw", "left-0 top-0 cursor-nwse-resize"], ["n", "left-1/2 top-0 cursor-ns-resize"], ["ne", "left-full top-0 cursor-nesw-resize"],
  ["w", "left-0 top-1/2 cursor-ew-resize"], ["e", "left-full top-1/2 cursor-ew-resize"],
  ["sw", "left-0 top-full cursor-nesw-resize"], ["s", "left-1/2 top-full cursor-ns-resize"], ["se", "left-full top-full cursor-nwse-resize"],
];

const BTN =
  "rounded-[7px] border border-hairline bg-card px-3 py-1.5 text-[12.5px] font-medium text-fg hover:bg-card-hover disabled:opacity-40";

export function CropImageModal({ src, name, width = 0, height = 0, box, label = "Crop the art style picture", hint = "", saveLabel = "💾 Save", onSave, onClose }: {
  src: string;
  name: string;
  width?: number;
  height?: number;
  /** The stored crop (null = the whole picture). */
  box: CropBox | null;
  label?: string;
  hint?: string;
  saveLabel?: string;
  /** Store the selection (null = the whole picture); resolves to an error message ('' = stored). */
  onSave: (box: CropBox | null) => Promise<string>;
  onClose: () => void;
}) {
  const [sel, setSel] = useState<CropBox>(box ?? FULL);
  const [size, setSize] = useState({ w: width, h: height });
  const [note, setNote] = useState("");
  const [saving, setSaving] = useState(false);
  const frame = useRef<HTMLDivElement>(null);
  const drag = useRef<{ handle: string; x: number; y: number; from: CropBox } | null>(null);
  useEscape(label, onClose);
  useEffect(() => {
    const onMove = (e: PointerEvent) => {
      const d = drag.current;
      const r = frame.current?.getBoundingClientRect();
      if (!d || !r || !r.width || !r.height) return;
      const [dx, dy] = [(e.clientX - d.x) / r.width, (e.clientY - d.y) / r.height];
      setSel(d.handle === "move" ? moveCrop(d.from, dx, dy) : resizeCrop(d.from, d.handle, dx, dy));
    };
    const onUp = () => { drag.current = null; };
    window.addEventListener("pointermove", onMove);
    window.addEventListener("pointerup", onUp);
    window.addEventListener("pointercancel", onUp);
    return () => {
      window.removeEventListener("pointermove", onMove);
      window.removeEventListener("pointerup", onUp);
      window.removeEventListener("pointercancel", onUp);
    };
  }, []);
  const start = (handle: string) => (e: React.PointerEvent) => {
    if (e.button !== 0) return;
    e.preventDefault();
    e.stopPropagation();
    drag.current = { handle, x: e.clientX, y: e.clientY, from: sel };
  };
  const whole = sel.every((v, i) => Math.abs(v - FULL[i]) < 0.001);
  const save = async () => {
    setSaving(true);
    const error = await onSave(whole ? null : sel);
    setSaving(false);
    if (error) setNote(error);
    else onClose();
  };
  const [l, t, r, b] = sel;
  const ratio = size.w && size.h ? size.w / size.h : 0.75;
  return (
    <Modal onClose={() => undefined} label={label} maxWidth={900} scroll
      className="w-fit! max-h-full! max-w-full! rounded-[12px] border border-[var(--hairline-strong)] bg-popover p-4 shadow-[var(--shadow)]">
      <div className="flex items-baseline gap-2">
        <h3 className="text-[14px] font-semibold tracking-[-0.015em] whitespace-nowrap text-fg">{label}</h3>
        <span className="w-0 flex-1 truncate text-[12px] text-muted" title={name}>{name}</span>
      </div>
      {hint && <p className="mt-1 text-[12px] text-muted">{hint}</p>}
      <div className="mt-3 flex min-w-[380px] justify-center p-1.5">
        <div ref={frame} className="relative touch-none select-none overflow-visible" data-testid="crop-frame"
          style={{ aspectRatio: `${ratio}`, width: `min(820px, 86vw, ${(ratio * 70).toFixed(2)}vh)` }}>
          <img src={src} alt={name} draggable={false} className="absolute inset-0 h-full w-full"
            onLoad={(e) => setSize({ w: e.currentTarget.naturalWidth, h: e.currentTarget.naturalHeight })} />
          {/* the part left out is dimmed */}
          <div className="pointer-events-none absolute inset-0 bg-black/60"
            style={{ clipPath: `polygon(evenodd, 0 0, 100% 0, 100% 100%, 0 100%, 0 0, ${l * 100}% ${t * 100}%, ${r * 100}% ${t * 100}%, ${r * 100}% ${b * 100}%, ${l * 100}% ${b * 100}%, ${l * 100}% ${t * 100}%)` }} />
          <div className="absolute cursor-move border-2 border-accent" data-testid="crop-selection"
            style={{ left: `${l * 100}%`, top: `${t * 100}%`, width: `${(r - l) * 100}%`, height: `${(b - t) * 100}%` }}
            onPointerDown={start("move")}>
            {HANDLES.map(([h, place]) => (
              <span key={h} data-testid={`crop-handle-${h}`} onPointerDown={start(h)}
                className={`absolute h-3.5 w-3.5 -translate-x-1/2 -translate-y-1/2 rounded-[4px] border-2 border-white bg-accent shadow ${place}`} />
            ))}
          </div>
        </div>
      </div>
      {note && <p className="mt-1.5 text-[12px] text-warn" role="alert">{note}</p>}
      <div className="mt-2 flex items-center gap-2">
        <button type="button" className={BTN} disabled={whole} title="Select the whole picture" onClick={() => setSel(FULL)}>Reset</button>
        <span className="flex-1 text-[12px] whitespace-nowrap text-muted tabular-nums" data-testid="crop-size">
          {size.w ? `${Math.round((r - l) * size.w)} × ${Math.round((b - t) * size.h)} px` : ""}
        </span>
        <button type="button" className={BTN} onClick={onClose}>Cancel</button>
        <button type="button" disabled={saving} onClick={() => void save()}
          className="rounded-[7px] bg-accent px-3.5 py-1.5 text-[12.5px] font-semibold text-white hover:opacity-95 disabled:opacity-40">
          {saveLabel}
        </button>
      </div>
    </Modal>
  );
}
