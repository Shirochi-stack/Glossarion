// Manga Settings > Advanced > Enable experimental editing tools (`experimental_translate_all`):
// PySide6's image preview then shows Brush, Eraser, Clear Strokes and a 5-50 size slider. Strokes are
// drawn over the page (brush semi-transparent red, eraser semi-transparent white) in image pixels and
// are cleared on Clear Strokes or another page; like PySide6, nothing else reads them.
import { useRef, useState, type PointerEvent as ReactPointerEvent } from "react";

export type StrokeTool = "brush" | "eraser";

export interface Stroke {
  tool: StrokeTool;
  /** width in image pixels */
  size: number;
  points: [number, number][];
}

export const BRUSH_MIN = 5;
export const BRUSH_MAX = 50;
export const BRUSH_DEFAULT = 20;

/** The config key that turns the tools on. */
export const EXPERIMENTAL_TOOLS_KEY = "experimental_translate_all";

export function experimentalToolsOn(config: Record<string, unknown> | undefined): boolean {
  return config?.[EXPERIMENTAL_TOOLS_KEY] === true;
}

/** SVG path of a stroke's points (a dot for a single point). */
export function strokePath(points: [number, number][]): string {
  if (!points.length) return "";
  const [x0, y0] = points[0];
  if (points.length === 1) return `M ${x0} ${y0} L ${x0} ${y0}`;
  return points.map(([x, y], i) => `${i ? "L" : "M"} ${x} ${y}`).join(" ");
}

export function strokeColor(tool: StrokeTool): string {
  return tool === "brush" ? "rgba(255, 0, 0, 0.706)" : "rgba(255, 255, 255, 0.784)";
}

/** Brush / Eraser / Clear Strokes buttons and the size slider. */
export function StrokeToolbar(props: {
  tool: StrokeTool | null;
  onTool: (tool: StrokeTool | null) => void;
  size: number;
  onSize: (size: number) => void;
  onClear: () => void;
}) {
  const btn = (active: boolean) =>
    `rounded px-1.5 py-0.5 ${active ? "bg-accent-soft text-accent" : "text-muted hover:text-fg"}`;
  return (
    <div className="flex items-center gap-1 rounded-[7px] border border-hairline bg-card px-2 py-1 text-[12px]" aria-label="Editing tools">
      <button
        type="button"
        title="Brush [EXPERIMENTAL]"
        aria-pressed={props.tool === "brush"}
        onClick={() => props.onTool(props.tool === "brush" ? null : "brush")}
        className={btn(props.tool === "brush")}
      >
        🖌
      </button>
      <button
        type="button"
        title="Eraser [EXPERIMENTAL]"
        aria-pressed={props.tool === "eraser"}
        onClick={() => props.onTool(props.tool === "eraser" ? null : "eraser")}
        className={btn(props.tool === "eraser")}
      >
        ✏️
      </button>
      <button type="button" title="Clear Strokes [EXPERIMENTAL]" onClick={props.onClear} className={btn(false)}>
        🧹
      </button>
      <input
        type="range"
        aria-label="Brush size"
        min={BRUSH_MIN}
        max={BRUSH_MAX}
        value={props.size}
        onChange={(e) => props.onSize(Number(e.target.value))}
        className="w-20"
      />
      <span className="w-6 text-center tabular-nums">{props.size}</span>
    </div>
  );
}

/** The drawing layer over the page image (`width` / `height`: the image's own pixels). */
export function StrokeLayer(props: {
  width: number;
  height: number;
  strokes: Stroke[];
  tool: StrokeTool | null;
  size: number;
  onStroke: (stroke: Stroke) => void;
}) {
  const svgRef = useRef<SVGSVGElement>(null);
  const [drawing, setDrawing] = useState<Stroke | null>(null);
  const toImage = (e: ReactPointerEvent): [number, number] => {
    const r = svgRef.current?.getBoundingClientRect();
    if (!r || !r.width || !r.height) return [0, 0];
    return [
      Math.round(((e.clientX - r.left) / r.width) * props.width),
      Math.round(((e.clientY - r.top) / r.height) * props.height),
    ];
  };
  const shown = drawing ? [...props.strokes, drawing] : props.strokes;
  return (
    <svg
      ref={svgRef}
      data-testid="stroke-layer"
      viewBox={`0 0 ${props.width} ${props.height}`}
      preserveAspectRatio="none"
      className="absolute inset-0 h-full w-full"
      style={{ pointerEvents: props.tool ? "auto" : "none", cursor: props.tool ? "crosshair" : undefined }}
      onPointerDown={(e) => {
        if (!props.tool) return;
        e.currentTarget.setPointerCapture?.(e.pointerId);
        setDrawing({ tool: props.tool, size: props.size, points: [toImage(e)] });
      }}
      onPointerMove={(e) => {
        if (!drawing) return;
        setDrawing({ ...drawing, points: [...drawing.points, toImage(e)] });
      }}
      onPointerUp={() => {
        if (drawing) props.onStroke(drawing);
        setDrawing(null);
      }}
    >
      {shown.map((s, i) => (
        <path
          key={i}
          d={strokePath(s.points)}
          stroke={strokeColor(s.tool)}
          strokeWidth={s.size}
          strokeLinecap="round"
          strokeLinejoin="round"
          fill="none"
        />
      ))}
    </svg>
  );
}
