import { useEffect, useImperativeHandle, useLayoutEffect, useMemo, useRef, useState, type MouseEvent, type Ref } from "react";
import type { RelationsEdge, RelationsGraph, RelationsNode } from "../../lib/api";
import {
  bounds, layoutRelations, MAX_LABELLED_EDGES, placeLabels, wrapLabel, type Point, type Size,
} from "./relationsLayout";

// PySide6's picture (relations_diagram_dialog.py): dark in either theme, the tints are mixed with its background
const BACKGROUND = "#1b1d21";
const TINTS: Record<string, string> = { female: "#ec4899", male: "#5a9fd4" };
const EDGE = "#8b95a5";
const SELECTED_EDGE = "#e5e7eb";
const CHANGED = "#f59e0b";
const SAME_CHARACTER = "#2dd4bf";
const NAME_FONT = "600 13px Inter Variable, sans-serif";
const LABEL_FONT = "12px Inter Variable, sans-serif";
const LINE_HEIGHT = 16;
const LABEL_WRAP = 320;
const FLASH_MS = 1600;

let pen: CanvasRenderingContext2D | null | undefined;
function widthOf(text: string, font: string): number {
  if (pen === undefined) pen = document.createElement("canvas").getContext("2d");
  if (!pen) return text.length * 7;
  pen.font = font;
  return pen.measureText(text).width;
}

const nameSize = (label: string): Size => ({ w: widthOf(label, NAME_FONT) + 18, h: LINE_HEIGHT + 10 });

function labelOf(text: string): { lines: string[]; size: Size } | null {
  if (!text) return null;
  const lines = wrapLabel(text, (s) => widthOf(s, LABEL_FONT), LABEL_WRAP);
  return { lines, size: { w: Math.max(...lines.map((s) => widthOf(s, LABEL_FONT))) + 12, h: lines.length * LINE_HEIGHT + 6 } };
}

function overBackground(tint: string, strength: number): string {
  const part = (hex: string, i: number) => parseInt(hex.slice(1 + 2 * i, 3 + 2 * i), 16);
  const mixed = [0, 1, 2].map((i) => Math.round(part(BACKGROUND, i) + (part(tint, i) - part(BACKGROUND, i)) * strength));
  return `rgb(${mixed.join(",")})`;
}

function nodeTip(node: RelationsNode): string {
  const state = node.gender_only ? " (gender tracked, no relations)" : node.listed ? "" : " (not in the glossary)";
  return [node.raw_name + state, node.description].filter(Boolean).join("\n");
}

export type RelationsCanvasHandle = { jumpTo: (id: string) => void };
type View = { x: number; y: number; k: number };

/** The names and their relations: click a name, right-click either, scroll to zoom, drag to pan. */
export function RelationsCanvas({ graph, focus, selected, onSelect, onNodeMenu, onEdgeMenu, onEdgeOpen, ref }: {
  graph: RelationsGraph;
  focus: string | null;
  selected: string | null;
  onSelect: (id: string | null) => void;
  onNodeMenu: (id: string, at: Point) => void;
  onEdgeMenu: (edge: RelationsEdge, at: Point) => void;
  onEdgeOpen: (edge: RelationsEdge) => void;
  ref?: Ref<RelationsCanvasHandle>;
}) {
  // laid out by every chapter's names, so a name keeps its place while the chapter slider moves
  const arranged = JSON.stringify(graph.arrange);
  const layout = useMemo(() => {
    const { nodes, edges } = JSON.parse(arranged) as RelationsGraph["arrange"];
    return layoutRelations(
      Object.fromEntries(nodes.map((n) => [n.id, nameSize(n.label)])),
      edges.map((e) => ({ a: e.a, b: e.b, label: labelOf(e.text)?.size ?? null })),
      focus,
    );
  }, [arranged, focus]);
  const { positions } = layout;

  const nodes = graph.nodes.filter((n) => positions[n.id]);
  const drawn = new Set(nodes.map((n) => n.id));
  const edges = graph.edges.filter((e) => drawn.has(e.a) && drawn.has(e.b));
  const current = selected !== null && drawn.has(selected) ? selected : null;
  const touches = (e: RelationsEdge, id: string | null) => id !== null && (e.a === id || e.b === id);
  const labelAll = edges.length <= MAX_LABELLED_EDGES && !layout.capped;
  const labelled = edges.filter((e) =>
    labelAll ? current === null || touches(e, current) : touches(e, focus) && (current === null || touches(e, current)),
  );
  const labels = placeLabels(
    positions,
    Object.fromEntries(nodes.map((n) => [n.id, nameSize(n.label)])),
    labelled.flatMap((edge) => {
      const label = labelOf(edge.text);
      return label ? [{ edge: { ...edge, wrapped: label.lines }, size: label.size }] : [];
    }),
    edges.map((e) => [positions[e.a], positions[e.b]]),
  );
  const related = new Set(edges.filter((e) => touches(e, current)).flatMap((e) => [e.a, e.b]).concat(current ?? []));
  const colorOf = (e: RelationsEdge) =>
    e.same_character ? SAME_CHARACTER : e.changed ? CHANGED : touches(e, current) ? SELECTED_EDGE : EDGE;

  // ── the view: fitted until the user zooms or pans, again for a new arrangement ──
  const svg = useRef<SVGSVGElement>(null);
  const [view, setView] = useState<View>({ x: 0, y: 0, k: 1 });
  const moved = useRef(false);
  const fit = () => {
    const box = svg.current?.getBoundingClientRect();
    if (!box?.width || !nodes.length) return;
    const area = bounds(nodes.map((n) => {
      const { x, y } = positions[n.id];
      const { w, h } = nameSize(n.label);
      return [x - w / 2, y - h / 2, x + w / 2, y + h / 2];
    }));
    let [cx, cy] = [(area[0] + area[2]) / 2, (area[1] + area[3]) / 2];
    let [w, h] = [area[2] - area[0], area[3] - area[1]];
    if (focus !== null && drawn.has(focus)) {
      ({ x: cx, y: cy } = positions[focus]);
      w = 2 * Math.max(area[2] - cx, cx - area[0]);
      h = 2 * Math.max(area[3] - cy, cy - area[1]);
    }
    const k = Math.min(1.4, box.width / (w + 40), box.height / (h + 40));
    setView({ k, x: box.width / 2 - cx * k, y: box.height / 2 - cy * k });
  };
  const refit = useRef(fit);
  refit.current = fit;
  useLayoutEffect(() => {
    moved.current = false;
    refit.current();
  }, [layout, nodes.length === 0]);
  useEffect(() => {
    const el = svg.current;
    if (!el) return;
    const onWheel = (e: WheelEvent) => {
      e.preventDefault();
      moved.current = true;
      const box = el.getBoundingClientRect();
      const [px, py] = [e.clientX - box.left, e.clientY - box.top];
      setView((v) => {
        const k = Math.min(6, Math.max(0.01, v.k * (e.deltaY < 0 ? 1.15 : 1 / 1.15)));
        return { k, x: px - ((px - v.x) / v.k) * k, y: py - ((py - v.y) / v.k) * k };
      });
    };
    el.addEventListener("wheel", onWheel, { passive: false });
    const seen = typeof ResizeObserver === "undefined" ? null : new ResizeObserver(() => !moved.current && refit.current());
    seen?.observe(el);
    return () => {
      el.removeEventListener("wheel", onWheel);
      seen?.disconnect();
    };
  }, []);

  const [flash, setFlash] = useState<string | null>(null);
  useEffect(() => {
    if (flash === null) return;
    const timer = setTimeout(() => setFlash(null), FLASH_MS);
    return () => clearTimeout(timer);
  }, [flash]);
  useImperativeHandle(ref, () => ({
    jumpTo(id) {
      const box = svg.current?.getBoundingClientRect();
      const p = positions[id];
      if (!box || !p || !drawn.has(id)) return;
      setFlash(id);
      const [x, y] = [p.x * view.k + view.x, p.y * view.k + view.y];
      if (x > 40 && y > 20 && x < box.width - 40 && y < box.height - 20) return;
      moved.current = true;
      setView({ ...view, x: box.width / 2 - p.x * view.k, y: box.height / 2 - p.y * view.k });
    },
  }));

  // a press that moves pans; one that does not is a click
  const drag = useRef<{ x: number; y: number; view: View; panned: boolean } | null>(null);
  const clicked = () => !drag.current?.panned;
  const menu = (open: (at: Point) => void) => (e: MouseEvent) => {
    e.preventDefault();
    open({ x: e.clientX, y: e.clientY });
  };
  const edgeProps = (e: RelationsEdge) => ({
    onContextMenu: menu((at) => onEdgeMenu(e, at)),
    onDoubleClick: () => onEdgeOpen(e),
    onClick: (event: MouseEvent) => event.stopPropagation(),
  });

  return (
    <svg
      ref={svg}
      role="img"
      aria-label="Relations diagram"
      className="h-full w-full cursor-grab touch-none select-none active:cursor-grabbing"
      style={{ background: BACKGROUND }}
      onPointerDown={(e) => {
        if (e.button === 0) drag.current = { x: e.clientX, y: e.clientY, view, panned: false };
      }}
      onPointerMove={(e) => {
        const from = drag.current;
        if (!from || !(e.buttons & 1)) return;
        const [dx, dy] = [e.clientX - from.x, e.clientY - from.y];
        if (!from.panned && Math.hypot(dx, dy) < 4) return;
        if (!from.panned) e.currentTarget.setPointerCapture?.(e.pointerId);
        from.panned = true;
        moved.current = true;
        setView({ ...from.view, x: from.view.x + dx, y: from.view.y + dy });
      }}
      onClick={() => clicked() && onSelect(null)}
      onContextMenu={(e) => e.preventDefault()}
    >
      <g transform={`translate(${view.x} ${view.y}) scale(${view.k})`}>
        {edges.map((e) => {
          const [p, q] = [positions[e.a], positions[e.b]];
          const mine = touches(e, current);
          const ends = { x1: p.x, y1: p.y, x2: q.x, y2: q.y };
          return (
            <g key={`${e.a}|${e.b}`} opacity={current !== null && !mine ? 0.22 : 1} data-edge={`${e.a}|${e.b}`} {...edgeProps(e)}>
              <title>{e.lines.join("\n")}</title>
              <line {...ends} stroke="transparent" strokeWidth={12} />
              <line
                {...ends}
                stroke={colorOf(e)}
                strokeWidth={e.changed || e.same_character ? 2.2 : mine ? 2 : 1.4}
                strokeDasharray={e.same_character ? "9 5" : undefined}
              />
            </g>
          );
        })}
        {nodes.map((n) => {
          const p = positions[n.id];
          const { w, h } = nameSize(n.label);
          const tint = TINTS[n.gender] ?? "#6b7280";
          const outlined = n.id === flash || n.id === focus;
          return (
            <g
              key={n.id}
              data-node={n.id}
              className="cursor-pointer"
              opacity={current !== null && !related.has(n.id) ? 0.4 : 1}
              onClick={(e) => {
                e.stopPropagation();
                if (clicked()) onSelect(n.id === selected ? null : n.id);
              }}
              onContextMenu={menu((at) => onNodeMenu(n.id, at))}
            >
              <title>{nodeTip(n)}</title>
              <rect
                x={p.x - w / 2}
                y={p.y - h / 2}
                width={w}
                height={h}
                rx={8}
                fill={overBackground(tint, n.listed ? 0.6 : 0.28)}
                stroke={outlined ? CHANGED : n.id === current ? "#ffffff" : tint}
                strokeWidth={outlined ? 4.5 : n.id === current ? 3 : 1.4}
                strokeDasharray={outlined || n.id === current ? undefined : n.gender_only ? "2 3" : n.listed ? undefined : "6 4"}
              />
              <text x={p.x} y={p.y} dy="0.35em" textAnchor="middle" fill="#ffffff" style={{ font: NAME_FONT }}>
                {n.label}
              </text>
            </g>
          );
        })}
        {labels.map(({ edge, size, at }) => (
          <g key={`${edge.a}|${edge.b}`} {...edgeProps(edge)}>
            <title>{edge.lines.join("\n")}</title>
            <rect
              x={at.x - size.w / 2}
              y={at.y - size.h / 2}
              width={size.w}
              height={size.h}
              rx={(LINE_HEIGHT + 6) / 2}
              fill={BACKGROUND}
              stroke={colorOf(edge)}
              strokeOpacity={0.6}
            />
            {edge.wrapped.map((line, i) => (
              <text
                key={i}
                x={at.x}
                y={at.y + (i - (edge.wrapped.length - 1) / 2) * LINE_HEIGHT}
                dy="0.35em"
                textAnchor="middle"
                fill={edge.changed || edge.same_character ? colorOf(edge) : SELECTED_EDGE}
                style={{ font: LABEL_FONT }}
              >
                {line}
              </text>
            ))}
          </g>
        ))}
      </g>
    </svg>
  );
}
