import { useEffect, useImperativeHandle, useLayoutEffect, useRef, useState, type MouseEvent, type Ref } from "react";
import type { Api, RelationsEdge, RelationsGraph, RelationsNode } from "../../lib/api";
import { HalgakosLoading } from "../progress/UpdateEpubTab";
import {
  bounds, boxAt, edgeKey, LABEL_FONT, labelHeight, labelOf, MAX_LABELLED_EDGES, NAME_BORDER, NAME_FONT, nameSize, placeLabels, type Arrangement, type Point,
} from "./relationsLayout";
import { useArrangement } from "./useArrangement";

// PySide6's picture (relations_diagram_dialog.py): dark in either theme, the tints are mixed with its background
const BACKGROUND = "#1b1d21";
/** By gender: the tint, and the border (the tint 130 % as light). */
const TINTS: Record<string, [string, string]> = { female: ["#ec4899", "#ff82c0"], male: ["#5a9fd4", "#81c8ff"] };
const NEUTRAL: [string, string] = ["#6b7280", "#8b94a6"];
const EDGE = "#8b95a5";
const SELECTED_EDGE = "#e5e7eb";
const CHANGED = "#f59e0b";
const SAME_CHARACTER = "#2dd4bf";
/** The words of a changed relation and of two names of one character. */
const CHANGED_TEXT = "#ffb73f";
const SAME_CHARACTER_TEXT = "#40ffe7";
/** Qt's dashed and dotted lines, in line widths; the square ends make each dash one longer. */
const DASHED = [4, 2];
const DOTTED = [1, 2];
const FLASH_MS = 1600;
const ZOOM_STEP = 1.15;

function overBackground(tint: string, strength: number): string {
  const part = (hex: string, i: number) => parseInt(hex.slice(1 + 2 * i, 3 + 2 * i), 16);
  const mixed = [0, 1, 2].map((i) => Math.round(part(BACKGROUND, i) + (part(tint, i) - part(BACKGROUND, i)) * strength));
  return `rgb(${mixed.join(",")})`;
}

const stroke = (color: string, width: number, pattern?: number[]) => ({
  stroke: color, strokeWidth: width, strokeLinecap: "square" as const, strokeDasharray: pattern?.map((v) => v * width).join(" "),
});

function nodeTip(node: RelationsNode): string {
  const state = node.gender_only ? " (gender tracked, no relations)" : node.listed ? "" : " (not in the glossary)";
  return [node.raw_name + state, node.description].filter(Boolean).join("\n");
}
const edgeTip = (edge: RelationsEdge) => [...edge.lines, "Double-click or right-click to edit"].join("\n");

export type RelationsCanvasHandle = { jumpTo: (id: string) => void };
type View = { x: number; y: number; k: number };
const NOT_ARRANGED: Arrangement & { focus: null } = { positions: {}, spots: {}, rooms: {}, capped: false, focus: null };

/** The names and their relations: click a name, right-click either, scroll to zoom, drag to pan. */
export function RelationsCanvas({ api, graph: newest, unlisted, focus: picked, selected, onSelect, onNodeMenu, onEdgeMenu, onEdgeOpen, onError, ref }: {
  api: Api;
  graph: RelationsGraph;
  /** `graph` was asked for with "Show unlisted names". */
  unlisted: boolean;
  focus: string | null;
  selected: string | null;
  onSelect: (id: string | null) => void;
  onNodeMenu: (id: string, at: Point) => void;
  onEdgeMenu: (edge: RelationsEdge, at: Point) => void;
  onEdgeOpen: (edge: RelationsEdge) => void;
  onError: (e: unknown) => void;
  ref?: Ref<RelationsCanvasHandle>;
}) {
  const { shown, arranging, graph } = useArrangement(api, newest, unlisted, picked, onError);
  const { positions, spots, rooms, capped, focus } = shown ?? NOT_ARRANGED;

  const nodes = graph.nodes.filter((n) => positions[n.id]);
  const sizes = Object.fromEntries(nodes.map((n) => [n.id, nameSize(n.label)]));
  const edges = graph.edges.filter((e) => sizes[e.a] && sizes[e.b]);
  const current = selected !== null && sizes[selected] ? selected : null;
  const touches = (e: RelationsEdge, id: string | null) => id !== null && (e.a === id || e.b === id);
  // above the cap the arrangement made room for the labels of the Focus character only
  const labelAll = edges.length <= MAX_LABELLED_EDGES && !capped;
  const labelled = edges.filter(
    (e) => (labelAll || (touches(e, focus) && spots[edgeKey(e)] !== undefined)) && (current === null || touches(e, current)),
  );
  const labels = placeLabels(
    positions,
    sizes,
    labelled.flatMap((edge) => {
      const label = labelOf(edge.text, rooms[edgeKey(edge)]);
      return label ? [{ edge: { ...edge, wrapped: label.lines }, size: label.size }] : [];
    }),
    spots,
  );
  const related = new Set(edges.filter((e) => touches(e, current)).flatMap((e) => [e.a, e.b]).concat(current ?? []));
  const colorOf = (e: RelationsEdge) =>
    e.same_character ? SAME_CHARACTER : e.changed ? CHANGED : touches(e, current) ? SELECTED_EDGE : EDGE;

  // ── the view: fitted until the user zooms or pans, again for another Focus or "Show unlisted names" ──
  const svg = useRef<SVGSVGElement>(null);
  const [view, setView] = useState<View>({ x: 0, y: 0, k: 1 });
  const moved = useRef(false);
  /** Every name of every chapter; as far on each side of the Focus when there is one. */
  const content = () => {
    const all = Object.values(positions);
    const area = bounds(all.map((p) => [p.x - 90, p.y - 26, p.x + 90, p.y + 26]));
    const middle = (focus !== null && positions[focus]) || { x: (area[0] + area[2]) / 2, y: (area[1] + area[3]) / 2 };
    return { area, middle };
  };
  /** Half the width and height round `middle` that hold `area`. */
  const reach = (area: number[], middle: Point) => ({
    w: Math.max(area[2] - middle.x, middle.x - area[0]),
    h: Math.max(area[3] - middle.y, middle.y - area[1]),
  });
  const fit = () => {
    const box = svg.current?.getBoundingClientRect();
    if (!box?.width || !shown || !Object.keys(positions).length) return;
    const { area, middle } = content();
    const { w, h } = reach(area, middle);
    // 24 px round the picture, and the 4 of the view that Qt leaves free
    const k = Math.min(1.4, (box.width - 4) / (2 * w + 48), (box.height - 4) / (2 * h + 48));
    setView({ k, x: box.width / 2 - middle.x * k, y: box.height / 2 - middle.y * k });
  };
  /** The picture and 200 px round it cannot be pushed out of sight. */
  const held = (v: View): View => {
    const box = svg.current?.getBoundingClientRect();
    if (!box?.width || !Object.keys(positions).length) return v;
    const { area, middle } = content();
    const drawn: Parameters<typeof bounds>[0] = [area, ...nodes.map((n) => boxAt(positions[n.id], sizes[n.id])), ...labels.map((l) => boxAt(l.at, l.size))];
    const { w, h } = reach(bounds(drawn), middle);
    const axis = (at: number, centre: number, half: number, size: number) => {
      const [low, high] = [(centre - half - 200) * v.k, (centre + half + 200) * v.k];
      return high - low <= size ? size / 2 - centre * v.k : Math.min(-low, Math.max(size - high, at));
    };
    return { k: v.k, x: axis(v.x, middle.x, w, box.width), y: axis(v.y, middle.y, h, box.height) };
  };
  const latest = useRef({ fit, held });
  latest.current = { fit, held };
  const fitted = useRef<string>(undefined);
  useLayoutEffect(() => {
    if (fitted.current !== shown?.key) moved.current = false;
    fitted.current = shown?.key;
    if (!moved.current) latest.current.fit();
  }, [shown]);
  useEffect(() => {
    const el = svg.current;
    if (!el) return;
    const onWheel = (e: WheelEvent) => {
      e.preventDefault();
      if (!e.deltaY) return;
      const box = el.getBoundingClientRect();
      const [px, py] = [e.clientX - box.left, e.clientY - box.top];
      setView((v) => {
        const closer = e.deltaY < 0;
        if (closer ? v.k > 6 : v.k < 0.01) return v;
        moved.current = true;
        const k = closer ? v.k * ZOOM_STEP : v.k / ZOOM_STEP;
        return latest.current.held({ k, x: px - ((px - v.x) / v.k) * k, y: py - ((py - v.y) / v.k) * k });
      });
    };
    el.addEventListener("wheel", onWheel, { passive: false });
    let size = el.getBoundingClientRect();
    const seen = typeof ResizeObserver === "undefined" ? null : new ResizeObserver(() => {
      const now = el.getBoundingClientRect();
      const [dx, dy] = [(now.width - size.width) / 2, (now.height - size.height) / 2];
      size = now;
      if (moved.current) setView((v) => latest.current.held({ ...v, x: v.x + dx, y: v.y + dy }));
      else latest.current.fit();
    });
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
      if (!box || !sizes[id]) return;
      setFlash(id);
      const [left, top, right, bottom] = boxAt(positions[id], sizes[id]);
      const inSight = left * view.k + view.x >= 0 && right * view.k + view.x <= box.width
        && top * view.k + view.y >= 0 && bottom * view.k + view.y <= box.height;
      if (inSight) return;
      moved.current = true;
      const { x, y } = positions[id];
      setView(held({ ...view, x: box.width / 2 - x * view.k, y: box.height / 2 - y * view.k }));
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
  const mineLast = [...edges].sort((p, q) => Number(touches(p, current)) - Number(touches(q, current)));

  return (
    <div className="relative h-full w-full">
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
          if (!from.panned && Math.abs(dx) + Math.abs(dy) <= 4) return;
          if (!from.panned) e.currentTarget.setPointerCapture?.(e.pointerId);
          from.panned = true;
          moved.current = true;
          setView(held({ ...from.view, x: from.view.x + dx, y: from.view.y + dy }));
        }}
        onClick={() => clicked() && onSelect(null)}
        onContextMenu={(e) => e.preventDefault()}
      >
        <g transform={`translate(${view.x} ${view.y}) scale(${view.k})`} textRendering="geometricPrecision">
          {mineLast.map((e) => {
            const [p, q] = [positions[e.a], positions[e.b]];
            const mine = touches(e, current);
            const ends = { x1: p.x, y1: p.y, x2: q.x, y2: q.y };
            const width = e.changed || e.same_character ? 2.2 : mine ? 2 : 1.4;
            return (
              <g key={edgeKey(e)} opacity={current !== null && !mine ? 0.22 : 1} data-edge={edgeKey(e)} {...edgeProps(e)}>
                <title>{edgeTip(e)}</title>
                <line {...ends} stroke="transparent" strokeWidth={12} />
                <line {...ends} {...stroke(colorOf(e), width, e.same_character ? DASHED : undefined)} />
              </g>
            );
          })}
          {labels.map(({ edge, size, at }) => (
            <g key={edgeKey(edge)} {...edgeProps(edge)}>
              <title>{edgeTip(edge)}</title>
              <rect
                x={at.x - size.w / 2}
                y={at.y - size.h / 2}
                width={size.w}
                height={size.h}
                rx={labelHeight(1) / 2}
                fill={BACKGROUND}
                stroke={colorOf(edge)}
                strokeOpacity={150 / 255}
              />
              {edge.wrapped.map((line, i) => (
                <text
                  key={i}
                  x={at.x - size.w / 2 + 6}
                  y={at.y - size.h / 2 + 3 + LABEL_FONT.line.ascent + i * LABEL_FONT.line.drawn}
                  fill={edge.same_character ? SAME_CHARACTER_TEXT : edge.changed ? CHANGED_TEXT : SELECTED_EDGE}
                  style={{ font: LABEL_FONT.css }}
                >
                  {line}
                </text>
              ))}
            </g>
          ))}
          {nodes.map((n) => {
            const p = positions[n.id];
            const { w, h } = sizes[n.id];
            const [tint, border] = TINTS[n.gender] ?? NEUTRAL;
            const pattern = n.gender_only ? DOTTED : n.listed ? undefined : DASHED;
            const outline = n.id === flash || n.id === focus
              ? stroke(CHANGED, 4.5, pattern)
              : n.id === current ? stroke("#ffffff", 3, pattern) : stroke(border, NAME_BORDER, pattern);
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
                  {...outline}
                />
                <text x={p.x - w / 2 + 9} y={p.y - h / 2 + 5 + NAME_FONT.line.ascent} fill="#ffffff" style={{ font: NAME_FONT.css }}>
                  {n.label}
                </text>
              </g>
            );
          })}
        </g>
      </svg>
      {arranging && (
        <div className="absolute inset-0 flex" style={{ background: "rgba(15, 17, 21, 0.78)" }}>
          <HalgakosLoading text="Arranging the diagram…" />
        </div>
      )}
    </div>
  );
}
