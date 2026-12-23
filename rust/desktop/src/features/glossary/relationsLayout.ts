import type { RelationsArrangement, RelationsGraph } from "../../lib/api";

/**
 * The sizes of the Relations & Gender Tracker's names and labels, and where its labels sit: as PySide6's
 * `relations_diagram_dialog.py` measures and draws them. The engine arranges the names by these sizes
 * (`/api/relations/layout`, PySide6's `relations_tracking.layout_graph`), so both apps show one picture.
 */
export type Point = { x: number; y: number };
export type Size = { w: number; h: number };
type Box = [number, number, number, number];

/** Above this many lines room is made for the labels of the Focus character only. */
export const MAX_LABELLED_EDGES = 120;
/** Where along its line a label may sit when the arrangement made no room for it: the middle first. */
const LABEL_SPOTS = [0.5, 0.42, 0.58, 0.34, 0.66, 0.26, 0.74, 0.2, 0.8];
/** Padding round the text of a name box and of a label, and the margin labels keep from a name box. */
const NAME_PADDING: Size = { w: 18, h: 10 };
const LABEL_PADDING: Size = { w: 12, h: 6 };
const NAME_MARGIN = 3;
export const NAME_BORDER = 1.4;
/** A label wider than this goes on more lines. */
const LABEL_WRAP_WIDTH = 320;

// ─── Text ───────────────────────────────────────────────────────────────────

/** Characters as wide as "가" (Unicode's East Asian wide and full-width ones). */
const WIDE =
  /[\u1100-\u115f\u2e80-\u303e\u3041-\u33ff\u3400-\u4dbf\u4e00-\ua4cf\ua960-\ua97f\uac00-\ud7a3\uf900-\ufaff\ufe10-\ufe19\ufe30-\ufe6f\uff01-\uff60\uffe0-\uffe6\u{1f300}-\u{1f64f}\u{1f900}-\u{1f9ff}\u{20000}-\u{3fffd}]/u;
const LETTERS = [..."abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"];
/** Qt keeps text widths in 64ths of a pixel. */
const in64ths = (v: number) => Math.floor(v * 64) / 64;

let pen: CanvasRenderingContext2D | null | undefined;
function measured(text: string, font: string): TextMetrics | null {
  if (pen === undefined) pen = document.createElement("canvas").getContext("2d");
  if (!pen) return null;
  pen.font = font;
  return pen.measureText(text);
}

/** A font of the diagram. */
class Font {
  readonly css: string;
  private widths = new Map<string, number>();
  private size: { ascent: number; height: number; drawn: number } | null = null;

  constructor(
    private weight: number,
    private px: number,
  ) {
    this.css = this.at(px);
  }

  private at(px: number): string {
    return `${this.weight} ${px}px "Segoe UI", system-ui, sans-serif`;
  }

  private char(ch: string): number {
    let width = this.widths.get(ch);
    if (width === undefined) {
      if (ch >= " " && ch <= "~") width = in64ths(measured(ch, this.css)?.width ?? 7);
      else if (WIDE.test(ch)) width = in64ths(measured("가", this.css)?.width ?? 13);
      else width = this.width(LETTERS.join("")) / LETTERS.length;
      this.widths.set(ch, width);
    }
    return width;
  }

  /** What the names are arranged by: PySide6 adds up the characters' own widths. */
  width = (text: string): number => [...text].reduce((sum, ch) => sum + this.char(ch), 0);

  /** As the browser draws it (some letters move together). */
  drawnWidth = (text: string): number => measured(text, this.css)?.width ?? this.width(text);

  /** From the top of a line to its base and to its bottom (measured at 2048 px: browsers round these to pixels);
   *  Qt draws a line in whole pixels. */
  get line(): { ascent: number; height: number; drawn: number } {
    if (!this.size) {
      const big = measured("A", this.at(2048));
      const part = (v: number) => in64ths((v * this.px) / 2048);
      const [up, down] = [part(big?.fontBoundingBoxAscent ?? 2210), part(big?.fontBoundingBoxDescent ?? 514)];
      this.size = { ascent: up, height: up + down, drawn: Math.ceil(up + down) };
    }
    return this.size;
  }
}

/** Segoe UI 10 pt bold and 8 pt. */
export const NAME_FONT = new Font(700, 13);
export const LABEL_FONT = new Font(400, 11);

/** `text` broken between words into lines no wider than `limit` (a longer word stays whole). */
export function wrapLabel(text: string, widthOf: (s: string) => number, limit: number): string[] {
  const lines: string[] = [];
  for (const word of text.split(" ")) {
    const joined = lines.length ? `${lines[lines.length - 1]} ${word}` : word;
    if (lines.length && widthOf(joined) <= limit) lines[lines.length - 1] = joined;
    else lines.push(word);
  }
  return lines;
}

/** The room for a label of so many lines (half of one line's is its round corner). */
export const labelHeight = (lines: number) => lines * LABEL_FONT.line.height + LABEL_PADDING.h;

/** A name's box as drawn. */
export const nameSize = (label: string): Size => ({
  w: NAME_FONT.drawnWidth(label) + NAME_PADDING.w,
  h: NAME_FONT.line.drawn + NAME_PADDING.h,
});

/** The widest line and the number of lines the arrangement made room for. */
type Room = { width: number; lines: number };

/** A label's lines and size as drawn, no wider than its room. */
export function labelOf(text: string, room?: Room): { lines: string[]; size: Size } | null {
  if (!text) return null;
  let lines = wrapLabel(text, LABEL_FONT.width, LABEL_WRAP_WIDTH);
  if (room && room.width < LABEL_WRAP_WIDTH) {
    const narrow = wrapLabel(text, LABEL_FONT.width, room.width + 0.001);
    if (narrow.length <= room.lines) lines = narrow;
  }
  const width = Math.max(...lines.map(LABEL_FONT.drawnWidth));
  return { lines, size: { w: width + LABEL_PADDING.w, h: lines.length * LABEL_FONT.line.drawn + LABEL_PADDING.h } };
}

// ─── The arrangement ────────────────────────────────────────────────────────

export type Arrangement = {
  positions: Record<string, Point>;
  /** Where along its line each label has room, by `edgeKey`. */
  spots: Record<string, number>;
  rooms: Record<string, Room>;
  /** Too many lines to make room for every label: only the Focus character's are drawn. */
  capped: boolean;
};

export const edgeKey = (edge: { a: string; b: string }) => `${edge.a}|${edge.b}`;

/** What the engine arranges the names by, and how its answer reads. */
export function arrangementOf({ nodes, edges }: RelationsGraph["arrange"], focus: string | null) {
  const extra = 2 * NAME_MARGIN + 2;
  const height = NAME_FONT.line.height + NAME_PADDING.h + extra;
  const index = new Map(nodes.map((n, i) => [n.id, i]));
  const rooms: Record<string, Room> = {};
  const lines = edges.map((edge): [number, number, [number, number] | null] => {
    const [a, b] = [index.get(edge.a)!, index.get(edge.b)!];
    if (!edge.text) return [a, b, null];
    const wrapped = wrapLabel(edge.text, LABEL_FONT.width, LABEL_WRAP_WIDTH);
    const width = Math.max(...wrapped.map(LABEL_FONT.width));
    rooms[edgeKey(edge)] = { width, lines: wrapped.length };
    return [a, b, [width + LABEL_PADDING.w, labelHeight(wrapped.length)]];
  });
  return {
    request: {
      names: nodes.map((n): [string, [number, number]] => [n.id, [NAME_FONT.width(n.label) + NAME_PADDING.w + extra, height]]),
      lines,
      focus: focus === null ? null : (index.get(focus) ?? null),
    },
    read: ({ positions, spots, capped }: RelationsArrangement): Arrangement => ({
      positions: Object.fromEntries(nodes.map((n, i) => [n.id, { x: positions[i][0], y: positions[i][1] }])),
      spots: Object.fromEntries(edges.flatMap((e, i) => (spots[i] === null ? [] : [[edgeKey(e), spots[i]]]))),
      rooms,
      capped,
    }),
  };
}

// ─── Labels on their lines ──────────────────────────────────────────────────

export function boxAt(p: Point, size: Size, margin = 0): Box {
  return [p.x - size.w / 2 - margin, p.y - size.h / 2 - margin, p.x + size.w / 2 + margin, p.y + size.h / 2 + margin];
}

/** The box round all of them. */
export function bounds(boxes: Box[]): Box {
  return [
    Math.min(...boxes.map((b) => b[0])),
    Math.min(...boxes.map((b) => b[1])),
    Math.max(...boxes.map((b) => b[2])),
    Math.max(...boxes.map((b) => b[3])),
  ];
}

function shared(a: Box, b: Box): number {
  const w = Math.min(a[2], b[2]) - Math.max(a[0], b[0]);
  const h = Math.min(a[3], b[3]) - Math.max(a[1], b[1]);
  return w > 0 && h > 0 ? w * h : 0;
}

/** The centre of a label ON its line: the first spot clear of `placed`, else the one with the least overlap. */
function labelSpot(a: Point, b: Point, size: Size, placed: Box[], spots: number[]): Point {
  let best = { x: 0, y: 0, cost: Infinity };
  for (const t of spots) {
    const p = { x: a.x + (b.x - a.x) * t, y: a.y + (b.y - a.y) * t };
    const box = boxAt(p, size);
    const cost = placed.reduce((sum, other) => sum + shared(box, other), 0);
    if (cost < best.cost) best = { ...p, cost };
    if (cost === 0) break;
  }
  return { x: best.x, y: best.y };
}

/** The labels' places, the shortest lines first (they have the least room); `spots`: where each has its room. */
export function placeLabels<E extends { a: string; b: string }>(
  positions: Record<string, Point>,
  names: Record<string, Size>,
  edges: { edge: E; size: Size }[],
  spots: Record<string, number>,
): { edge: E; size: Size; at: Point }[] {
  const placed = Object.keys(names).map((id) => boxAt(positions[id], names[id], NAME_MARGIN + NAME_BORDER / 2));
  const length = ({ a, b }: E) => Math.hypot(positions[b].x - positions[a].x, positions[b].y - positions[a].y);
  return edges
    .map((item) => ({ ...item, length: length(item.edge) }))
    .sort((p, q) => p.length - q.length)
    .map(({ edge, size }) => {
      const spot = spots[edgeKey(edge)];
      const tried = spot === undefined ? LABEL_SPOTS : [spot, ...LABEL_SPOTS];
      const at = labelSpot(positions[edge.a], positions[edge.b], size, placed, tried);
      placed.push(boxAt(at, size));
      return { edge, size, at };
    });
}
