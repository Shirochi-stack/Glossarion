/**
 * Where the names of the Relations & Gender Tracker stand (PySide6 `relations_tracking.layout_graph`): a
 * force layout, or rings round the Focus character; then room is made until no name or label covers another
 * and no line runs through one. PySide6 packs the finished picture tighter (its placement solver is not
 * ported): the rules are the same, the picture is wider.
 */
export type Point = { x: number; y: number };
export type Size = { w: number; h: number };
export type LayoutEdge = { a: string; b: string; label: Size | null };
export type Layout = {
  positions: Record<string, Point>;
  /** Too many lines to make room for every label: only the Focus character's are drawn. */
  capped: boolean;
};
type Box = [number, number, number, number];

export const MAX_LABELLED_EDGES = 120;
/** Where along its line a label may sit: the middle first. */
const LABEL_SPOTS = [0.5, 0.42, 0.58, 0.34, 0.66, 0.26, 0.74, 0.2, 0.8];
const LINE_CLEARANCE = 8;
const GAP = 4;
const RING_STAGGER = 0.3;
const WEDGE_MAX = 1.5 * Math.PI;

/** The same numbers every time: a book's picture must not change from one opening to the next. */
function random(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = state;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const sum = (values: number[]) => values.reduce((a, b) => a + b, 0);
const distance = (p: Point, q: Point) => Math.hypot(p.x - q.x, p.y - q.y);

function toSegment(p: Point, a: Point, b: Point): { d: number; x: number; y: number } {
  const dx = b.x - a.x;
  const dy = b.y - a.y;
  const length2 = dx * dx + dy * dy;
  const t = length2 < 1e-12 ? 0 : Math.min(1, Math.max(0, ((p.x - a.x) * dx + (p.y - a.y) * dy) / length2));
  const x = a.x + t * dx;
  const y = a.y + t * dy;
  return { d: Math.hypot(p.x - x, p.y - y), x, y };
}

function cross(p1: Point, p2: Point, p3: Point, p4: Point): boolean {
  const side = (a: Point, b: Point, c: Point) => (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x) > 0;
  return side(p3, p4, p1) !== side(p3, p4, p2) && side(p1, p2, p3) !== side(p1, p2, p4);
}

function boxAt(p: Point, size: Size, margin = 0): Box {
  return [p.x - size.w / 2 - margin, p.y - size.h / 2 - margin, p.x + size.w / 2 + margin, p.y + size.h / 2 + margin];
}

function shared(a: Box, b: Box): number {
  const w = Math.min(a[2], b[2]) - Math.max(a[0], b[0]);
  const h = Math.min(a[3], b[3]) - Math.max(a[1], b[1]);
  return w > 0 && h > 0 ? w * h : 0;
}

/** True when the line runs through the box. */
function through(box: Box, a: Point, b: Point): boolean {
  let low = 0;
  let high = 1;
  for (const [start, step, min, max] of [[a.x, b.x - a.x, box[0], box[2]], [a.y, b.y - a.y, box[1], box[3]]]) {
    if (Math.abs(step) < 1e-9) {
      if (start <= min || start >= max) return false;
      continue;
    }
    const t1 = (min - start) / step;
    const t2 = (max - start) / step;
    low = Math.max(low, Math.min(t1, t2));
    high = Math.min(high, Math.max(t1, t2));
  }
  return low < high;
}

/** The centre of a label ON its line: the first spot clear of `placed`, else the one with the least overlap. */
export function labelSpot(a: Point, b: Point, size: Size, placed: Box[], lines: [Point, Point][] = []): Point {
  let best: Point & { cost: number } = { x: 0, y: 0, cost: Infinity };
  for (const t of LABEL_SPOTS) {
    const p = { x: a.x + (b.x - a.x) * t, y: a.y + (b.y - a.y) * t };
    const box = boxAt(p, size);
    let cost = sum(placed.map((other) => shared(box, other)));
    if (cost === 0) cost = lines.filter(([c, d]) => through(box, c, d)).length;
    if (cost < best.cost) best = { ...p, cost };
    if (cost === 0) break;
  }
  return { x: best.x, y: best.y };
}

/** The labels' boxes, the shortest lines first (they have the least room). */
export function placeLabels<E extends { a: string; b: string }>(
  positions: Record<string, Point>,
  names: Record<string, Size>,
  edges: { edge: E; size: Size }[],
  lines: [Point, Point][] = [],
): { edge: E; size: Size; at: Point }[] {
  const placed = Object.keys(names).filter((id) => positions[id]).map((id) => boxAt(positions[id], names[id], 3));
  return edges
    .map((item) => ({ ...item, length: distance(positions[item.edge.a], positions[item.edge.b]) }))
    .sort((p, q) => p.length - q.length)
    .map(({ edge, size }) => {
      const a = positions[edge.a];
      const b = positions[edge.b];
      const at = labelSpot(a, b, size, placed, lines.filter(([c, d]) => c !== a && c !== b && d !== a && d !== b));
      placed.push(boxAt(at, size));
      return { edge, size, at };
    });
}

// ─── The arrangement ────────────────────────────────────────────────────────

function force(ids: string[], links: [number, number][], width: number, height: number, rng: () => number, rounds: number): Point[] {
  const n = ids.length;
  const group = ids.map((_, i) => i);
  const rootOf = (i: number): number => (group[i] === i ? i : (group[i] = rootOf(group[i])));
  const degree = ids.map(() => 0);
  for (const [i, j] of links) {
    group[rootOf(i)] = rootOf(j);
    degree[i] += 1;
    degree[j] += 1;
  }
  const groups = ids.map((_, i) => rootOf(i));
  const k = Math.sqrt((width * height) / n);
  const apart2 = (1.3 * k) ** 2;
  const centre = { x: width / 2, y: height / 2 };
  const order = ids.map((_, i) => i);
  for (let i = n - 1; i > 0; i -= 1) {
    const j = Math.floor(rng() * (i + 1));
    [order[i], order[j]] = [order[j], order[i]];
  }
  const at: Point[] = Array.from({ length: n });
  order.forEach((i, slot) => {
    const theta = (2 * Math.PI * slot) / n;
    const reach = Math.min(width, height) * 0.4 * (0.85 + 0.3 * rng());
    at[i] = { x: centre.x + reach * Math.cos(theta), y: centre.y + reach * Math.sin(theta) };
  });
  let temperature = Math.min(width, height) / 8;
  const cooling = temperature / (rounds + 1);
  for (let round = 0; round < rounds; round += 1) {
    const move = at.map(() => ({ x: 0, y: 0 }));
    for (let i = 0; i < n; i += 1) {
      for (let j = i + 1; j < n; j += 1) {
        let dx = at[i].x - at[j].x;
        let dy = at[i].y - at[j].y;
        let d2 = dx * dx + dy * dy;
        // groups with no line between them only push each other away at close range
        if (d2 > apart2 && groups[i] !== groups[j]) continue;
        if (d2 < 1e-6) {
          dx = rng() - 0.5;
          dy = rng() - 0.5;
          d2 = dx * dx + dy * dy + 1e-6;
        }
        const f = (k * k) / d2;
        move[i].x += dx * f;
        move[i].y += dy * f;
        move[j].x -= dx * f;
        move[j].y -= dy * f;
      }
    }
    for (const [i, j] of links) {
      const dx = at[i].x - at[j].x;
      const dy = at[i].y - at[j].y;
      // weaker between two well-connected names: their lines stay long enough to carry labels
      const f = (Math.hypot(dx, dy) || 1e-3) / (k * Math.sqrt(Math.min(degree[i], degree[j])));
      move[i].x -= dx * f;
      move[i].y -= dy * f;
      move[j].x += dx * f;
      move[j].y += dy * f;
    }
    for (let i = 0; i < n; i += 1) {
      const dx = move[i].x + centre.x - at[i].x;
      const dy = move[i].y + centre.y - at[i].y;
      const length = Math.hypot(dx, dy);
      if (length > 1e-9) {
        const limited = Math.min(length, temperature);
        at[i].x += (dx / length) * limited;
        at[i].y += (dy / length) * limited;
      }
    }
    temperature = Math.max(temperature - cooling, 1);
  }
  return at;
}

/** How hard a picture is to read: crossing lines, lines through a name, names too close. */
function untidiness(at: Point[], links: [number, number][]): number {
  const unit = links.length ? sum(links.map(([a, b]) => distance(at[a], at[b]))) / links.length : 1;
  let score = 0;
  links.forEach(([a, b], n) => {
    for (const [c, d] of links.slice(n + 1)) {
      if (a !== c && a !== d && b !== c && b !== d && cross(at[a], at[b], at[c], at[d])) score += 1;
    }
    at.forEach((p, i) => {
      if (i !== a && i !== b && toSegment(p, at[a], at[b]).d < 0.22 * unit) score += 2;
    });
  });
  at.forEach((p, i) => {
    for (const q of at.slice(i + 1)) if (distance(p, q) < 0.45 * unit) score += 1.5;
  });
  return score;
}

/** Moves one name at a time to a nearby spot where the picture is tidier. */
function untangle(at: Point[], links: [number, number][]): void {
  if (at.length < 4 || links.length < 2 || links.length > 60) return;
  const unit = sum(links.map(([a, b]) => distance(at[a], at[b]))) / links.length;
  if (unit <= 1e-9) return;
  const own = at.map((_, i) => links.filter(([a, b]) => a === i || b === i));
  const cost = (node: number, point: Point): number => {
    let total = 0;
    for (const [a, b] of own[node]) {
      const other = a === node ? b : a;
      if (distance(point, at[other]) < 0.6 * unit) total += 3; // too short to carry its label
      for (const [c, d] of links) {
        if (c !== node && d !== node && c !== other && d !== other && cross(point, at[other], at[c], at[d])) total += 1;
      }
      at.forEach((p, i) => {
        if (i !== node && i !== other && toSegment(p, point, at[other]).d < 0.22 * unit) total += 2;
      });
    }
    for (const [a, b] of links) if (a !== node && b !== node && toSegment(point, at[a], at[b]).d < 0.22 * unit) total += 2;
    at.forEach((p, i) => {
      if (i !== node && Math.hypot((point.x - p.x) / 1.6, point.y - p.y) < 0.45 * unit) total += 3;
    });
    return total;
  };
  const ring = Array.from({ length: 12 }, (_, i) => ({ x: Math.cos((Math.PI * i) / 6), y: Math.sin((Math.PI * i) / 6) }));
  const area = bounds(at.map((p) => boxAt(p, { w: 0, h: 0 })));
  const order = at.map((_, i) => i).filter((i) => own[i].length).sort((a, b) => own[b].length - own[a].length);
  for (let round = 0; round < 3; round += 1) {
    let improved = false;
    for (const node of order) {
      let best = cost(node, at[node]);
      if (best <= 0) continue;
      const ends = own[node].map(([a, b]) => at[a === node ? b : a]);
      const centre = { x: sum(ends.map((p) => p.x)) / ends.length, y: sum(ends.map((p) => p.y)) / ends.length };
      const spots = [centre];
      for (const reach of [0.35, 0.7, 1.1]) {
        spots.push(...ring.map((u) => ({ x: centre.x + u.x * reach * unit, y: centre.y + u.y * reach * unit })));
      }
      spots.push(...ring.map((u) => ({ x: at[node].x + u.x * 0.5 * unit, y: at[node].y + u.y * 0.5 * unit })));
      for (const spot of spots) {
        if (spot.x < area[0] || spot.x > area[2] || spot.y < area[1] || spot.y > area[3]) continue;
        const found = cost(node, spot);
        if (found < best) {
          best = found;
          at[node] = spot;
          improved = true;
        }
      }
    }
    if (!improved) break;
  }
}

/** The names round the first ring so that related ones sit side by side. */
function ringOrder(members: string[], near: Map<string, string[]>): string[] {
  if (members.length > 200) return members;
  const left = [...members];
  const order: string[] = [];
  const count = (id: string, among: string[]) => (near.get(id) ?? []).filter((other) => among.includes(other)).length;
  while (left.length) {
    const last = order[order.length - 1];
    const recent = last !== undefined && count(last, left) > 0 ? order.slice(-3) : [];
    const score = (id: string) =>
      count(id, recent) + (recent.length && (near.get(id) ?? []).includes(last) ? 1 : 0) + count(id, left) / 1000;
    const pick = left.reduce((best, id) => (score(id) > score(best) ? id : best));
    order.push(pick);
    left.splice(left.indexOf(pick), 1);
  }
  return order;
}

/** The Focus in the centre, the others on rings by their distance from it, each in the wedge of its own. */
function rings(
  ids: string[],
  near: Map<string, string[]>,
  focus: string,
  width: number,
  height: number,
  spacing: number,
  spoke: (id: string) => Size,
): Point[] {
  const depth = new Map([[focus, 0]]);
  const children = new Map<string, string[]>();
  const order = [focus];
  for (const id of order) {
    for (const other of near.get(id) ?? []) {
      if (depth.has(other)) continue;
      depth.set(other, depth.get(id)! + 1);
      children.set(id, [...(children.get(id) ?? []), other]);
      order.push(other);
    }
  }
  const below = new Map<string, number>();
  for (const id of [...order].reverse()) below.set(id, 1 + sum((children.get(id) ?? []).map((c) => below.get(c)!)));
  const unrelated = ids.filter((id) => !depth.has(id));
  const related = Math.max(...depth.values());
  const last = related + (unrelated.length ? 1 : 0);
  const step = last ? (Math.min(width, height) / 2 / last) * 0.88 : 0;
  const at = new Map([[focus, { x: width / 2, y: height / 2 }]]);
  const wedge = new Map<string, [number, number]>();
  let previous = 0;
  let members: string[] = [focus];
  for (let ring = 1; ring <= last; ring += 1) {
    let thetas: number[];
    const outside = ring > related;
    if (outside) {
      members = unrelated;
      thetas = members.map((_, i) => (Math.PI / members.length) * (ring % 2) + (2 * Math.PI * i) / members.length);
    } else if (ring === 1) {
      members = ringOrder([...(children.get(focus) ?? [])].sort(), near);
      let gaps: number[];
      [thetas, gaps] = spreadSpokes(members.map(spoke), members.map((id) => below.get(id)!));
      members.forEach((id, i) => {
        const before = gaps[(i + gaps.length - 1) % gaps.length] / 2;
        const after = gaps[i] / 2;
        // not round the far side of the focus: the lines would run through it there
        const share = Math.min(1, WEDGE_MAX / (before + after));
        wedge.set(id, [thetas[i] - before * share, thetas[i] + after * share]);
      });
    } else {
      const parents = [...members].sort((a, b) => wedge.get(a)![0] - wedge.get(b)![0]);
      members = [];
      for (const parent of parents) {
        const kids = [...(children.get(parent) ?? [])].sort();
        const total = sum(kids.map((id) => below.get(id)!));
        let [start, end] = wedge.get(parent)!;
        const whole = end - start;
        for (const id of kids) {
          end = start + (whole * below.get(id)!) / total;
          wedge.set(id, [start, end]);
          members.push(id);
          start = end;
        }
      }
      thetas = members.map((id) => (wedge.get(id)![0] + wedge.get(id)![1]) / 2);
    }
    let even = (members.length * spacing) / (2 * Math.PI);
    if (ring > 1 && !outside) {
      const crowded = Math.max(...members.map((id) => spacing / Math.max(wedge.get(id)![1] - wedge.get(id)![0], 1e-9)));
      even = Math.max(even, Math.min(crowded, 4 * even));
    }
    const reach = Math.max(step * ring, previous + step, even);
    const linked = ring === 1 && members.some((id) => (near.get(id) ?? []).some((other) => members.includes(other)));
    const stagger = linked ? RING_STAGGER : 0;
    previous = reach * (1 + 2 * stagger);
    members.forEach((id, i) => {
      const r = reach * (1 + stagger * (i % 3));
      at.set(id, { x: width / 2 + r * Math.cos(thetas[i]), y: height / 2 + r * Math.sin(thetas[i]) });
    });
  }
  return ids.map((id) => at.get(id)!);
}

/** Directions round a name for its lines, as far apart as their labels and what hangs below them need. */
function spreadSpokes(sizes: Size[], shares: number[]): [number[], number[]] {
  const count = sizes.length;
  if (count < 2) return [sizes.map(() => 0), sizes.map(() => 2 * Math.PI)];
  let gaps = sizes.map(() => (2 * Math.PI) / count);
  let thetas = sizes.map((_, i) => (2 * Math.PI * i) / count);
  for (let round = 0; round < 6; round += 1) {
    const reach = thetas.map(
      (t, i) => (Math.abs(Math.sin(t)) * sizes[i].w) / 2 + (Math.abs(Math.cos(t)) * sizes[i].h) / 2 + LINE_CLEARANCE,
    );
    const unit = sum(reach) / count;
    const need = reach.map((r, i) => {
      const next = (i + 1) % count;
      return Math.max(r, reach[next], (unit * (shares[i] + shares[next])) / 2);
    });
    const total = sum(need);
    gaps = need.map((value) => (2 * Math.PI * value) / total);
    let theta = 0;
    thetas = gaps.map((gap) => (theta += gap) - gap);
  }
  return [thetas, gaps];
}

// ─── Room for the boxes ─────────────────────────────────────────────────────

/** Grows the picture, and moves names off the lines that run through them, until everything has its room. */
function makeRoom(at: Point[], sizes: Size[], links: { ends: [number, number]; label: Size | null; clear: boolean }[], fixed: number): void {
  const clear = links.filter((link) => link.clear);
  for (let round = 0; round < 90; round += 1) {
    let problems = 0;
    const push = at.map(() => ({ x: 0, y: 0 }));
    const apart = (i: number, x: number, y: number) => {
      problems += 1;
      if (i === fixed) return;
      push[i].x += x;
      push[i].y += y;
    };
    for (let i = 0; i < at.length; i += 1) {
      for (let j = i + 1; j < at.length; j += 1) {
        const w = (sizes[i].w + sizes[j].w) / 2 + GAP - Math.abs(at[i].x - at[j].x);
        const h = (sizes[i].h + sizes[j].h) / 2 + GAP - Math.abs(at[i].y - at[j].y);
        if (w <= 0 || h <= 0) continue;
        const [x, y] = w < h ? [(w / 2) * (at[i].x < at[j].x ? -1 : 1), 0] : [0, (h / 2) * (at[i].y < at[j].y ? -1 : 1)];
        apart(i, x, y);
        apart(j, -x, -y);
      }
    }
    for (const { ends: [a, b] } of clear) {
      const dx = at[b].x - at[a].x;
      const dy = at[b].y - at[a].y;
      const length = Math.hypot(dx, dy) || 1;
      for (let i = 0; i < at.length; i += 1) {
        if (i === a || i === b || !through(boxAt(at[i], sizes[i], LINE_CLEARANCE), at[a], at[b])) continue;
        const near = toSegment(at[i], at[a], at[b]);
        const need = (Math.abs(dy / length) * sizes[i].w) / 2 + (Math.abs(dx / length) * sizes[i].h) / 2 + LINE_CLEARANCE;
        const side = (at[i].x - near.x) * -dy + (at[i].y - near.y) * dx < 0 ? -1 : 1;
        const far = (Math.max(need - near.d, 0) + 1) * side;
        apart(i, (-dy / length) * far, (dx / length) * far);
      }
    }
    // two labels, or a label and a name: only a bigger picture parts them
    let labels = 0;
    const named = Object.fromEntries(at.map((_, i) => [i, sizes[i]]));
    const points = Object.fromEntries(at.map((p, i) => [i, p]));
    const boxes = at.map((p, i) => boxAt(p, sizes[i]));
    const lines = links.map(({ ends: [a, b] }) => [at[a], at[b]] as [Point, Point]);
    const placed = placeLabels(
      points,
      named,
      links.flatMap(({ ends, label }) => (label ? [{ edge: { a: String(ends[0]), b: String(ends[1]) }, size: label }] : [])),
      lines,
    );
    for (const { edge, size, at: spot } of placed) {
      const box = boxAt(spot, size);
      const [a, b] = [points[edge.a], points[edge.b]];
      if (boxes.some((other) => shared(box, other) > 0)) labels += 1;
      else if (lines.some(([c, d]) => c !== a && c !== b && d !== a && d !== b && through(box, c, d))) labels += 1;
      boxes.push(box);
    }
    if (!problems && !labels) return;
    at.forEach((p, i) => {
      p.x += push[i].x;
      p.y += push[i].y;
    });
    if (labels || round % 3 === 2) {
      const middle = fixed >= 0 ? { ...at[fixed] } : { x: sum(at.map((p) => p.x)) / at.length, y: sum(at.map((p) => p.y)) / at.length };
      for (const p of at) {
        p.x = middle.x + (p.x - middle.x) * 1.08;
        p.y = middle.y + (p.y - middle.y) * 1.08;
      }
    }
    // no room to be had this way (many lines through one spot): a picture ten times the size helps nobody
    if (labels && !problems && round > 45) return;
  }
}

/** The names without a line in rows under the picture. */
function inRows(positions: Record<string, Point>, loose: string[], names: Record<string, Size>): void {
  const gap = GAP + 2 * LINE_CLEARANCE;
  const area = bounds(Object.keys(positions).map((id) => boxAt(positions[id], names[id])));
  const right = Math.max(area[2], area[0] + Math.max(...loose.map((id) => names[id].w)));
  const rowHeight = Math.max(...loose.map((id) => names[id].h)) + gap;
  let x = area[0];
  let y = area[3] + gap + rowHeight / 2;
  for (const id of loose) {
    if (x > area[0] && x + names[id].w > right) {
      x = area[0];
      y += rowHeight;
    }
    positions[id] = { x: x + names[id].w / 2, y };
    x += names[id].w + gap;
  }
}

export function bounds(boxes: Box[]): Box {
  return [
    Math.min(...boxes.map((b) => b[0])),
    Math.min(...boxes.map((b) => b[1])),
    Math.max(...boxes.map((b) => b[2])),
    Math.max(...boxes.map((b) => b[3])),
  ];
}

export function layoutRelations(names: Record<string, Size>, edges: LayoutEdge[], focus: string | null): Layout {
  const all = Object.keys(names);
  const lines = edges.filter((e) => e.a !== e.b && names[e.a] && names[e.b]);
  const capped = lines.length > MAX_LABELLED_EDGES;
  const centre = focus !== null && names[focus] ? focus : null;
  const linked = new Set(lines.flatMap((e) => [e.a, e.b]));
  // with a focus every name stays in the picture round it, else those without a line go under it
  const ids = linked.size ? all.filter((id) => linked.has(id) || id === centre) : all;
  const width = Math.max(900, 230 * Math.sqrt(all.length) * 1.6);
  const height = width * 0.68;
  const positions: Record<string, Point> = {};
  if (!ids.length) return { positions, capped };
  const index = new Map(ids.map((id, i) => [id, i]));
  const links = lines.map((e) => [index.get(e.a)!, index.get(e.b)!] as [number, number]);
  const isMine = (e: LayoutEdge) => centre !== null && (e.a === centre || e.b === centre);

  let at: Point[];
  if (ids.length === 1) {
    at = [{ x: width / 2, y: height / 2 }];
  } else if (centre !== null) {
    const near = new Map<string, string[]>(ids.map((id) => [id, []]));
    const spokes = new Map<string, Size>();
    for (const e of lines) {
      near.get(e.a)!.push(e.b);
      near.get(e.b)!.push(e.a);
      if (isMine(e) && e.label) spokes.set(e.a === centre ? e.b : e.a, e.label);
    }
    const labels = lines.filter((e) => e.label && (!capped || isMine(e))).map((e) => e.label!);
    const spacing = Math.max(
      (0.8 * sum(ids.map((id) => names[id].w))) / ids.length,
      labels.length ? (0.6 * sum(labels.map((l) => l.w + l.h))) / labels.length : 0,
    );
    at = rings(ids, near, centre, width, height, spacing, (id) => spokes.get(id) ?? { w: 0, h: 0 });
  } else {
    // up to 40 names: the tidiest of several tries; a big book gets one, with fewer rounds
    const small = ids.length <= 40;
    const pairs = Math.max(1, (ids.length * (ids.length - 1)) / 2);
    const tries = small ? Math.max(1, Math.min(8, Math.floor(300_000 / (200 * pairs)))) : 1;
    const rounds = small ? 200 : ids.length <= 100 ? 60 : ids.length <= 400 ? 40 : 25;
    const found = Array.from({ length: tries }, (_, i) => force(ids, links, width, height, random(i + 1), rounds));
    if (small) {
      const scored = found.map((points) => ({ points, score: untidiness(points, links) })).sort((a, b) => a.score - b.score);
      for (const item of scored.slice(0, 2)) {
        if (item.score === 0) break;
        const before = item.points.map((p) => ({ ...p }));
        untangle(item.points, links);
        const score = untidiness(item.points, links);
        if (score < item.score) item.score = score;
        else item.points = before;
      }
      at = scored.sort((a, b) => a.score - b.score)[0].points;
    } else {
      at = found[0];
    }
  }
  makeRoom(
    at,
    ids.map((id) => names[id]),
    lines.map((e, i) => ({
      ends: links[i],
      label: !capped || isMine(e) ? e.label : null,
      clear: lines.length <= 160 || isMine(e),
    })),
    centre === null ? -1 : index.get(centre)!,
  );
  ids.forEach((id, i) => (positions[id] = at[i]));
  const loose = all.filter((id) => !positions[id]);
  if (loose.length) inRows(positions, loose, names);
  return { positions, capped };
}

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
