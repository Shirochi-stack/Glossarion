import { describe, expect, it } from "vitest";
import { layoutRelations, placeLabels, wrapLabel, type LayoutEdge, type Size } from "./relationsLayout";

const NAME: Size = { w: 90, h: 28 };
const LABEL: Size = { w: 110, h: 22 };

function book(count: number, pairs: [number, number][]) {
  const names = Object.fromEntries(Array.from({ length: count }, (_, i) => [`n${i}`, NAME]));
  const edges: LayoutEdge[] = pairs.map(([a, b]) => ({ a: `n${a}`, b: `n${b}`, label: LABEL }));
  return { names, edges };
}

function overlaps(names: Record<string, Size>, edges: LayoutEdge[], focus: string | null) {
  const { positions } = layoutRelations(names, edges, focus);
  const labels = placeLabels(positions, names, edges.map((edge) => ({ edge, size: edge.label! })),
    edges.map((e) => [positions[e.a], positions[e.b]]));
  const boxes = [
    ...Object.keys(names).map((id) => ({ ...positions[id], ...names[id] })),
    ...labels.map((l) => ({ ...l.at, ...l.size })),
  ];
  let found = 0;
  boxes.forEach((p, i) => {
    for (const q of boxes.slice(i + 1)) {
      if (Math.abs(p.x - q.x) < (p.w + q.w) / 2 && Math.abs(p.y - q.y) < (p.h + q.h) / 2) found += 1;
    }
  });
  return found;
}

const FAMILY: [number, number][] = [[0, 1], [0, 2], [0, 3], [0, 4], [1, 2], [2, 3], [3, 5], [5, 6], [6, 7], [4, 8], [8, 9]];

describe("the relations layout", () => {
  it("covers no name or label with another", () => {
    const { names, edges } = book(12, FAMILY);
    expect(overlaps(names, edges, null)).toBe(0);
    expect(overlaps(names, edges, "n0")).toBe(0);
    expect(overlaps(names, edges, "n9")).toBe(0);
  });

  it("is the same picture every time", () => {
    const { names, edges } = book(12, FAMILY);
    expect(layoutRelations(names, edges, null)).toEqual(layoutRelations(names, edges, null));
  });

  it("puts names without a relation in rows under the others", () => {
    const { names, edges } = book(5, [[0, 1], [1, 2]]);
    const { positions } = layoutRelations(names, edges, null);
    const lowest = Math.max(...["n0", "n1", "n2"].map((id) => positions[id].y));
    expect(positions.n3.y).toBeGreaterThan(lowest + NAME.h);
    expect(positions.n4.y).toBe(positions.n3.y);
  });

  it("puts the focus character's own relations nearest to it", () => {
    const { names, edges } = book(10, FAMILY);
    const { positions } = layoutRelations(names, edges, "n0");
    const far = (id: string) => Math.hypot(positions[id].x - positions.n0.x, positions[id].y - positions.n0.y);
    expect(Math.max(...["n1", "n2", "n3", "n4"].map(far))).toBeLessThan(Math.min(...["n5", "n6", "n7", "n9"].map(far)));
  });

  it("labels the focus character only above the label cap", () => {
    const pairs = Array.from({ length: 130 }, (_, i) => [i % 40, 40 + (i % 45)] as [number, number]);
    const { names, edges } = book(90, pairs);
    expect(layoutRelations(names, edges, null).capped).toBe(true);
    expect(layoutRelations({}, [], null)).toEqual({ positions: {}, capped: false });
  });

  it("breaks a long label between words", () => {
    expect(wrapLabel("one two three", (s) => s.length, 7)).toEqual(["one two", "three"]);
    expect(wrapLabel("incomprehensible", (s) => s.length, 7)).toEqual(["incomprehensible"]);
  });
});
