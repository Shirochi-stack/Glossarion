import { describe, expect, it } from "vitest";
import { arrangementOf, labelOf, NAME_FONT, placeLabels, wrapLabel } from "./relationsLayout";

// without a canvas every letter is 7 wide and "가" 13
describe("the relations diagram's sizes and labels", () => {
  it("breaks a long label between words", () => {
    expect(wrapLabel("one two three", (s) => s.length, 7)).toEqual(["one two", "three"]);
    expect(wrapLabel("incomprehensible", (s) => s.length, 7)).toEqual(["incomprehensible"]);
  });

  it("measures a name letter by letter, the wide ones as wide as 가", () => {
    expect(NAME_FONT.width("Mir 루나ミ林")).toBe(4 * 7 + 4 * 13);
    expect(NAME_FONT.width("é")).toBe(7);
  });

  it("asks with every name's box and label, and reads the answer by name and line", () => {
    const { request, read } = arrangementOf({
      nodes: [{ id: "mir", label: "Mir" }, { id: "tal", label: "Tal" }, { id: "ora", label: "Ora" }],
      edges: [{ a: "mir", b: "tal", text: "Friend" }, { a: "ora", b: "tal", text: "" }],
    }, "tal");
    // PySide6: the text, 18 x 10 of padding, and 8 more round the box; a label 12 x 6
    const [name, label] = [17.265625 + 10 + 8, 14.609375 + 6];
    expect(request).toEqual({
      names: [["mir", [47, name]], ["tal", [47, name]], ["ora", [47, name]]],
      lines: [[0, 1, [54, label]], [2, 1, null]],
      focus: 1,
    });
    expect(read({ positions: [[1, 2], [3, 4], [5, 6]], spots: [0.4, null], capped: false })).toEqual({
      positions: { mir: { x: 1, y: 2 }, tal: { x: 3, y: 4 }, ora: { x: 5, y: 6 } },
      spots: { "mir|tal": 0.4 },
      rooms: { "mir|tal": { width: 42, lines: 1 } },
      capped: false,
    });
    expect(arrangementOf({ nodes: [], edges: [] }, "gone").request.focus).toBeNull();
  });

  it("wraps an earlier chapter's label no wider than the room made for it", () => {
    expect(labelOf("sworn elder brother")!.lines).toEqual(["sworn elder brother"]);
    expect(labelOf("sworn elder brother", { width: 80, lines: 2 })!.lines).toEqual(["sworn elder", "brother"]);
    expect(labelOf("sworn elder brother", { width: 40, lines: 2 })!.lines).toEqual(["sworn elder brother"]);
    expect(labelOf("")).toBeNull();
  });

  it("puts a label where the arrangement has room, else where it is free", () => {
    const positions = { a: { x: 0, y: 0 }, b: { x: 1000, y: 0 }, c: { x: 500, y: 0 } };
    const names = { a: { w: 60, h: 28 }, b: { w: 60, h: 28 }, c: { w: 60, h: 28 } };
    const edges = [{ edge: { a: "a", b: "b" }, size: { w: 50, h: 20 } }];
    expect(placeLabels(positions, names, edges, { "a|b": 0.3 })[0].at.x).toBe(300);
    expect(placeLabels(positions, names, edges, { "a|b": 0.5 })[0].at.x).toBe(420);
    expect(placeLabels(positions, names, edges, {})[0].at.x).toBe(420);
  });
});
