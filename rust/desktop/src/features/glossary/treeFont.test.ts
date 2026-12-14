import { describe, expect, it } from "vitest";
import { glossaryRowHeight, glossaryTreeFontPx, zoomGlossaryTreeFont } from "./treeFont";

describe("glossary_editor_tree_font_size", () => {
  it("keeps the default size when unset", () => {
    expect(glossaryTreeFontPx(null)).toBeNull();
    expect(glossaryTreeFontPx(undefined)).toBeNull();
    expect(glossaryRowHeight(null)).toBe(46);
  });

  it("converts points to pixels within 8-32", () => {
    expect(glossaryTreeFontPx(12)).toBe(16);
    expect(glossaryTreeFontPx("4")).toBe(glossaryTreeFontPx(8));
    expect(glossaryTreeFontPx(99)).toBe(glossaryTreeFontPx(32));
    expect(glossaryRowHeight(glossaryTreeFontPx(24))).toBeGreaterThan(46);
  });

  it("zooms one point from the saved size or 10 pt", () => {
    expect(zoomGlossaryTreeFont(null, 1)).toBe(11);
    expect(zoomGlossaryTreeFont(12, -1)).toBe(11);
    expect(zoomGlossaryTreeFont(32, 1)).toBe(32);
    expect(zoomGlossaryTreeFont(8, -1)).toBe(8);
  });
});
