import { describe, expect, it } from "vitest";
import { READER_THEMES, ptToPx, readerPrefs } from "./readerPrefs";

describe("readerPrefs", () => {
  it("uses the Settings screen defaults", () => {
    expect(readerPrefs({})).toEqual({ fontSizePt: 12, lineSpacing: 1.6, themeIndex: 0, layout: "single_page", nativeToc: false });
    expect(READER_THEMES[0].name).toBe("Dark");
  });

  it("prefers Settings over the engine copy and clamps like the reader", () => {
    const engine = { font_size_pt: 20, line_spacing: 2, theme: { index: 3 }, layout: "scroll", native_toc: true };
    expect(readerPrefs({}, engine)).toEqual({ fontSizePt: 20, lineSpacing: 2, themeIndex: 3, layout: "scroll", nativeToc: true });
    const p = readerPrefs(
      { epub_reader_font_size: 50, epub_reader_line_spacing: 0.5, epub_reader_theme: 9, epub_reader_layout: "weird", epub_reader_native_toc: false },
      engine,
    );
    expect(p).toEqual({ fontSizePt: 32, lineSpacing: 1, themeIndex: 0, layout: "single_page", nativeToc: false });
  });

  it("converts points to pixels", () => {
    expect(ptToPx(12)).toBe(16);
  });
});
