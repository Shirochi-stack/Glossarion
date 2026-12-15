import { describe, expect, it } from "vitest";
import { REVIEW_FONT_DEFAULTS, reviewFont, reviewMarkdownToHtml } from "./reviewMarkdown";
import { applyVolumeOrder, dropVolume, moveVolume } from "./reviewSelection";

describe("review output rendering (review_dialog.py _md_to_html)", () => {
  it("reads the font settings with PySide6's defaults", () => {
    expect(reviewFont({})).toEqual(REVIEW_FONT_DEFAULTS);
    expect(reviewFont({ review_font_size: "12", review_font_family: "Georgia" })).toMatchObject({ size: 12, family: "Georgia" });
  });

  it("renders headers, lists, tables and inline marks with the spacing settings", () => {
    const html = reviewMarkdownToHtml("## Verdict\n- **good** *pace*\n\n| A | B |\n|---|--:|\n| 1 | 2 |", {
      ...REVIEW_FONT_DEFAULTS,
      headerSpacing: 3,
      listGap: 5,
    });
    expect(html).toContain('<p style="font-size:15pt; font-weight:bold; margin-top:7px; margin-bottom:3px;">Verdict</p>');
    expect(html).toContain('<li style="margin-bottom:5px;"><b>good</b> <i>pace</i></li>');
    expect(html).toContain("text-align:right;");
    expect(html.startsWith('<div style="font-family: Segoe UI, sans-serif; line-height: 100%; color: #e0e0e0;">')).toBe(true);
  });

  it("never passes model markup through", () => {
    const html = reviewMarkdownToHtml('<img src=x onerror="alert(1)">', REVIEW_FONT_DEFAULTS);
    expect(html).not.toContain("<img");
    expect(html).toContain("&lt;img");
  });
});

describe("Volume File Order", () => {
  const books = [
    { id: "a", path: "Vol 10.epub" },
    { id: "b", path: "Vol 2.epub" },
    { id: "c", path: "Vol 1.epub" },
  ];
  it("keeps an applied order and adds new books in numerical order", () => {
    expect(applyVolumeOrder(books, null).map((b) => b.id)).toEqual(["c", "b", "a"]);
    expect(applyVolumeOrder(books, ["a", "c", "gone"]).map((b) => b.id)).toEqual(["a", "c", "b"]);
  });
  it("moves and drops rows", () => {
    expect(moveVolume([1, 2, 3], 2, "top")).toEqual([3, 1, 2]);
    expect(moveVolume([1, 2, 3], 0, "down")).toEqual([2, 1, 3]);
    expect(moveVolume([1, 2, 3], 0, "bottom")).toEqual([2, 3, 1]);
    expect(dropVolume([1, 2, 3], 0, 2)).toEqual([2, 3, 1]);
  });
});
