import { describe, expect, it } from "vitest";
import { gridTemplate, MIN_COLUMN_PX, resized } from "./columnWidths";

describe("glossary list column widths", () => {
  it("keeps the default shares until a column is dragged", () => {
    expect(gridTemplate([null, null, null])).toBe("1.2fr 1.5fr 140px");
  });

  it("gives a dragged column its pixel width, never below the minimum", () => {
    const w = resized([null, null, null], 0, 200, 75);
    expect(gridTemplate(w)).toBe("275px 1.5fr 140px");
    expect(resized(w, 1, 120, -500)[1]).toBe(MIN_COLUMN_PX);
  });
});
