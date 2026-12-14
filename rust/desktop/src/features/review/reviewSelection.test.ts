import { describe, expect, it } from "vitest";
import {
  activePrompt, baseName, naturalCompare, orderVolumes, promptToStore, showReviewAll, startLabel, tokensLabel,
} from "./reviewSelection";

describe("Review panel helpers (review_dialog.py)", () => {
  it("orders volumes numerically by file name", () => {
    expect(naturalCompare("Volume 2.epub", "Volume 10.epub")).toBeLessThan(0);
    expect(naturalCompare("b.epub", "A.epub")).toBeGreaterThan(0);
    const books = [
      { id: "c", path: "C:\\books\\Volume 10.epub" },
      { id: "a", path: "/books/Volume 2.epub" },
      { id: "b", path: "/books/Volume 1.epub" },
    ];
    expect(orderVolumes(books).map((b) => b.id)).toEqual(["b", "a", "c"]);
    expect(baseName("C:\\x\\y.epub")).toBe("y.epub");
  });

  it("labels the buttons like the dialog", () => {
    expect(startLabel(false)).toBe("🚀 Start Review");
    expect(startLabel(true)).toBe("🚀 Start Volume Review");
    expect(showReviewAll(1, false)).toBe(false);
    expect(showReviewAll(3, false)).toBe(true);
    expect(showReviewAll(3, true)).toBe(false);
    expect(tokensLabel(1234567)).toBe("📊 File tokens: 1,234,567");
    expect(tokensLabel(null)).toBe("⏳ Counting tokens...");
  });

  it("shows the default prompt when the saved one is blank and stores blank for the default", () => {
    expect(activePrompt("", "DEFAULT")).toBe("DEFAULT");
    expect(activePrompt("  ", "DEFAULT")).toBe("DEFAULT");
    expect(activePrompt("Mine", "DEFAULT")).toBe("Mine");
    expect(promptToStore("DEFAULT\n", "DEFAULT")).toBe("");
    expect(promptToStore("Mine", "DEFAULT")).toBe("Mine");
  });
});
