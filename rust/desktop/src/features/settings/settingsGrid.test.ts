import { describe, expect, it } from "vitest";
import { CARD_GAP, CARD_MIN_WIDTH, cardGridLayout } from "./settingsGrid";

const fits = (n: number) => n * CARD_MIN_WIDTH + (n - 1) * CARD_GAP;

describe("cardGridLayout", () => {
  it("one card spans the whole width at any size", () => {
    expect(cardGridLayout(2000, 1)).toEqual({ columns: 1, lastSpan: 1 });
    expect(cardGridLayout(600, 1)).toEqual({ columns: 1, lastSpan: 1 });
  });

  it("two cards sit side by side once two fit, with no reserved column", () => {
    // ~1400 px window: 1400 - 244 sidebar - 56 padding - scrollbar
    expect(cardGridLayout(1090, 2)).toEqual({ columns: 2, lastSpan: 1 });
    // ~1870 px window: three would fit, but there are only two cards
    expect(cardGridLayout(1560, 2)).toEqual({ columns: 2, lastSpan: 1 });
    // ~1000 px window
    expect(cardGridLayout(690, 2)).toEqual({ columns: 1, lastSpan: 1 });
  });

  it("switches at exactly the width where another card fits", () => {
    expect(cardGridLayout(fits(2) - 1, 5).columns).toBe(1);
    expect(cardGridLayout(fits(2), 5).columns).toBe(2);
    expect(cardGridLayout(fits(3), 5).columns).toBe(3);
  });

  it("the last card fills what its row leaves empty", () => {
    expect(cardGridLayout(fits(2), 3)).toEqual({ columns: 2, lastSpan: 2 });
    expect(cardGridLayout(fits(3), 4)).toEqual({ columns: 3, lastSpan: 3 });
    expect(cardGridLayout(fits(3), 5)).toEqual({ columns: 3, lastSpan: 2 });
    expect(cardGridLayout(fits(3), 6)).toEqual({ columns: 3, lastSpan: 1 });
  });

  it("an unmeasured or empty grid is one column", () => {
    expect(cardGridLayout(0, 4)).toEqual({ columns: 1, lastSpan: 1 });
    expect(cardGridLayout(1200, 0)).toEqual({ columns: 1, lastSpan: 1 });
  });
});
