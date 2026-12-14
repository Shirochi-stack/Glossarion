import { describe, expect, it } from "vitest";
import {
  clampPage, isPaginated, navEnabled, nextPosition, pageAfterResize, pageCount, pageStep, prevPosition,
} from "./pagination";

describe("epub_reader_layout page turns (Glossarion's paginated reader)", () => {
  it("paginates single_page and double_page only", () => {
    expect(isPaginated("single_page")).toBe(true);
    expect(isPaginated("double_page")).toBe(true);
    expect(isPaginated("scroll")).toBe(false);
    expect(isPaginated("all_scroll")).toBe(false);
    expect(pageStep("single_page")).toBe(1);
    expect(pageStep("double_page")).toBe(2);
  });

  it("counts the pages of the column layout", () => {
    // 3 columns of 600 px with 48 px gaps: 3 * 648 - 48 = 1896 px of columns
    expect(pageCount(1896 + 48, 648)).toBe(3);
    expect(pageCount(600 + 48, 648)).toBe(1);
    expect(pageCount(0, 648)).toBe(1);
    expect(pageCount(1000, 0)).toBe(1);
  });

  it("turns pages inside the chapter, then opens the next chapter at its first page", () => {
    expect(nextPosition({ chapter: 0, page: 0 }, 3, 5, "single_page")).toEqual({ chapter: 0, page: 1 });
    expect(nextPosition({ chapter: 0, page: 2 }, 3, 5, "single_page")).toEqual({ chapter: 1, page: 0 });
    expect(nextPosition({ chapter: 4, page: 2 }, 3, 5, "single_page")).toBeNull();
    // a spread is two pages
    expect(nextPosition({ chapter: 0, page: 0 }, 3, 5, "double_page")).toEqual({ chapter: 0, page: 2 });
    expect(nextPosition({ chapter: 0, page: 2 }, 3, 5, "double_page")).toEqual({ chapter: 1, page: 0 });
  });

  it("turns back to the previous chapter's last page", () => {
    expect(prevPosition({ chapter: 1, page: 1 }, "single_page")).toEqual({ chapter: 1, page: 0 });
    expect(prevPosition({ chapter: 1, page: 0 }, "single_page")).toEqual({ chapter: 0, page: 0, atEnd: true });
    expect(prevPosition({ chapter: 0, page: 0 }, "single_page")).toBeNull();
    expect(prevPosition({ chapter: 0, page: 2 }, "double_page")).toEqual({ chapter: 0, page: 0 });
    expect(clampPage(4, 5, "single_page")).toBe(4);
    expect(clampPage(4, 5, "double_page")).toBe(4);
    expect(clampPage(3, 4, "double_page")).toBe(2);
    expect(clampPage(9, 2, "single_page")).toBe(1);
  });

  it("enables Prev / Next while a page or chapter remains", () => {
    expect(navEnabled({ chapter: 0, page: 0 }, 1, 1, "single_page")).toEqual({ prev: false, next: false });
    expect(navEnabled({ chapter: 0, page: 0 }, 2, 1, "single_page")).toEqual({ prev: false, next: true });
    expect(navEnabled({ chapter: 0, page: 1 }, 2, 1, "single_page")).toEqual({ prev: true, next: false });
    expect(navEnabled({ chapter: 0, page: 0 }, 2, 1, "double_page")).toEqual({ prev: false, next: false });
  });

  it("keeps the same share of the chapter in view after a resize", () => {
    expect(pageAfterResize(5, 10, 20, "single_page")).toBe(10);
    expect(pageAfterResize(5, 10, 4, "single_page")).toBe(2);
    expect(pageAfterResize(5, 10, 20, "double_page")).toBe(10);
    expect(pageAfterResize(3, 10, 7, "double_page")).toBe(2);
  });
});
