import { describe, expect, it } from "vitest";
import { bookDetailsFiles, hiddenSpecialCount } from "./bookDetails";

const ch = (index: number, name: string, special = false) => ({ index, name, title: name, special });

describe("book details special files", () => {
  const chapters = [ch(0, "cover.xhtml", true), ch(1, "ch1.xhtml"), ch(2, "toc.xhtml", true), ch(3, "ch2.xhtml")];

  it("hides special files unless they are shown", () => {
    expect(bookDetailsFiles(chapters, false).map((c) => c.name)).toEqual(["ch1.xhtml", "ch2.xhtml"]);
    expect(hiddenSpecialCount(chapters, false)).toBe(2);
    expect(bookDetailsFiles(chapters, true)).toHaveLength(4);
    expect(hiddenSpecialCount(chapters, true)).toBe(0);
  });

  it("keeps the chapters' own indexes", () => {
    expect(bookDetailsFiles(chapters, false).map((c) => c.index)).toEqual([1, 3]);
  });
});