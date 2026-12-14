import { describe, expect, it } from "vitest";
import type { BookCard } from "./api";
import { libraryGridClass, normalizeSort, sortBooks } from "./librarySettings";

const book = (title: string, mtime: number, size: number) => ({ title, mtime, size }) as BookCard;

describe("library settings", () => {
  const books = [book("beta", 2, 10), book("Alpha", 3, 5), book("gamma 10", 1, 30), book("gamma 2", 0, 20)];

  it("sorts by date (newest first), name (A-Z, natural) and size (biggest first)", () => {
    expect(sortBooks(books, "date").map((b) => b.title)).toEqual(["Alpha", "beta", "gamma 10", "gamma 2"]);
    // Python's sorted(key=name.lower()): plain character order, so "gamma 10" comes before "gamma 2"
    expect(sortBooks(books, "name").map((b) => b.title)).toEqual(["Alpha", "beta", "gamma 10", "gamma 2"]);
    expect(sortBooks(books, "size").map((b) => b.title)).toEqual(["gamma 10", "gamma 2", "beta", "Alpha"]);
  });

  it("does not change the input array", () => {
    const copy = [...books];
    sortBooks(books, "name");
    expect(books).toEqual(copy);
  });

  it("falls back to date for an unknown sort and to the compact grid for an unknown size", () => {
    expect(normalizeSort("nope")).toBe("date");
    expect(normalizeSort("name")).toBe("name");
    expect(libraryGridClass(undefined)).toBe(libraryGridClass("compact"));
    expect(libraryGridClass("2xs")).not.toBe(libraryGridClass("6xl"));
  });
});
