// Library grid settings: "Card Size" (epub_library_card_size) and "Sort by" (epub_library_sort).
import type { BookCard } from "./api";

/** Tailwind classes need to be literal strings, so each size spells out its columns. */
const GRID_BY_SIZE: Record<string, string> = {
  "2xs": "grid-cols-4 sm:grid-cols-6 md:grid-cols-8 lg:grid-cols-10",
  xs: "grid-cols-3 sm:grid-cols-5 md:grid-cols-7 lg:grid-cols-8",
  compact: "grid-cols-2 sm:grid-cols-3 md:grid-cols-4 lg:grid-cols-5",
  normal: "grid-cols-2 sm:grid-cols-3 lg:grid-cols-4",
  large: "grid-cols-2 md:grid-cols-3",
  xl: "grid-cols-1 sm:grid-cols-2 lg:grid-cols-3",
  "2xl": "grid-cols-1 sm:grid-cols-2",
  "3xl": "grid-cols-1 sm:grid-cols-2 max-w-4xl",
  "4xl": "grid-cols-1 max-w-3xl",
  "5xl": "grid-cols-1 max-w-2xl",
  "6xl": "grid-cols-1 max-w-xl",
};

export function libraryGridClass(size: unknown): string {
  return GRID_BY_SIZE[typeof size === "string" ? size : ""] ?? GRID_BY_SIZE.compact;
}

export type LibrarySort = "date" | "name" | "size";

export function normalizeSort(value: unknown): LibrarySort {
  return value === "name" || value === "size" ? value : "date";
}

/** A new array: newest first for "date", A-Z for "name", biggest first for "size" (library_core `_sorted_books`:
 *  `sorted(books, key=lambda b: b["name"].lower())`, a plain code-point order of the lower-cased name). */
export function sortBooks(books: BookCard[], sort: LibrarySort): BookCard[] {
  const out = [...books];
  if (sort === "name") {
    out.sort((a, b) => {
      const x = a.title.toLowerCase();
      const y = b.title.toLowerCase();
      return x < y ? -1 : x > y ? 1 : 0;
    });
  }
  else if (sort === "size") out.sort((a, b) => b.size - a.size);
  else out.sort((a, b) => b.mtime - a.mtime);
  return out;
}
