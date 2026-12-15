// Library grid settings: "Card Size" (epub_library_card_size) and "Sort by" (epub_library_sort).
import type { BookCard } from "./api";

/** PySide6's card presets (library_core `_SIZE_PRESETS`): card width and cover height in px, the
 *  title's point size and the grid spacing. */
export interface CardPreset {
  cardW: number;
  coverH: number;
  titlePt: number;
  spacing: number;
}

const SIZE_PRESETS: Record<string, CardPreset> = {
  "2xs": { cardW: 78, coverH: 115, titlePt: 7.5, spacing: 2 },
  xs: { cardW: 92, coverH: 136, titlePt: 8, spacing: 2 },
  compact: { cardW: 110, coverH: 162, titlePt: 8.5, spacing: 3 },
  normal: { cardW: 140, coverH: 203, titlePt: 9, spacing: 4 },
  large: { cardW: 180, coverH: 260, titlePt: 9.5, spacing: 5 },
  xl: { cardW: 230, coverH: 335, titlePt: 10, spacing: 6 },
  "2xl": { cardW: 290, coverH: 422, titlePt: 10.5, spacing: 8 },
  "3xl": { cardW: 360, coverH: 520, titlePt: 11, spacing: 10 },
  "4xl": { cardW: 440, coverH: 635, titlePt: 11.5, spacing: 12 },
  "5xl": { cardW: 530, coverH: 762, titlePt: 12, spacing: 14 },
  "6xl": { cardW: 630, coverH: 912, titlePt: 12.5, spacing: 16 },
};

export function libraryCardPreset(size: unknown): CardPreset {
  return SIZE_PRESETS[typeof size === "string" ? size : ""] ?? SIZE_PRESETS.compact;
}

/**
 * The Library grid as PySide6 lays it out (epub_library `_render_grid`): as many columns as fit
 * `(width + spacing) // (card_w + spacing)`, never narrower than the preset, with the leftover width
 * shared by the cards; horizontal spacing `spacing`, vertical `spacing + 2`. CSS `auto-fill` with
 * `minmax(card_w, 1fr)` and the same gaps computes exactly that.
 */
export function libraryGridStyle(size: unknown): { gridTemplateColumns: string; columnGap: string; rowGap: string } {
  const p = libraryCardPreset(size);
  return {
    gridTemplateColumns: `repeat(auto-fill, minmax(${p.cardW}px, 1fr))`,
    columnGap: `${p.spacing}px`,
    rowGap: `${p.spacing + 2}px`,
  };
}

/** The cover's shape: the preset's card width to cover height (it grows with the card). */
export function libraryCoverAspect(size: unknown): string {
  const p = libraryCardPreset(size);
  return `${p.cardW} / ${p.coverH}`;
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
