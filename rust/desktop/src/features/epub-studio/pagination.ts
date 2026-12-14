// Page turns of the reader's paginated layouts, like Glossarion's reader (epub_library.py
// `_prev_chapter` / `_next_chapter` / `_advance_paginated_next` / `_clamp_page_for_layout`):
// "single_page" shows one viewport-wide page of the chapter at a time, "double_page" two side by side.
// A page turn moves within the chapter; past its last page it opens the next chapter at its first
// page, and before its first page the previous chapter at its last page.
import type { ReaderLayout } from "./readerPrefs";

/** single_page and double_page are paginated; scroll and all_scroll scroll the chapter. */
export function isPaginated(layout: ReaderLayout): boolean {
  return layout === "single_page" || layout === "double_page";
}

/** Pages one turn moves: 2 for double_page (a spread), else 1. */
export function pageStep(layout: ReaderLayout): number {
  return layout === "double_page" ? 2 : 1;
}

/** Pages of a chapter whose columns are `scrollWidth` wide, one page every `stride` pixels (at least 1). */
export function pageCount(scrollWidth: number, stride: number): number {
  if (!(stride > 0) || !(scrollWidth > 0)) return 1;
  // a fraction of a pixel left over is rounding, not another page
  return Math.max(1, Math.ceil((scrollWidth - 1) / stride));
}

/** `_clamp_page_for_layout`: inside the chapter, and on the left page of a spread in double_page. */
export function clampPage(page: number, pages: number, layout: ReaderLayout): number {
  const last = Math.max(0, pages - 1);
  let p = Math.min(Math.max(0, Math.round(page)), last);
  const step = pageStep(layout);
  if (step > 1) p -= p % step;
  return p;
}

export interface ReaderPosition {
  chapter: number;
  page: number;
  /** Open `chapter` at its last page once its pages are counted. */
  atEnd?: boolean;
}

/** `_advance_paginated_next`: the next page, or the next chapter's first page; null at the book's end. */
export function nextPosition(
  pos: ReaderPosition,
  pages: number,
  chapters: number,
  layout: ReaderLayout,
): ReaderPosition | null {
  const step = pageStep(layout);
  if (pos.page + step < Math.max(1, pages)) return { chapter: pos.chapter, page: pos.page + step };
  if (pos.chapter < chapters - 1) return { chapter: pos.chapter + 1, page: 0 };
  return null;
}

/** `_prev_chapter`: the previous page, or the previous chapter's last page; null at the book's start. */
export function prevPosition(pos: ReaderPosition, layout: ReaderLayout): ReaderPosition | null {
  const step = pageStep(layout);
  if (pos.page >= step) return { chapter: pos.chapter, page: pos.page - step };
  if (pos.chapter > 0) return { chapter: pos.chapter - 1, page: 0, atEnd: true };
  return null;
}

/** `_update_nav_buttons` in a paginated layout: Prev / Next stay enabled while a page or chapter remains. */
export function navEnabled(pos: ReaderPosition, pages: number, chapters: number, layout: ReaderLayout) {
  return {
    prev: pos.page > 0 || pos.chapter > 0,
    next: pos.page + pageStep(layout) < Math.max(1, pages) || pos.chapter < chapters - 1,
  };
}

/** After a resize the same share of the chapter stays in view (`_recount_pages_after_resize`). */
export function pageAfterResize(oldPage: number, oldPages: number, newPages: number, layout: ReaderLayout): number {
  const proportion = oldPages > 0 ? oldPage / Math.max(1, oldPages) : 0;
  return clampPage(Math.round(proportion * newPages), newPages, layout);
}
