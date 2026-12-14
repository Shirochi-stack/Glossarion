import type { EpubPreviewData } from "./api";

type PreviewChapter = EpubPreviewData["chapters"][number];

/**
 * The files Book Details lists (Glossarion's `library_core._resolve_show_special_files`): special files
 * (configured special names, the engine's `special` flag) only while "Show special files"
 * (`epub_details_show_special_files`) or "Translate Special Files" is on.
 */
export function bookDetailsFiles(chapters: ReadonlyArray<PreviewChapter>, showSpecial: boolean): PreviewChapter[] {
  return showSpecial ? [...chapters] : chapters.filter((c) => !c.special);
}

/** How many files Book Details hides. */
export function hiddenSpecialCount(chapters: ReadonlyArray<PreviewChapter>, showSpecial: boolean): number {
  return showSpecial ? 0 : chapters.filter((c) => c.special).length;
}