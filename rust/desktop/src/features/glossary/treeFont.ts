// "Glossary Editor Tree Font Size" (`glossary_editor_tree_font_size`): the glossary list's font
// size in points, 8-32 as Glossarion bounds it; unset keeps the list's own size. Ctrl+= / Ctrl+-
// on the list zoom it one point and save the new size.

export const TREE_FONT_MIN = 8;
export const TREE_FONT_MAX = 32;
/** The size zooming starts from when none is saved (the editor's own 10 pt). */
export const TREE_FONT_DEFAULT = 10;

function points(value: unknown): number | null {
  if (value === null || value === undefined || value === "") return null;
  const n = Math.trunc(Number(value));
  if (!Number.isFinite(n)) return null;
  return Math.max(TREE_FONT_MIN, Math.min(TREE_FONT_MAX, n));
}

/** The list's font size in CSS pixels, or null to keep its default. */
export function glossaryTreeFontPx(value: unknown): number | null {
  const pt = points(value);
  return pt === null ? null : Math.round((pt * 96) / 72);
}

/** The saved size after one zoom step (`delta` +1 or -1). */
export function zoomGlossaryTreeFont(value: unknown, delta: number): number {
  const pt = points(value) ?? TREE_FONT_DEFAULT;
  return Math.max(TREE_FONT_MIN, Math.min(TREE_FONT_MAX, pt + delta));
}

/** Row height for a font size: the default 46 px rows grow with larger text. */
export function glossaryRowHeight(fontPx: number | null): number {
  return fontPx === null ? 46 : Math.max(46, Math.round(fontPx * 3.4));
}
