// Glossary list columns (Source, Translation, Category): drag a header border to resize a column,
// like the PySide6 Glossary Editor's header. Until a column is dragged it keeps its default share.

export const DEFAULT_COLUMNS = ["1.2fr", "1.5fr", "140px"] as const;
export const MIN_COLUMN_PX = 60;

/** The grid template: a dragged column has its pixel width, the others their default. */
export function gridTemplate(widths: (number | null)[]): string {
  return DEFAULT_COLUMNS.map((col, i) => (widths[i] != null ? `${widths[i]}px` : col)).join(" ");
}

/** The widths after dragging the border on the right of column `index` by `dx` pixels from `startPx`. */
export function resized(widths: (number | null)[], index: number, startPx: number, dx: number): (number | null)[] {
  const next = [...widths];
  next[index] = Math.max(MIN_COLUMN_PX, Math.round(startPx + dx));
  return next;
}
