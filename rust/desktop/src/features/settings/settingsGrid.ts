/** Narrowest a settings card gets before the grid drops a column (label column + control + padding). */
export const CARD_MIN_WIDTH = 520;
/** Space between cards, horizontally and vertically (px). */
export const CARD_GAP = 16;

export interface CardGridLayout {
  /** Columns the grid uses: as many as fit, never more than there are cards. */
  columns: number;
  /** Columns the last card spans, so an unfilled last row leaves no empty cell beside it. */
  lastSpan: number;
}

/**
 * How the settings cards fill a container `width` px wide. Depends only on the width and the card count,
 * never on card heights, so it does not change while scrolling or when a card collapses.
 */
export function cardGridLayout(width: number, count: number, minWidth = CARD_MIN_WIDTH, gap = CARD_GAP): CardGridLayout {
  if (count <= 0) return { columns: 1, lastSpan: 1 };
  const fit = width > 0 ? Math.floor((width + gap) / (minWidth + gap)) : 1;
  const columns = Math.max(1, Math.min(fit, count));
  const inLastRow = count % columns || columns;
  return { columns, lastSpan: columns - inLastRow + 1 };
}
