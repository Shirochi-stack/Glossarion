// The SDLXLIFF reviewer's layout, as PySide6 remembers it (sdlxliff_review_core.py
// `_review_two_column_layout_enabled`): "sdlxliff_two_column_layout" (Compact, on by default; off is the
// Notepad layout), read from the older "sdlxliff_one_column_layout" / "sdlxliff_one_row_layout" keys when
// the new one was never saved.

export const TWO_COLUMN_LAYOUT_KEY = "sdlxliff_two_column_layout";
export const LEGACY_ONE_COLUMN_LAYOUT_KEY = "sdlxliff_one_column_layout";
export const LEGACY_ONE_ROW_LAYOUT_KEY = "sdlxliff_one_row_layout";

function present(config: Record<string, unknown>, key: string): boolean {
  return config[key] !== undefined && config[key] !== null;
}

export function twoColumnLayoutEnabled(config: Record<string, unknown>): boolean {
  let value: unknown;
  if (present(config, TWO_COLUMN_LAYOUT_KEY)) value = config[TWO_COLUMN_LAYOUT_KEY];
  else if (present(config, LEGACY_ONE_COLUMN_LAYOUT_KEY)) value = config[LEGACY_ONE_COLUMN_LAYOUT_KEY];
  else if (present(config, LEGACY_ONE_ROW_LAYOUT_KEY)) value = config[LEGACY_ONE_ROW_LAYOUT_KEY];
  else return true;
  if (typeof value === "string") return ["1", "true", "yes", "on"].includes(value.trim().toLowerCase());
  return Boolean(value);
}

/** The review modal's opening view: Compact, or Notepad when the Compact layout was turned off. */
export function initialReviewView(config: Record<string, unknown>): "compact" | "notepad" {
  return twoColumnLayoutEnabled(config) ? "compact" : "notepad";
}
