// The key lists of the Key Pools panel like PySide6's API-key trees (multi_api_key_manager.py):
// "Multi API Key Tree Font Size" (multi_api_key_tree_font_size, points, Ctrl+wheel / Ctrl +/- zoom, shared
// by every list) and the per-list heights (multi_api_key_tree_heights, {tree id: px}, drag handle under
// each list, double-click resets).

export const TREE_FONT_SIZE_KEY = "multi_api_key_tree_font_size";
export const TREE_HEIGHTS_KEY = "multi_api_key_tree_heights";
export const TREE_MIN_FONT_SIZE = 8;
export const TREE_MAX_FONT_SIZE = 32;
/** `tree.font().pointSize() or 10`: the size the lists start from before any zoom. */
export const TREE_DEFAULT_FONT_SIZE = 10;
export const TREE_MIN_HEIGHT = 150;
export const TREE_MAX_HEIGHT = 1200;

/** `_bounded_api_key_tree_font_size`. */
export function boundedTreeFontSize(value: unknown): number {
  const n = Math.trunc(Number(value));
  return Math.max(TREE_MIN_FONT_SIZE, Math.min(TREE_MAX_FONT_SIZE, Number.isFinite(n) ? n : TREE_DEFAULT_FONT_SIZE));
}

/** The saved zoom (points), or 0 when none is saved (the lists keep their own size). */
export function treeFontSize(config: Record<string, unknown>): number {
  const n = Math.trunc(Number(config[TREE_FONT_SIZE_KEY] ?? 0));
  return Number.isFinite(n) && n > 0 ? boundedTreeFontSize(n) : 0;
}

/** How much bigger than normal the list text is drawn. */
export function treeFontRatio(config: Record<string, unknown>): number {
  const size = treeFontSize(config);
  return size > 0 ? size / TREE_DEFAULT_FONT_SIZE : 1;
}

/** `_adjust_api_key_tree_font_size`: one step bigger (+1) or smaller (-1). */
export function adjustedTreeFontSize(config: Record<string, unknown>, delta: number): number {
  const current = treeFontSize(config) || TREE_DEFAULT_FONT_SIZE;
  return boundedTreeFontSize(current + delta);
}

/** `_bounded_api_key_tree_height`. */
export function boundedTreeHeight(value: unknown): number {
  const n = Math.trunc(Number(value));
  return Math.max(TREE_MIN_HEIGHT, Math.min(TREE_MAX_HEIGHT, Number.isFinite(n) ? n : TREE_MIN_HEIGHT));
}

/** PySide6's tree id of a pool: the translation tree, fallback, glossary, or `dedicated:<pool>`. */
export function treeIdForPool(poolId: string): string {
  if (poolId === "multi" || poolId === "main") return "translation";
  if (poolId === "fallback" || poolId === "glossary") return poolId;
  return `dedicated:${poolId}`;
}

/** The saved heights, bounded; unreadable entries are skipped. */
export function treeHeights(config: Record<string, unknown>): Record<string, number> {
  const raw = config[TREE_HEIGHTS_KEY];
  const out: Record<string, number> = {};
  if (!raw || typeof raw !== "object" || Array.isArray(raw)) return out;
  for (const [id, h] of Object.entries(raw as Record<string, unknown>)) {
    if (Number.isFinite(Number(h))) out[String(id)] = boundedTreeHeight(h);
  }
  return out;
}

/** The heights with one list's height set (a number) or reset to the layout's own (null). */
export function withTreeHeight(config: Record<string, unknown>, treeId: string, height: number | null): Record<string, number> {
  const next = treeHeights(config);
  if (height === null) delete next[treeId];
  else next[treeId] = boundedTreeHeight(height);
  return next;
}
