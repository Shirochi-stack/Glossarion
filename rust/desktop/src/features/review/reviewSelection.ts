// Helpers of the Review panel (review_dialog.py): the volume order, which books a run covers and
// the "📊 File tokens" label.

/** The file name of a path (either separator). */
export function baseName(path: string): string {
  const parts = path.split(/[\\/]/);
  return parts[parts.length - 1] || path;
}

/** Numerical filename order ("Volume 2" before "Volume 10"), like the dialog's natural sort. */
export function naturalCompare(a: string, b: string): number {
  const re = /(\d+)|(\D+)/g;
  const pa = a.toLowerCase().match(re) ?? [];
  const pb = b.toLowerCase().match(re) ?? [];
  const n = Math.min(pa.length, pb.length);
  for (let i = 0; i < n; i++) {
    const x = pa[i];
    const y = pb[i];
    const dx = /^\d/.test(x);
    const dy = /^\d/.test(y);
    if (dx && dy) {
      const d = Number(x) - Number(y);
      if (d !== 0) return d;
    } else if (x !== y) {
      return x < y ? -1 : 1;
    }
  }
  return pa.length - pb.length;
}

export interface ReviewBook {
  id: string;
  path: string;
}

/** The selected books in volume order (numerical filename order). */
export function orderVolumes<T extends ReviewBook>(books: T[]): T[] {
  return [...books].sort((a, b) => naturalCompare(baseName(a.path), baseName(b.path)));
}

/**
 * The volume order with a File Order… choice applied (`_on_volume_order_dialog_finished` and the
 * refresh that keeps a customized order): the books still selected keep the applied order, newly
 * selected ones follow in numerical filename order. `custom` null means the numerical order.
 */
export function applyVolumeOrder<T extends ReviewBook>(books: T[], custom: string[] | null): T[] {
  const natural = orderVolumes(books);
  if (!custom) return natural;
  const byId = new Map(books.map((b) => [b.id, b]));
  const kept = custom.filter((id) => byId.has(id)).map((id) => byId.get(id) as T);
  return [...kept, ...natural.filter((b) => !custom.includes(b.id))];
}

/** `_alphabetical_path_key`: case-insensitive A→Z by file name, no numerical coercion. */
export function alphabeticalCompare(a: string, b: string): number {
  const x = baseName(a).toLowerCase();
  const y = baseName(b).toLowerCase();
  return x < y ? -1 : x > y ? 1 : 0;
}

/** VolumeOrderDialog's moves: one step (`delta` ±1) or to an edge; returns a new array. */
export function moveVolume<T>(items: T[], index: number, to: "up" | "down" | "top" | "bottom"): T[] {
  if (index < 0 || index >= items.length) return items;
  const out = [...items];
  const [item] = out.splice(index, 1);
  const target = to === "top" ? 0 : to === "bottom" ? out.length : to === "up" ? Math.max(0, index - 1) : Math.min(out.length, index + 1);
  out.splice(target, 0, item);
  return out;
}

/** Drag and drop: the item at `from` lands where the item at `to` was. */
export function dropVolume<T>(items: T[], from: number, to: number): T[] {
  if (from === to || from < 0 || to < 0 || from >= items.length || to >= items.length) return items;
  const out = [...items];
  const [item] = out.splice(from, 1);
  out.splice(to, 0, item);
  return out;
}

/** "🚀 Start Review" / "🚀 Start Volume Review" (`_update_volume_mode_ui`). */
export function startLabel(volumeMode: boolean): string {
  return volumeMode ? "🚀 Start Volume Review" : "🚀 Start Review";
}

/** "📚 Review all Files" shows only with several files outside Volume Mode. */
export function showReviewAll(selected: number, volumeMode: boolean): boolean {
  return selected > 1 && !volumeMode;
}

/** Python's `f"📊 File tokens: {n:,}"`. */
export function tokensLabel(tokens: number | null | undefined): string {
  if (tokens == null) return "⏳ Counting tokens...";
  return `📊 File tokens: ${Math.round(tokens).toLocaleString("en-US")}`;
}

/** The prompt an editor shows: the saved one, or the default when blank (`active_review_prompts`). */
export function activePrompt(saved: unknown, fallback: string): string {
  return typeof saved === "string" && saved.trim() ? saved : fallback;
}

/** What to store for an edited prompt: blank when it equals the default, so the default keeps following updates. */
export function promptToStore(text: string, fallback: string): string {
  return text.trim() === fallback.trim() ? "" : text;
}
