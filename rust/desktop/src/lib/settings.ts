import type { Category, SettingMeta, Taxonomy } from "./api";

export function getPath(obj: Record<string, unknown>, key: string): unknown {
  if (obj && typeof obj === "object" && key in obj) {
    return obj[key];
  }
  let cur: unknown = obj;
  for (const part of key.split(".")) {
    if (cur && typeof cur === "object" && part in (cur as object)) cur = (cur as Record<string, unknown>)[part];
    else return undefined;
  }
  return cur;
}

export function setPath(obj: Record<string, unknown>, key: string, value: unknown): Record<string, unknown> {
  const parts = key.split(".");
  const root: Record<string, unknown> = { ...obj };
  if (parts.length > 1 && key in root) {
    root[key] = value;
  }
  let cur: Record<string, unknown> = root;
  for (const part of parts.slice(0, -1)) {
    const next = cur[part];
    cur[part] = next && typeof next === "object" && !Array.isArray(next) ? { ...(next as object) } : {};
    cur = cur[part] as Record<string, unknown>;
  }
  cur[parts[parts.length - 1]] = value;
  return root;
}

export interface FlatSetting extends SettingMeta {
  categoryTitle: string;
}

export function flatten(tax: Taxonomy): FlatSetting[] {
  return tax.categories.flatMap((c: Category) =>
    c.subtabs.flatMap((s) => s.settings.map((m) => ({ ...m, categoryTitle: c.title }))),
  );
}

/** Instant client-side search across label, key, tooltip and sub-tab (all words must match). */
export function filterSettings(all: FlatSetting[], query: string, limit = 80): FlatSetting[] {
  const words = query.toLowerCase().split(/\s+/).filter(Boolean);
  if (!words.length) return [];
  const scored: Array<[number, FlatSetting]> = [];
  for (const s of all) {
    const label = s.label.toLowerCase();
    const key = s.key.toLowerCase().replace(/_/g, " ");
    const hay = `${label} ${key} ${s.tooltip.toLowerCase()} ${s.subtab.toLowerCase()}`;
    if (!words.every((w) => hay.includes(w))) continue;
    let score = 0;
    for (const w of words) score += label.includes(w) ? 3 : key.includes(w) ? 2 : 1;
    scored.push([score, s]);
  }
  scored.sort((a, b) => b[0] - a[0] || a[1].label.localeCompare(b[1].label));
  return scored.slice(0, limit).map((x) => x[1]);
}

export function relativeTime(epochSeconds: number | null | undefined, now = Date.now()): string {
  if (!epochSeconds) return "never";
  const s = Math.max(0, Math.round(now / 1000 - epochSeconds));
  if (s < 45) return "just now";
  if (s < 3600) return `${Math.max(1, Math.round(s / 60))}m ago`;
  if (s < 86400) return `${Math.round(s / 3600)}h ago`;
  return `${Math.round(s / 86400)}d ago`;
}

/** Group a sub-tab's settings by their desktop group box, keeping first-seen order. */
export function groupSettings(settings: SettingMeta[]): Array<{ title: string; items: SettingMeta[] }> {
  const groups = new Map<string, SettingMeta[]>();
  for (const s of settings) {
    const g = s.group || "";
    if (!groups.has(g)) groups.set(g, []);
    groups.get(g)!.push(s);
  }
  return [...groups.entries()]
    .sort((a, b) => (a[0] === "" ? 1 : 0) - (b[0] === "" ? 1 : 0))
    .map(([title, items]) => ({ title: title || (groups.size > 1 ? "Other" : ""), items }));
}
